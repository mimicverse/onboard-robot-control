// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation 50 Hz body actuation, non-blocking warmed ORT worker stepping,
//! unified controlled stop transition, physical settling, and fault/authority revocation
//! helpers for [`RobotKernel`].

use super::{
    BodyExecutor, BodyTickTiming, MaskShrinkWatch, PolicyPhase, RobotKernel, RtTickOutcome,
    StoppablePhase,
    timing::{is_body_feedback_fresh, is_imu_fresh},
};
use crate::{
    config::{SettlePlan, StopPlan},
    preload::{RegisteredPolicy, RegisteredPolicyKind},
    settling::{SettlingBudget, SettlingStatus},
};
use onboard_hardware_sdk::{
    clock::monotonic_ns,
    hal_rt::{
        ActuationFrame, ActuationMode, DeviceState, HalRtChannel, HalRtFrame, MAX_BODY_JOINTS,
        OutputHeader,
    },
    transport::FramedTransport,
};
use onboard_robot_control_policy::{
    DeviceJointFeedbackView, MAX_MAILBOX_SNAPSHOT_WORDS, ReflexGimbalOverride, WorkerError,
    WorkerMissDiagnostics, WorkerSnapshotInput, WorkerStepOutput, body_observation_from_device,
};
use onboard_robot_control_sdk::{
    InferenceTag, MAX_SKILL_CHANNELS, MotionPhase, MotionStage, PolicyObservation, PolicyReference,
    TerminationReason,
};
use std::{io, time::Duration};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PolicyStepFault {
    SafetyFault,
    Worker(WorkerError),
    PreSubmitMissedDeadline(WorkerMissDiagnostics),
}

impl RobotKernel {
    /// Computes and transmits the body [`ActuationFrame`] for the current 50 Hz tick, updating
    /// post-send adoption/mask-shrink state only on successful transmission and returning any
    /// surviving reflex gimbal override.
    pub(super) fn tick_body_actuation_rt<T: FramedTransport>(
        &mut self,
        device: &DeviceState,
        timing: BodyTickTiming,
        hal_tx: &mut HalRtChannel<T>,
        outcome: &mut RtTickOutcome,
    ) -> Option<ReflexGimbalOverride> {
        let standby_idle = self.exec.body.is_standby();
        if timing.feedback_stale && !standby_idle {
            return None;
        }
        let default_generation = if standby_idle {
            self.authority.generation()
        } else {
            self.exec.active_output_generation
        };
        let mut actuation = ActuationFrame {
            header: OutputHeader {
                connection_epoch: timing.conn_epoch,
                generation: default_generation,
                slot: device.slot,
                adopt_by_ns: timing.adopt_by_ns,
            },
            mode: ActuationMode::TorqueOff,
            active_mask: 0,
            target_rad: [0.0; MAX_BODY_JOINTS],
            kp_scale: [0.0; MAX_BODY_JOINTS],
            kd_scale: [0.0; MAX_BODY_JOINTS],
        };
        let mut reflex_gimbal_override = None;
        if !timing.feedback_stale {
            reflex_gimbal_override = self.compute_body_actuation_rt(
                device,
                timing.now_ns,
                timing.inference_deadline_ns,
                timing.adopt_by_ns,
                &mut actuation,
                outcome,
            );
        }
        if actuation.mode == ActuationMode::TorqueOff {
            actuation.header.adopt_by_ns = timing.safety_adopt_by_ns;
            actuation.header.generation = self.authority.generation();
        }

        let stopping_zero_ready = !self.exec.body.is_standby()
            && self.phase() == MotionPhase::Stopping
            && self.all_rate_channels_zero_rt();
        let shrink_frame_sent = matches!(self.exec.mask_shrink, MaskShrinkWatch::PendingSend)
            && actuation.mode == ActuationMode::HoldPosition
            && actuation.active_mask == self.exec.expected_active_mask;

        match hal_tx.send_frame(&HalRtFrame::ActuationFrame(actuation)) {
            Ok(_) => {
                outcome.body_frame_sent = true;
                if self.safety_reflex_allowed_rt()
                    && let Some(reflex) = self.fall_reflex.as_mut()
                {
                    let sent_mask = if actuation.mode == ActuationMode::HoldPosition {
                        actuation.active_mask
                    } else {
                        0
                    };
                    reflex.record_sent_body_rt(
                        actuation.header.slot,
                        actuation.header.generation,
                        sent_mask,
                        &actuation.target_rad,
                    );
                }
                if stopping_zero_ready {
                    self.rt.settling.mark_stop_frame_sent_rt(device.slot);
                }
                if shrink_frame_sent {
                    self.exec.mask_shrink = MaskShrinkWatch::AwaitingHalReadback {
                        shrink_slot: device.slot,
                    };
                }
                reflex_gimbal_override
            }
            Err(err) => {
                outcome.congestion_dropped = true;
                self.rt.congestion_drops = self.rt.congestion_drops.saturating_add(1);
                if err.kind() != io::ErrorKind::WouldBlock && !self.exec.body.is_standby() {
                    self.revoke_body_rt(TerminationReason::SafetyFault);
                }
                None
            }
        }
    }

    fn compute_body_actuation_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        inference_deadline_ns: u64,
        adopt_by_ns: u64,
        actuation: &mut ActuationFrame,
        outcome: &mut RtTickOutcome,
    ) -> Option<ReflexGimbalOverride> {
        match &self.exec.body {
            BodyExecutor::Standby => {
                self.rt.timing.record_policy_infer(None);
                None
            }
            BodyExecutor::Manual(_) => {
                self.rt.timing.record_policy_infer(None);
                self.compute_manual_actuation_rt(device, now_ns, actuation);
                None
            }
            BodyExecutor::Playback(_) => {
                self.rt.timing.record_policy_infer(None);
                self.compute_playback_actuation_rt(device, now_ns, actuation);
                None
            }
            BodyExecutor::Policy(_) => {
                self.compute_policy_actuation_rt(
                    device,
                    now_ns,
                    inference_deadline_ns,
                    adopt_by_ns,
                    actuation,
                    outcome,
                );
                None
            }
            BodyExecutor::Protecting(_) => {
                self.step_fall_reflex_rt(device, now_ns, inference_deadline_ns, actuation, outcome)
            }
        }
    }

    #[inline]
    fn compute_manual_actuation_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        actuation: &mut ActuationFrame,
    ) {
        if let BodyExecutor::Manual(m) = &self.exec.body {
            let mask = m.target.joint_mask;
            if (device.body.valid_mask & mask) != mask
                || (device.body.position_invalid_mask & mask) != 0
            {
                self.revoke_body_rt(TerminationReason::SafetyFault);
                return;
            }
        }
        if self.phase() == MotionPhase::Stopping {
            self.advance_physical_settling_rt(device, now_ns);
        }
        if let BodyExecutor::Manual(m) = &self.exec.body {
            actuation.header.generation = self.exec.active_output_generation;
            actuation.mode = ActuationMode::HoldPosition;
            actuation.active_mask = m.target.joint_mask;
            actuation.target_rad = m.target.target_rad;
            actuation.kp_scale = m.target.kp_scale;
            actuation.kd_scale = m.target.kd_scale;
        }
    }

    #[inline]
    fn compute_playback_actuation_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        actuation: &mut ActuationFrame,
    ) {
        if let BodyExecutor::Playback(pb) = &self.exec.body {
            let mask = pb.trajectory.joint_mask;
            if (device.body.valid_mask & mask) != mask
                || (device.body.position_invalid_mask & mask) != 0
            {
                self.revoke_body_rt(TerminationReason::SafetyFault);
                return;
            }
        }
        let mut finished = false;
        if let BodyExecutor::Playback(pb) = &mut self.exec.body
            && pb.phase == StoppablePhase::Active
        {
            let elapsed_ms =
                ((now_ns.saturating_sub(pb.start_ns)) / 1_000_000).min(u64::from(u32::MAX)) as u32;
            // Active playback owns a non-evictable trajectory reference & its own target buffer.
            finished = pb.trajectory.sample_rt(elapsed_ms, &mut pb.target_rad);
        }
        if finished {
            self.begin_controlled_stop_rt(device, TerminationReason::Completed, false, now_ns);
        }
        if self.phase() == MotionPhase::Stopping {
            self.advance_physical_settling_rt(device, now_ns);
        }
        if let BodyExecutor::Playback(pb) = &self.exec.body {
            actuation.header.generation = self.exec.active_output_generation;
            actuation.mode = ActuationMode::HoldPosition;
            actuation.active_mask = pb.trajectory.joint_mask;
            actuation.target_rad = pb.target_rad;
            actuation.kp_scale = [pb.trajectory.kp_scale; MAX_BODY_JOINTS];
            actuation.kd_scale = [pb.trajectory.kd_scale; MAX_BODY_JOINTS];
        }
    }

    #[inline]
    fn compute_policy_actuation_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        inference_deadline_ns: u64,
        adopt_by_ns: u64,
        actuation: &mut ActuationFrame,
        outcome: &mut RtTickOutcome,
    ) {
        if self.phase() == MotionPhase::Stopping {
            let permits_stop = self
                .active_policy_idx()
                .and_then(|idx| self.policies.get(idx))
                .is_some_and(RegisteredPolicy::permits_stop);
            if !permits_stop {
                self.revoke_body_rt(TerminationReason::SafetyFault);
                return;
            }
            self.ramp_rate_channels_to_zero_rt();
            if self.all_rate_channels_zero_rt() {
                self.rt.settling.mark_zero_command_reached_rt(now_ns);
            }
            self.advance_physical_settling_rt(device, now_ns);
        }
        let Some(p_idx) = self.active_policy_idx() else {
            return;
        };
        if let Some(reg) = self.policies.get(p_idx)
            && let RegisteredPolicyKind::SafetyReflex {
                stand_hold_targets_rad,
                ..
            } = &reg.kind
        {
            let active_mask = reg.active_mask;
            let stand_targets = *stand_hold_targets_rad;
            let kp = reg.default_kp_scale;
            let kd = reg.default_kd_scale;
            if (device.body.position_invalid_mask & active_mask) != 0
                || (self.safety_reflex_allowed_rt()
                    && !self
                        .fall_reflex
                        .as_ref()
                        .is_some_and(|r| r.has_usable_imu_rt(device, now_ns)))
            {
                self.revoke_body_rt(TerminationReason::SafetyFault);
                return;
            }
            actuation.header.generation = self.exec.active_output_generation;
            actuation.mode = ActuationMode::HoldPosition;
            actuation.active_mask = active_mask;
            actuation.target_rad = stand_targets;
            actuation.kp_scale = [kp; MAX_BODY_JOINTS];
            actuation.kd_scale = [kd; MAX_BODY_JOINTS];
            return;
        }
        let infer_start_ns = monotonic_ns();
        let step_res = self.step_policy_rt(device, now_ns, inference_deadline_ns, adopt_by_ns);
        self.rt
            .timing
            .record_policy_infer(Some(monotonic_ns().saturating_sub(infer_start_ns)));
        match step_res {
            Ok((active_mask, kp_scale, kd_scale)) => {
                actuation.header.generation = self.exec.active_output_generation;
                actuation.mode = ActuationMode::HoldPosition;
                actuation.active_mask = active_mask;
                for i in 0..MAX_BODY_JOINTS {
                    actuation.target_rad[i] = self.scratch.out_positions_buf[i] as f32;
                    actuation.kp_scale[i] = kp_scale;
                    actuation.kd_scale[i] = kd_scale;
                }
            }
            Err(PolicyStepFault::Worker(err)) => {
                outcome.inference_missed = true;
                outcome.worker_error = Some(err);
                if let Some(worker) = self.worker.as_ref() {
                    outcome.worker_miss_diag = worker.last_miss_diagnostics_rt();
                }
                self.revoke_body_rt(TerminationReason::InferenceMissed);
            }
            Err(PolicyStepFault::PreSubmitMissedDeadline(diag)) => {
                outcome.inference_missed = true;
                outcome.worker_error = Some(WorkerError::MissedDeadline);
                outcome.worker_miss_diag = diag;
                self.revoke_body_rt(TerminationReason::InferenceMissed);
            }
            Err(PolicyStepFault::SafetyFault) => {
                self.revoke_body_rt(TerminationReason::SafetyFault);
            }
        }
    }

    fn step_policy_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        inference_deadline_ns: u64,
        adopt_by_ns: u64,
    ) -> Result<(u32, f32, f32), PolicyStepFault> {
        let BodyExecutor::Policy(p) = &mut self.exec.body else {
            return Err(PolicyStepFault::SafetyFault);
        };
        let Some(reg) = self.policies.get(p.policy_idx) else {
            return Err(PolicyStepFault::SafetyFault);
        };
        let Some(state) = p.state.as_mut() else {
            return Err(PolicyStepFault::SafetyFault);
        };
        let Some(worker) = self.worker.as_ref() else {
            return Err(PolicyStepFault::SafetyFault);
        };
        let (is_timed, completion_enabled) = match &reg.kind {
            RegisteredPolicyKind::ChannelDriven { .. } => (false, false),
            RegisteredPolicyKind::TimedProgram { has_completion, .. } => (true, *has_completion),
            RegisteredPolicyKind::SafetyReflex { .. } => return Err(PolicyStepFault::SafetyFault),
        };
        let snapshot_words = reg.snapshot_words;
        let action_words = reg.action_words;
        let active_mask = reg.active_mask;
        if active_mask == 0 || active_mask != p.active_mask {
            return Err(PolicyStepFault::SafetyFault);
        }
        let kp_scale = reg.default_kp_scale;
        let kd_scale = reg.default_kd_scale;
        let policy_idx_u32 = reg.slot_id.as_u32();
        if snapshot_words > MAX_MAILBOX_SNAPSHOT_WORDS || action_words > MAX_BODY_JOINTS {
            return Err(PolicyStepFault::SafetyFault);
        }
        if !is_imu_fresh(device, now_ns, self.config.timing.adopt_budget_ns)
            || (device.body.position_invalid_mask & active_mask) != 0
        {
            return Err(PolicyStepFault::SafetyFault);
        }
        if now_ns >= inference_deadline_ns {
            return Err(PolicyStepFault::PreSubmitMissedDeadline(
                WorkerMissDiagnostics {
                    total_us: now_ns.saturating_sub(device.body.sample_ns) / 1_000,
                    policy_idx: policy_idx_u32,
                    slot: device.slot,
                    ..WorkerMissDiagnostics::default()
                },
            ));
        }

        let feedback_view =
            DeviceJointFeedbackView::new(&self.config.joint_names, device, action_words);
        let body_obs = body_observation_from_device(device);
        let elapsed = Duration::from_nanos(now_ns.saturating_sub(p.start_ns));
        let reference = if is_timed {
            PolicyReference::TimedPolicy { elapsed }
        } else {
            PolicyReference::SkillInput(&p.skill_input)
        };
        let prev_action = if self.scratch.has_prev_action {
            Some(&self.scratch.out_raw_action_buf[..action_words])
        } else {
            None
        };
        let obs = PolicyObservation {
            sequence: p.step_seq,
            reference,
            feedback: &feedback_view,
            body: Some(body_obs),
            previous_action: prev_action,
            previous_targets_rad: &self.scratch.out_positions_buf[..action_words],
            cutoff_ns: inference_deadline_ns,
            deadline_ns: adopt_by_ns,
        };
        let stage = state
            .advance(obs, &mut self.scratch.obs_snapshot_buf[..snapshot_words])
            .map_err(|_| PolicyStepFault::SafetyFault)?;

        let tag = InferenceTag {
            generation: self.exec.active_output_generation,
            policy_idx: policy_idx_u32,
            slot: device.slot,
            submit_deadline_ns: inference_deadline_ns,
        };
        worker
            .submit_and_wait_rt(
                WorkerSnapshotInput {
                    tag,
                    snapshot: &self.scratch.obs_snapshot_buf[..snapshot_words],
                },
                WorkerStepOutput {
                    positions_rad: &mut self.scratch.out_positions_buf[..action_words],
                    raw_action: &mut self.scratch.out_raw_action_buf[..action_words],
                },
            )
            .map_err(PolicyStepFault::Worker)?;

        self.scratch.has_prev_action = true;
        p.step_seq = p.step_seq.saturating_add(1);
        if completion_enabled
            && stage == MotionStage::HoldingEndpoint
            && p.phase == PolicyPhase::Active
            && self.exec.termination_reason != TerminationReason::Stopped
        {
            p.phase = PolicyPhase::Completed;
            self.exec.termination_reason = TerminationReason::Completed;
        }
        Ok((active_mask, kp_scale, kd_scale))
    }

    /// Returns true if all active policy rate channels are currently commanded to 0.
    /// Always true for non-Policy modes or policies without `StopPlan::ZeroRates`. Zero allocations.
    pub(super) fn all_rate_channels_zero_rt(&self) -> bool {
        let BodyExecutor::Policy(p) = &self.exec.body else {
            return true;
        };
        let rate_mask = self
            .policies
            .get(p.policy_idx)
            .map_or(0, |reg| reg.stop_plan().rate_channel_mask());
        if rate_mask == 0 {
            return true;
        }
        if p.skill_input.channels.len() > MAX_SKILL_CHANNELS {
            return false;
        }
        for (i, ch) in p.skill_input.channels.iter().enumerate() {
            if ((rate_mask >> i) & 1) != 0 && ch.value_ticks != 0 {
                return false;
            }
        }
        true
    }

    fn ramp_rate_channels_to_zero_rt(&mut self) {
        let BodyExecutor::Policy(p) = &mut self.exec.body else {
            return;
        };
        let Some(reg) = self.policies.get(p.policy_idx) else {
            return;
        };
        let StopPlan::ZeroRates { ramp, .. } = reg.stop_plan() else {
            return;
        };
        let rate_mask = ramp.rate_channel_mask;
        if rate_mask == 0 || p.skill_input.channels.len() > MAX_SKILL_CHANNELS {
            return;
        }
        for (i, ch) in p.skill_input.channels.iter_mut().enumerate() {
            if ((rate_mask >> i) & 1) == 0 {
                continue;
            }
            ramp.specs[i].step_rt(&mut ch.value_ticks, &mut p.rate_decel_budget_num[i]);
        }
    }

    /// Single shared controlled-stop transition executed by explicit `Stop`,
    /// `TakeAuthorityAndExit(Stop)`, deadman expiry (`enforce_controller_deadman_rt`), and
    /// playback completion.
    ///
    /// Uniformly disarms upright `safety_reflex_enabled` and aborts upright arming when stopping
    /// a `Policy` so explicit `Stop` and deadman expiry always produce identical post-stop
    /// reflex eligibility.
    pub(super) fn begin_controlled_stop_rt(
        &mut self,
        device: &DeviceState,
        reason: TerminationReason,
        bump_generation: bool,
        now_ns: u64,
    ) -> u64 {
        if let BodyExecutor::Policy(p) = &mut self.exec.body {
            p.safety_reflex_enabled = false;
            self.abort_fall_reflex_rt();
        }
        let new_gen = if bump_generation {
            self.authority.bump_generation_rt()
        } else {
            self.authority.generation()
        };
        if matches!(
            self.exec.body,
            BodyExecutor::Standby | BodyExecutor::Protecting(_)
        ) || self.phase() != MotionPhase::Active
        {
            return new_gen;
        }
        let active_mask = match &self.exec.body {
            BodyExecutor::Manual(m) => m.target.joint_mask,
            BodyExecutor::Playback(pb) => pb.trajectory.joint_mask,
            BodyExecutor::Policy(p) => p.active_mask,
            BodyExecutor::Standby | BodyExecutor::Protecting(_) => return new_gen,
        };
        if active_mask == 0 {
            self.revoke_body_rt(TerminationReason::SafetyFault);
            return self.authority.generation();
        }
        let manual_stop_ok =
            is_body_feedback_fresh(device, now_ns, self.config.timing.adopt_budget_ns)
                && (device.body.valid_mask & active_mask) == active_mask
                && (device.body.position_invalid_mask & active_mask) == 0
                && (0..MAX_BODY_JOINTS).all(|i| {
                    ((active_mask >> i) & 1) == 0 || device.body.position_rad[i].is_finite()
                });
        let (decel_deadline_ns, settle_plan) = match &mut self.exec.body {
            BodyExecutor::Manual(m) => {
                if !manual_stop_ok {
                    self.revoke_body_core_rt(TerminationReason::SafetyFault, false);
                    return self.authority.generation();
                }
                m.phase = StoppablePhase::Stopping;
                for i in 0..MAX_BODY_JOINTS {
                    if ((active_mask >> i) & 1) != 0 {
                        m.target.target_rad[i] = device.body.position_rad[i];
                    }
                }
                (None, SettlePlan::fallback_for_timing(&self.config.timing))
            }
            BodyExecutor::Playback(pb) => {
                // Target buffer was initialized at `StartPlayback` (`t=0`) or latest tick.
                pb.phase = StoppablePhase::Stopping;
                (None, SettlePlan::fallback_for_timing(&self.config.timing))
            }
            BodyExecutor::Policy(p) => {
                let stop_plan = self
                    .policies
                    .get(p.policy_idx)
                    .map_or(StopPlan::CancelOnly, RegisteredPolicy::stop_plan);
                let Some(settle) = stop_plan.settle_plan() else {
                    self.revoke_body_rt(TerminationReason::SafetyFault);
                    return self.authority.generation();
                };
                p.phase = PolicyPhase::Stopping;
                p.rate_decel_budget_num = [0; MAX_SKILL_CHANNELS];
                let decel_deadline = stop_plan
                    .rate_ramp()
                    .and_then(|r| r.decel_budget_ns)
                    .map(|ns| now_ns.saturating_add(ns));
                (decel_deadline, settle)
            }
            BodyExecutor::Standby | BodyExecutor::Protecting(_) => return new_gen,
        };
        self.exec.termination_reason = reason;
        let starts_at_zero = self.all_rate_channels_zero_rt();
        self.rt.settling.begin(SettlingBudget {
            active_mask,
            decel_deadline_ns,
            adoption_budget_ns: settle_plan.adoption_budget_ns,
            settle_deadline_ns: now_ns.saturating_add(settle_plan.settle_timeout_ns),
            velocity_threshold_rad_per_s: settle_plan.velocity_threshold_rad_per_s,
            required_consecutive_slots: settle_plan.required_consecutive_slots,
            stable_sample_gap_ns: settle_plan.stable_sample_gap_ns,
            starts_at_zero,
            started_at_ns: now_ns,
        });
        new_gen
    }

    fn advance_physical_settling_rt(&mut self, device: &DeviceState, now_ns: u64) {
        match self
            .rt
            .settling
            .evaluate_rt(device, self.exec.active_output_generation, now_ns)
        {
            SettlingStatus::Settled => match &mut self.exec.body {
                BodyExecutor::Manual(m) => m.phase = StoppablePhase::HoldSettled,
                BodyExecutor::Playback(pb) => pb.phase = StoppablePhase::HoldSettled,
                BodyExecutor::Policy(p) => p.phase = PolicyPhase::HoldSettled,
                BodyExecutor::Standby | BodyExecutor::Protecting(_) => {}
            },
            SettlingStatus::TimedOut => {
                self.revoke_body_rt(TerminationReason::SafetyFault);
            }
            SettlingStatus::Inactive
            | SettlingStatus::AwaitingAdoption
            | SettlingStatus::Settling => {}
        }
    }

    /// Core body revocation helper transitioning ANY active mode (including `Protecting`) back to
    /// `BodyExecutor::Standby`, aborting fall reflex, invalidating worker outputs, and stashing
    /// displaced heap payloads into `deferred_retired` for off-RT drop.
    pub(super) fn revoke_body_core_rt(&mut self, reason: TerminationReason, bump_generation: bool) {
        let retired_gen = self.exec.active_output_generation;
        if bump_generation {
            self.authority.revoke_body_authority_rt();
        }
        if let Some(worker) = self.worker.as_ref() {
            worker.invalidate_generation_rt(retired_gen);
        }
        self.abort_fall_reflex_rt();
        let displaced = std::mem::replace(&mut self.exec.body, BodyExecutor::Standby);
        self.exec.deferred_retired.stash_body(displaced);
        self.exec.termination_reason = reason;
        self.exec.active_output_generation = 0;
        self.exec.expected_active_mask = 0;
        self.exec.mask_shrink = MaskShrinkWatch::Idle;
        self.scratch.has_prev_action = false;
        self.rt.settling.clear();
    }

    pub(super) fn revoke_body_rt(&mut self, reason: TerminationReason) {
        self.revoke_body_core_rt(reason, true);
    }

    /// Shared RT deadman deadline check used by both the 50 Hz tick and IPC policy input updates
    /// so late inputs arriving after expiry can never resurrect an expired deadman.
    pub(super) fn is_deadman_expired_rt(&self, now_ns: u64) -> bool {
        self.exec.body.is_deadman_expired_rt(now_ns)
    }

    /// Local RT deadman safety convergence on continuous-velocity TTL expiry.
    ///
    /// Scoped strictly to `BodyExecutor::Policy`; routes through
    /// [`Self::begin_controlled_stop_rt`] so deadman expiry and explicit `Stop` share the exact
    /// same stopping & upright safety-reflex disarm transaction.
    /// Returns `true` when this call transitioned active motion into `Stopping`.
    pub(super) fn enforce_controller_deadman_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
    ) -> bool {
        if !self.is_deadman_expired_rt(now_ns) {
            return false;
        }
        let can_converge = matches!(
            &self.exec.body,
            BodyExecutor::Policy(p)
                if p.active_mask != 0
                    && self
                        .policies
                        .get(p.policy_idx)
                        .is_some_and(RegisteredPolicy::deadman_applicable)
        );
        if can_converge {
            self.begin_controlled_stop_rt(device, TerminationReason::Stopped, true, now_ns);
            return true;
        }
        false
    }

    pub fn revoke_all_on_fault_rt(&mut self, reason: TerminationReason) {
        self.revoke_body_rt(reason);
        self.latch_gimbal_abort_rt();
        self.refresh_snapshot_rt();
    }
}
