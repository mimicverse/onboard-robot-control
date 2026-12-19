// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Unified single-authority RT control command adoption.
//!
//! Consumes ingress-normalized [`PreparedRtAction`]s with ZERO JSON parsing, ZERO fence-exemption
//! blacklists, ZERO playback waypoint loops, ZERO `state_factory()` allocation, and ZERO heap
//! deallocation on the 50 Hz RT thread (returning retired payloads in [`RtRetiredResources`]).

use super::{
    ActiveManualBody, ActivePlaybackBody, ActivePolicyBody, BodyExecutor, PolicyPhase,
    ReflexEntryCondition, RobotKernel, StoppablePhase,
    timing::{is_body_feedback_fresh, is_imu_fresh},
};
use crate::{
    authority::{AdmissionRelease, AuthorityRejection},
    command_prep::{
        OrdinaryWriteCommand, PreparedPolicyInput, PreparedPolicyStart, PreparedRtAction,
        RtCommandReply, RtRetiredResources,
    },
    playback::PlaybackTrajectory,
    preload::{RegisteredPolicy, RegisteredPolicyKind},
};
use onboard_robot_control_policy::{
    DeviceJointFeedbackView, EntryGateMismatch, body_observation_from_device,
};
use onboard_robot_control_sdk::{
    ControlErrorCode, MAX_BODY_JOINTS, MAX_SKILL_CHANNELS, ManualTarget, PolicyStepError,
    StartIntent, TerminationReason,
};
use std::sync::Arc;

enum StartPolicyReject {
    Generic(ControlErrorCode, &'static str),
    EntryMismatch(EntryGateMismatch),
}

impl From<(ControlErrorCode, &'static str)> for StartPolicyReject {
    fn from((code, msg): (ControlErrorCode, &'static str)) -> Self {
        Self::Generic(code, msg)
    }
}

fn require_entry_ready_rt(
    res: Result<bool, PolicyStepError>,
    diagnose: impl FnOnce() -> Option<EntryGateMismatch>,
) -> Result<(), StartPolicyReject> {
    match res {
        Ok(true) => Ok(()),
        Ok(false) => match diagnose() {
            Some(mismatch) => Err(StartPolicyReject::EntryMismatch(mismatch)),
            None => Err(StartPolicyReject::Generic(
                ControlErrorCode::SafetyInhibited,
                "current robot posture does not match skill entry pose",
            )),
        },
        Err(_) => Err(StartPolicyReject::Generic(
            ControlErrorCode::SafetyInhibited,
            "invalid sensor feedback during skill entry pose check",
        )),
    }
}

fn retire_rejected_write(write: OrdinaryWriteCommand, retired: &mut RtRetiredResources) {
    match write {
        OrdinaryWriteCommand::StartPolicy { start, .. } => {
            retired.push_policy_state(start.policy_state);
            retired.push_skill_input(Some(start.initial_input));
        }
        OrdinaryWriteCommand::InstallPlayback { trajectory } => {
            retired.push_playback(Some(trajectory));
        }
        _ => {}
    }
}

impl RobotKernel {
    /// Adopts one ingress-normalized [`PreparedRtAction`] on the 50 Hz RT thread at `now_ns`.
    /// Returns any displaced or rejected heap payloads in [`RtRetiredResources`] for off-RT drop.
    pub fn handle_prepared_command_rt(
        &mut self,
        action: PreparedRtAction,
        now_ns: u64,
    ) -> (RtCommandReply, RtRetiredResources) {
        let mut retired = RtRetiredResources::default();
        self.exec.deferred_retired.drain_into(&mut retired);

        let reply = match action {
            PreparedRtAction::TakeAuthority { expected_boot_id } => {
                self.handle_take_authority_rt(expected_boot_id)
            }
            PreparedRtAction::TakeAuthorityAndExit {
                expected_boot_id,
                action,
                expected_generation,
            } => self.handle_take_authority_and_exit_rt(
                expected_boot_id,
                action,
                expected_generation,
                now_ns,
            ),
            PreparedRtAction::GimbalStop {
                expected_gimbal_generation,
            } => self.adopt_gimbal_stop_rt(expected_gimbal_generation),
            PreparedRtAction::FencedWrite {
                expected_authority_epoch,
                write,
            } => {
                if let Err(rej) = self
                    .authority
                    .check_expected_authority_epoch(expected_authority_epoch)
                {
                    retire_rejected_write(write, &mut retired);
                    self.reject_authority_rt(rej)
                } else {
                    self.handle_ordinary_write_rt(write, now_ns, &mut retired)
                }
            }
        };

        self.exec.deferred_retired.drain_into(&mut retired);
        (reply, retired)
    }

    fn handle_ordinary_write_rt(
        &mut self,
        write: OrdinaryWriteCommand,
        now_ns: u64,
        retired: &mut RtRetiredResources,
    ) -> RtCommandReply {
        match write {
            OrdinaryWriteCommand::StartManual { intent, target } => {
                self.adopt_start_manual_rt(intent, target, now_ns)
            }
            OrdinaryWriteCommand::UpdateManual {
                expected_boot_id,
                generation,
                sequence,
                target,
            } => {
                self.adopt_update_manual_rt(expected_boot_id, generation, sequence, target, now_ns)
            }
            OrdinaryWriteCommand::StartPolicy { intent, start } => {
                self.adopt_start_policy_rt(intent, start, now_ns, retired)
            }
            OrdinaryWriteCommand::UpdatePolicyInput(upd) => {
                self.adopt_update_policy_input_rt(upd, now_ns)
            }
            OrdinaryWriteCommand::InstallPlayback { trajectory } => {
                self.adopt_install_playback_rt(trajectory, retired)
            }
            OrdinaryWriteCommand::StartPlayback {
                intent,
                handle_id,
                expected_trajectory_digest,
            } => self.adopt_start_playback_rt(
                intent,
                handle_id,
                expected_trajectory_digest,
                now_ns,
                retired,
            ),
            OrdinaryWriteCommand::GimbalControl(spec) => self.adopt_gimbal_control_rt(spec, now_ns),
            OrdinaryWriteCommand::Stop {
                expected_generation,
            } => self.handle_stop(expected_generation, now_ns),
            OrdinaryWriteCommand::Release {
                expected_generation,
            } => self.handle_release(expected_generation),
        }
    }

    pub(super) fn check_admission_preconditions(
        &self,
    ) -> Result<(), (ControlErrorCode, &'static str)> {
        if self.is_fall_reflex_active() {
            return Err((
                ControlErrorCode::SafetyInhibited,
                "safety reflex is active; ordinary motion commands are blocked",
            ));
        }
        if !self.exec.last_device.safety.allows_energization()
            || self.exec.pending_emergency_trip.is_some()
        {
            return Err((
                ControlErrorCode::SafetyInhibited,
                "HAL safety guard blocks energization (inhibited, faulted, or unconfirmed axes)",
            ));
        }
        Ok(())
    }

    fn check_body_feedback_admission_rt(
        &self,
        active_mask: u32,
        now_ns: u64,
    ) -> Result<(), (ControlErrorCode, &'static str)> {
        if !is_body_feedback_fresh(
            &self.exec.last_device,
            now_ns,
            self.config.timing.adopt_budget_ns,
        ) {
            return Err((
                ControlErrorCode::SafetyInhibited,
                "body joint feedback is missing or stale",
            ));
        }
        if (self.exec.last_device.body.valid_mask & active_mask) != active_mask {
            return Err((
                ControlErrorCode::SafetyInhibited,
                "requested body joint feedback is invalid",
            ));
        }
        if (self.exec.last_device.body.position_invalid_mask & active_mask) != 0 {
            return Err((
                ControlErrorCode::SafetyInhibited,
                "body joint reports an invalid encoder position",
            ));
        }
        Ok(())
    }

    /// Single shared body-motion admission transaction used by `Manual`, `Policy`, and `Playback`.
    /// Stashes `new_body` into `deferred_retired` on CAS rejection so heap payloads never drop on RT.
    fn admit_body_executor(
        &mut self,
        intent: &StartIntent,
        new_body: BodyExecutor,
    ) -> Result<u64, AuthorityRejection> {
        let rel = self.config.active_release;
        let generation = match self.authority.admit_start_intent(
            intent,
            AdmissionRelease {
                active_platform_digest: rel.platform_digest,
                active_approval_digest: rel.approval_digest,
                active_catalog_generation: rel.catalog_generation,
            },
        ) {
            Ok(g) => g,
            Err(rej) => {
                self.exec.deferred_retired.stash_body(new_body);
                return Err(rej);
            }
        };
        if let Some(worker) = self.worker.as_ref() {
            worker.invalidate_generation_rt(self.exec.active_output_generation);
        }
        self.abort_fall_reflex_rt();
        let displaced = std::mem::replace(&mut self.exec.body, new_body);
        self.exec.deferred_retired.stash_body(displaced);
        self.exec.active_output_generation = generation;
        self.exec.termination_reason = TerminationReason::None;
        self.rt.settling.clear();
        Ok(generation)
    }

    fn adopt_start_manual_rt(
        &mut self,
        intent: StartIntent,
        target: ManualTarget,
        now_ns: u64,
    ) -> RtCommandReply {
        if let Err((code, msg)) = self.check_admission_preconditions() {
            return self.reject_rt(code, msg);
        }
        if let Err((code, msg)) = self.check_body_feedback_admission_rt(target.joint_mask, now_ns) {
            return self.reject_rt(code, msg);
        }
        let mask = target.joint_mask;
        let new_body = BodyExecutor::Manual(ActiveManualBody {
            target,
            phase: StoppablePhase::Active,
        });
        let generation = match self.admit_body_executor(&intent, new_body) {
            Ok(g) => g,
            Err(rej) => return self.reject_authority_rt(rej),
        };
        self.record_expected_active_mask_rt(mask);
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted { generation }
    }

    fn adopt_update_manual_rt(
        &mut self,
        expected_boot_id: u128,
        generation: u64,
        sequence: u64,
        target: ManualTarget,
        now_ns: u64,
    ) -> RtCommandReply {
        if let Err((code, msg)) = self.check_admission_preconditions() {
            return self.reject_rt(code, msg);
        }
        if let Err((code, msg)) = self.check_body_feedback_admission_rt(target.joint_mask, now_ns) {
            return self.reject_rt(code, msg);
        }
        if !matches!(self.exec.body, BodyExecutor::Manual(_)) {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "manual update requires active manual mode",
            );
        }
        if let Err(rej) = self.authority.validate_input_update(
            expected_boot_id,
            generation,
            sequence,
            self.phase(),
        ) {
            return self.reject_authority_rt(rej);
        }
        let mask = target.joint_mask;
        if let BodyExecutor::Manual(m) = &mut self.exec.body {
            m.target = target;
        }
        self.record_expected_active_mask_rt(mask);
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted { generation }
    }

    fn validate_start_policy_rt(
        &self,
        prep: &PreparedPolicyStart,
        completed_source_idx: Option<usize>,
        now_ns: u64,
    ) -> Result<(u32, bool, u64), StartPolicyReject> {
        self.check_admission_preconditions()?;
        let preloaded = self
            .policies
            .get(prep.policy_idx)
            .ok_or((ControlErrorCode::PolicyNotFound, "unknown preloaded policy"))?;
        if !preloaded.is_safety_reflex() && prep.policy_state.is_none() {
            return Err(StartPolicyReject::Generic(
                ControlErrorCode::InternalError,
                "policy start missing prepared policy state",
            ));
        }
        if prep.arm_safety_reflex && self.fall_reflex.is_none() {
            return Err(StartPolicyReject::Generic(
                ControlErrorCode::InvalidRequest,
                "safety reflex requested without a registered safety reflex policy",
            ));
        }
        // Deadman × StopPlan admission contract:
        // - Finite timed programs explicitly ignore TTL (`deadman_applicable == false`).
        // - Continuous / reflex policies with `CancelOnly` cannot honor a deadman lease.
        let effective_deadman_ttl_ns = if preloaded.is_timed_program() {
            0
        } else if prep.deadman_ttl_ns > 0 && !preloaded.deadman_applicable() {
            return Err(StartPolicyReject::Generic(
                ControlErrorCode::InvalidRequest,
                "cancel-only policy does not support a deadman timeout",
            ));
        } else {
            prep.deadman_ttl_ns
        };
        let rel = self.config.active_release;
        if rel.approval_digest == [0u8; 32]
            || preloaded.approved_approval_digest != rel.approval_digest
            || preloaded.approved_catalog_generation != rel.catalog_generation
        {
            return Err(StartPolicyReject::Generic(
                ControlErrorCode::ReleaseMismatch,
                "policy is not bound to the active release approval",
            ));
        }
        if preloaded.approved_entry_digest == [0u8; 32]
            || prep.entry_digest != preloaded.approved_entry_digest
        {
            return Err(StartPolicyReject::Generic(
                ControlErrorCode::ReleaseMismatch,
                "policy entry digest does not match the approved manifest",
            ));
        }
        self.check_body_feedback_admission_rt(preloaded.active_mask, now_ns)?;
        match &preloaded.kind {
            RegisteredPolicyKind::SafetyReflex {
                stand_hold_targets_rad,
                entry_gate,
                ..
            } => {
                if !self
                    .fall_reflex
                    .as_ref()
                    .is_some_and(|r| r.is_imu_fresh_rt(&self.exec.last_device, now_ns))
                {
                    return Err(StartPolicyReject::Generic(
                        ControlErrorCode::SafetyInhibited,
                        "IMU observation is invalid or stale for skill entry pose check",
                    ));
                }
                match self
                    .select_reflex_entry_condition(*stand_hold_targets_rad, entry_gate.as_ref())
                {
                    ReflexEntryCondition::ExplicitGate(gate) => {
                        let feedback_view = DeviceJointFeedbackView::new(
                            &self.config.joint_names,
                            &self.exec.last_device,
                            self.config.joint_names.len(),
                        );
                        let body_obs = body_observation_from_device(&self.exec.last_device);
                        require_entry_ready_rt(
                            gate.check_entry_ready_with_handoff_rt(
                                &feedback_view,
                                body_obs,
                                completed_source_idx,
                            ),
                            || gate.diagnose_entry_mismatch_rt(&feedback_view, body_obs),
                        )?;
                    }
                    ReflexEntryCondition::UprightFallback { .. } => {
                        if !self.fall_reflex.as_ref().is_some_and(|r| {
                            r.check_upright_entry_rt(&self.exec.last_device, now_ns)
                        }) {
                            return Err(StartPolicyReject::Generic(
                                ControlErrorCode::SafetyInhibited,
                                "current robot posture does not match skill entry pose",
                            ));
                        }
                    }
                }
                Ok((preloaded.active_mask, true, effective_deadman_ttl_ns))
            }
            RegisteredPolicyKind::ChannelDriven { entry_policy, .. }
            | RegisteredPolicyKind::TimedProgram { entry_policy, .. } => {
                if !is_imu_fresh(
                    &self.exec.last_device,
                    now_ns,
                    self.config.timing.adopt_budget_ns,
                ) {
                    return Err(StartPolicyReject::Generic(
                        ControlErrorCode::SafetyInhibited,
                        "IMU observation is invalid or stale for policy start",
                    ));
                }
                if let Some(policy) = entry_policy.as_deref() {
                    let feedback_view = DeviceJointFeedbackView::new(
                        &self.config.joint_names,
                        &self.exec.last_device,
                        preloaded.action_words,
                    );
                    let body_obs = body_observation_from_device(&self.exec.last_device);
                    require_entry_ready_rt(
                        policy.check_entry_ready_with_handoff_rt(
                            &feedback_view,
                            body_obs,
                            completed_source_idx,
                        ),
                        || policy.diagnose_entry_mismatch_rt(&feedback_view, body_obs),
                    )?;
                }
                Ok((preloaded.active_mask, false, effective_deadman_ttl_ns))
            }
        }
    }

    fn adopt_start_policy_rt(
        &mut self,
        intent: StartIntent,
        mut prep: PreparedPolicyStart,
        now_ns: u64,
        retired: &mut RtRetiredResources,
    ) -> RtCommandReply {
        if prep.initial_input.channels.len() > MAX_SKILL_CHANNELS {
            retired.push_policy_state(prep.policy_state);
            retired.push_skill_input(Some(prep.initial_input));
            return self.reject_rt(
                ControlErrorCode::InvalidRequest,
                "policy initial input exceeds maximum skill channel count",
            );
        }
        // Snapshot completed policy slot BEFORE admission replaces `exec.body`.
        let completed_source_idx = self.exec.body.completed_policy_idx();
        let (active_mask, is_reflex_policy, effective_deadman_ttl_ns) =
            match self.validate_start_policy_rt(&prep, completed_source_idx, now_ns) {
                Ok(res) => res,
                Err(StartPolicyReject::Generic(code, msg)) => {
                    retired.push_policy_state(prep.policy_state);
                    retired.push_skill_input(Some(prep.initial_input));
                    return self.reject_rt(code, msg);
                }
                Err(StartPolicyReject::EntryMismatch(mismatch)) => {
                    retired.push_policy_state(prep.policy_state);
                    retired.push_skill_input(Some(prep.initial_input));
                    return RtCommandReply::RejectedEntryPose {
                        mismatch,
                        current_generation: self.authority.generation(),
                    };
                }
            };
        if let Some(state) = prep.policy_state.as_deref_mut() {
            state.set_handoff_source_rt(completed_source_idx);
        }
        let new_body = BodyExecutor::Policy(ActivePolicyBody {
            policy_idx: prep.policy_idx,
            active_mask,
            state: prep.policy_state,
            start_ns: now_ns,
            step_seq: 0,
            skill_input: prep.initial_input,
            rate_decel_budget_num: [0; MAX_SKILL_CHANNELS],
            safety_reflex_enabled: is_reflex_policy || prep.arm_safety_reflex,
            deadman_ttl_ns: effective_deadman_ttl_ns,
            last_control_activity_ns: now_ns,
            phase: PolicyPhase::Active,
        });
        let generation = match self.admit_body_executor(&intent, new_body) {
            Ok(g) => g,
            Err(rej) => return self.reject_authority_rt(rej),
        };
        self.record_expected_active_mask_rt(active_mask);
        self.scratch.has_prev_action = false;
        self.scratch.out_raw_action_buf.fill(0.0);
        self.scratch.out_positions_buf.fill(0.0);
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted { generation }
    }

    fn adopt_update_policy_input_rt(
        &mut self,
        upd: PreparedPolicyInput,
        now_ns: u64,
    ) -> RtCommandReply {
        if let Err((code, msg)) = self.check_admission_preconditions() {
            return self.reject_rt(code, msg);
        }
        let Some((active_idx, active_channels_len)) = (match &self.exec.body {
            BodyExecutor::Policy(p) => Some((p.policy_idx, p.skill_input.channels.len())),
            _ => None,
        }) else {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "policy input update requires active policy mode",
            );
        };
        if active_idx != upd.policy_idx {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "policy input update targets a policy that is no longer active",
            );
        }
        let count = usize::from(upd.channel_count);
        if count != active_channels_len || count > MAX_SKILL_CHANNELS {
            return self.reject_rt(
                ControlErrorCode::InvalidRequest,
                "policy input channel layout mismatch",
            );
        }
        if self.is_deadman_expired_rt(now_ns) {
            let device = self.exec.last_device;
            if self.enforce_controller_deadman_rt(&device, now_ns) {
                self.refresh_snapshot_rt();
                return self.reject_rt(
                    ControlErrorCode::StaleGeneration,
                    "controller deadman TTL expired before input update",
                );
            }
        }
        if let Err(rej) = self.authority.validate_input_update(
            upd.expected_boot_id,
            upd.generation,
            upd.sequence,
            self.phase(),
        ) {
            return self.reject_authority_rt(rej);
        }
        if let BodyExecutor::Policy(p) = &mut self.exec.body {
            // Zero-allocation fixed integer copy into canonically sorted active channels.
            for i in 0..count {
                p.skill_input.channels[i].value_ticks = upd.value_ticks[i];
            }
            p.last_control_activity_ns = now_ns;
        }
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted {
            generation: upd.generation,
        }
    }

    fn adopt_install_playback_rt(
        &mut self,
        trajectory: Arc<PlaybackTrajectory>,
        retired: &mut RtRetiredResources,
    ) -> RtCommandReply {
        if !trajectory
            .release
            .matches_active(&self.config.active_release)
        {
            retired.push_playback(Some(trajectory));
            return self.reject_rt(
                ControlErrorCode::ReleaseMismatch,
                "playback trajectory does not match the active release",
            );
        }
        let boot_id = self.authority.boot_id();
        let (handle_id, waypoint_count, trajectory_digest) = (
            trajectory.handle_id,
            trajectory.waypoints.len(),
            trajectory.trajectory_digest,
        );
        retired.push_playback(self.playback_bank.insert_prepared_rt(boot_id, trajectory));
        RtCommandReply::PlaybackPrepared {
            boot_id,
            handle_id,
            waypoint_count,
            trajectory_digest,
        }
    }

    fn adopt_start_playback_rt(
        &mut self,
        intent: StartIntent,
        handle_id: u64,
        expected_trajectory_digest: [u8; 32],
        now_ns: u64,
        retired: &mut RtRetiredResources,
    ) -> RtCommandReply {
        if let Err((code, msg)) = self.check_admission_preconditions() {
            return self.reject_rt(code, msg);
        }
        let Some((prepared_boot_id, trajectory)) = self.playback_bank.clone_handle_rt(handle_id)
        else {
            return self.reject_rt(
                ControlErrorCode::PlaybackHandleNotFound,
                "unknown playback handle",
            );
        };
        if prepared_boot_id != self.authority.boot_id()
            || intent.expected_boot_id != prepared_boot_id
        {
            retired.push_playback(Some(trajectory));
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "playback handle boot id mismatch",
            );
        }
        if expected_trajectory_digest != trajectory.trajectory_digest {
            retired.push_playback(Some(trajectory));
            return self.reject_rt(
                ControlErrorCode::PlaybackHandleNotFound,
                "playback trajectory digest mismatch",
            );
        }
        if !trajectory
            .release
            .matches_active(&self.config.active_release)
        {
            retired.push_playback(Some(trajectory));
            return self.reject_rt(
                ControlErrorCode::ReleaseMismatch,
                "playback handle does not match the active release",
            );
        }
        if let Err((code, msg)) =
            self.check_body_feedback_admission_rt(trajectory.joint_mask, now_ns)
        {
            retired.push_playback(Some(trajectory));
            return self.reject_rt(code, msg);
        }
        // Sample `t=0` now so a pre-first-tick `Stop` freezes this trajectory's initial target.
        let mut target_rad = [0.0f32; MAX_BODY_JOINTS];
        let _ = trajectory.sample_rt(0, &mut target_rad);
        let joint_mask = trajectory.joint_mask;
        let new_body = BodyExecutor::Playback(ActivePlaybackBody {
            trajectory,
            start_ns: now_ns,
            target_rad,
            phase: StoppablePhase::Active,
        });
        let generation = match self.admit_body_executor(&intent, new_body) {
            Ok(g) => g,
            Err(rej) => return self.reject_authority_rt(rej),
        };
        self.record_expected_active_mask_rt(joint_mask);
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted { generation }
    }

    pub(super) fn check_not_protecting_rt(&self, msg: &'static str) -> Result<(), RtCommandReply> {
        if self.is_fall_reflex_active() {
            Err(self.reject_rt(ControlErrorCode::SafetyInhibited, msg))
        } else {
            Ok(())
        }
    }

    pub(super) fn check_stop_authorized_rt(&self) -> Result<(), (ControlErrorCode, &'static str)> {
        if let BodyExecutor::Policy(p) = &self.exec.body
            && !self
                .policies
                .get(p.policy_idx)
                .is_some_and(RegisteredPolicy::permits_stop)
        {
            return Err((
                ControlErrorCode::StopNotAuthorized,
                "active policy does not support Stop; use Release instead",
            ));
        }
        Ok(())
    }

    fn handle_stop(&mut self, expected_generation: Option<u64>, now_ns: u64) -> RtCommandReply {
        if let Err(reply) = self.check_not_protecting_rt(
            "safety reflex is active; ordinary Stop is blocked (hardware E-Stop only)",
        ) {
            return reply;
        }
        if let Err(rej) = self
            .authority
            .check_expected_generation(expected_generation, "generation mismatch on Stop")
        {
            return self.reject_authority_rt(rej);
        }
        if let Err((code, msg)) = self.check_stop_authorized_rt() {
            return self.reject_rt(code, msg);
        }
        let device = self.exec.last_device;
        let generation =
            self.begin_controlled_stop_rt(&device, TerminationReason::Stopped, true, now_ns);
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted { generation }
    }

    fn handle_release(&mut self, expected_generation: Option<u64>) -> RtCommandReply {
        if let Err(reply) = self.check_not_protecting_rt(
            "safety reflex is active; ordinary Release is blocked (hardware E-Stop only)",
        ) {
            return reply;
        }
        if let Err(rej) = self
            .authority
            .check_expected_generation(expected_generation, "generation mismatch on Release")
        {
            return self.reject_authority_rt(rej);
        }
        self.revoke_body_rt(TerminationReason::Released);
        self.refresh_snapshot_rt();
        RtCommandReply::Accepted {
            generation: self.authority.generation(),
        }
    }

    pub(super) fn reject_rt(
        &self,
        code: ControlErrorCode,
        message: &'static str,
    ) -> RtCommandReply {
        RtCommandReply::Rejected {
            code,
            message,
            current_generation: self.authority.generation(),
        }
    }

    pub(super) fn reject_authority_rt(&self, rej: AuthorityRejection) -> RtCommandReply {
        self.reject_rt(rej.code, rej.message)
    }
}
