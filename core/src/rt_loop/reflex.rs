// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation 50 Hz opt-in fall-protection safety-reflex evaluation, preemption, and
//! `ProtectingEpisode` stepping for [`RobotKernel`].

use super::{
    ActiveManualBody, BodyExecutor, GimbalOperation, RobotKernel, RtTickOutcome, StoppablePhase,
};
use crate::{config::SettlePlan, settling::SettlingBudget};
use onboard_hardware_sdk::{
    clock::monotonic_ns,
    hal_rt::{ActuationFrame, ActuationMode, DeviceState, MAX_BODY_JOINTS},
};
use onboard_robot_control_policy::{
    ReflexGimbalOverride, ReflexStepDecision, WorkerError, WorkerSnapshotInput, WorkerStepOutput,
};
use onboard_robot_control_sdk::{InferenceTag, ManualTarget, TerminationReason};

impl RobotKernel {
    pub(super) fn evaluate_fall_reflex_rt(&mut self, device: &DeviceState, now_ns: u64) {
        let reflex_allowed = self.safety_reflex_allowed_rt();
        let Some(reflex) = self.fall_reflex.as_mut() else {
            return;
        };
        if !reflex_allowed {
            if reflex.is_armed() {
                reflex.abort_rt();
            }
            return;
        }
        if let BodyExecutor::Protecting(ref episode) = self.exec.body {
            reflex.observe_active_episode_rt(device, now_ns, episode);
            return;
        }
        let energized = !device.safety.blocks_energization()
            && (!self.exec.body.is_standby() || device.body.torque_on_mask != 0);
        if let Some(episode) = reflex.try_trigger_episode_rt(device, now_ns, energized) {
            let reflex_body_mask = reflex.body_mask();
            self.exec.reflex_trigger_seq = self.exec.reflex_trigger_seq.saturating_add(1);
            // Retire prior body executor without aborting the just-triggered reflex history ring.
            let retired_gen = self.exec.active_output_generation;
            self.authority.bump_authority_epoch_rt();
            let reflex_gen = self.authority.revoke_body_authority_rt();
            if let Some(worker) = self.worker.as_ref() {
                worker.invalidate_generation_rt(retired_gen);
            }
            let displaced =
                std::mem::replace(&mut self.exec.body, BodyExecutor::Protecting(episode));
            self.exec.deferred_retired.stash_body(displaced);
            self.exec.termination_reason = TerminationReason::None;
            self.exec.active_output_generation = reflex_gen;
            self.scratch.has_prev_action = false;
            self.rt.settling.clear();
            self.record_expected_active_mask_rt(reflex_body_mask);
            // Preserve any pending/unconfirmed gimbal Stop; revoke or abort ANY
            // non-stopping active gimbal op so stale Home/Calibrate can never transmit during or
            // after fall-reflex recovery.
            if matches!(
                self.exec.gimbal_op,
                GimbalOperation::OneShotAwaitingAck { .. }
            ) && !device.gimbal.is_running()
            {
                self.latch_gimbal_abort_rt();
            } else if !self.exec.gimbal_op.is_stopping()
                && (self.exec.gimbal_op.is_active() || device.gimbal.is_running())
            {
                self.authority.gimbal_mut().bump_generation_rt();
                self.exec.gimbal_op = GimbalOperation::Idle;
            }
        }
    }

    pub(super) fn step_fall_reflex_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        inference_deadline_ns: u64,
        actuation: &mut ActuationFrame,
        outcome: &mut RtTickOutcome,
    ) -> Option<ReflexGimbalOverride> {
        let BodyExecutor::Protecting(ref mut episode) = self.exec.body else {
            return None;
        };
        let generation = self.exec.active_output_generation;
        let infer_start_ns = monotonic_ns();
        let step_res = match (self.fall_reflex.as_mut(), self.worker.as_ref()) {
            (Some(reflex), Some(worker)) => {
                let tag = InferenceTag {
                    generation,
                    policy_idx: reflex.slot_id().as_u32(),
                    slot: device.slot,
                    submit_deadline_ns: inference_deadline_ns,
                };
                reflex.step_episode_with(
                    episode,
                    device,
                    now_ns,
                    |snapshot, positions_rad, raw_action| {
                        worker.submit_and_wait_rt(
                            WorkerSnapshotInput { tag, snapshot },
                            WorkerStepOutput {
                                positions_rad,
                                raw_action,
                            },
                        )
                    },
                )
            }
            _ => Err(WorkerError::Stopped),
        };
        self.rt
            .timing
            .record_policy_infer(Some(monotonic_ns().saturating_sub(infer_start_ns)));
        match step_res {
            Ok(step) => {
                actuation.header.generation = generation;
                actuation.mode = ActuationMode::HoldPosition;
                actuation.active_mask = step.body_mask;
                actuation.target_rad = step.body_targets_rad;
                actuation.kp_scale = [step.kp_scale; MAX_BODY_JOINTS];
                actuation.kd_scale = [step.kd_scale; MAX_BODY_JOINTS];
                match step.decision {
                    ReflexStepDecision::Active => {}
                    ReflexStepDecision::UprightRecovered => {
                        // Transition into Manual/Stopping holding the final validated reflex
                        // targets without cutting torque, requiring HAL adoption and consecutive
                        // physical body-velocity settling proof before entering HoldSettled.
                        let displaced = std::mem::replace(
                            &mut self.exec.body,
                            BodyExecutor::Manual(ActiveManualBody {
                                target: ManualTarget {
                                    joint_mask: step.body_mask,
                                    target_rad: step.body_targets_rad,
                                    kp_scale: [step.kp_scale; MAX_BODY_JOINTS],
                                    kd_scale: [step.kd_scale; MAX_BODY_JOINTS],
                                },
                                phase: StoppablePhase::Stopping,
                            }),
                        );
                        self.exec.deferred_retired.stash_body(displaced);
                        self.exec.termination_reason = TerminationReason::FallProtected;
                        self.record_expected_active_mask_rt(step.body_mask);
                        let settle_plan = SettlePlan::fallback_for_timing(&self.config.timing);
                        self.rt.settling.begin(SettlingBudget {
                            active_mask: step.body_mask,
                            decel_deadline_ns: None,
                            adoption_budget_ns: settle_plan.adoption_budget_ns,
                            settle_deadline_ns: now_ns
                                .saturating_add(settle_plan.settle_timeout_ns),
                            velocity_threshold_rad_per_s: settle_plan.velocity_threshold_rad_per_s,
                            required_consecutive_slots: settle_plan.required_consecutive_slots,
                            stable_sample_gap_ns: settle_plan.stable_sample_gap_ns,
                            starts_at_zero: true,
                            started_at_ns: now_ns,
                        });
                    }
                    ReflexStepDecision::CompletedRelease => {
                        // Final protective frame emits this tick; next tick releases torque cleanly.
                        self.revoke_body_rt(TerminationReason::FallProtected);
                    }
                }
                step.gimbal_override
            }
            Err(err) => {
                outcome.inference_missed = true;
                outcome.worker_error = Some(err);
                if let Some(worker) = self.worker.as_ref() {
                    outcome.worker_miss_diag = worker.last_miss_diagnostics_rt();
                }
                self.revoke_body_rt(TerminationReason::InferenceMissed);
                None
            }
        }
    }
}
