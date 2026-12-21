// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Exact algebraic independent gimbal RT controller (`Idle` / `Moving` / `KeepingAlive` /
//! `OneShotPendingSend` / `OneShotAwaitingAck` / `StopPendingSend` / `StopAwaitingHalConfirm`).
//!
//! - `GimbalCommandKind::Stop` is ALWAYS admitted above energization safety, `boot_id`, and
//!   authority-epoch gates and NEVER affects body actuation.
//! - Both ordinary gimbal commands AND fall-reflex gimbal `Move` overrides arbitrate through
//!   this single [`GimbalOperation`] lifecycle; reflex `Move` is strictly blocked while any stop
//!   is pending transmission OR awaiting physical HAL stop confirmation.
//! - Hardware-specific firmware quirks (e.g. body-frame binding) live strictly inside the HAL daemon; `robot-core`
//!   only speaks `Stop`, `Home`, `Calibrate`, `Move`, and 50 Hz `KeepAlive`.

use super::{
    DriftOrigin, GimbalDriftMonitor, GimbalOneShotKind, GimbalOperation, RobotKernel, RtTickOutcome,
};
use crate::command_prep::{ActiveGimbalCmd, PreparedGimbalControl, RtCommandReply};
use onboard_hardware_sdk::{
    hal_rt::{
        DeviceState, GimbalAxis, GimbalCmdKind, GimbalCmdOutcome, GimbalFrame, GimbalRunState,
        HalRtChannel, HalRtFrame, MAX_GIMBAL_AXES, OutputHeader, VALID_GIMBAL_AXIS_MASK,
    },
    transport::FramedTransport,
};
use onboard_robot_control_policy::ReflexGimbalOverride;
use onboard_robot_control_sdk::{ControlErrorCode, gimbal_axis_known_angle_rad};

const GIMBAL_HOME_TIMEOUT_NS: u64 = 5_000_000_000;
/// Covers full 3-axis mechanical homing (Roll + Yaw + Pitch nudge + final Roll center + bind).
const GIMBAL_CALIBRATE_TIMEOUT_NS: u64 = 60_000_000_000;
/// Control-period multiplier deriving gimbal feedback staleness limit before ceiling clamp.
const GIMBAL_FEEDBACK_MAX_AGE_PERIOD_MULT: u64 = 3;
/// Maximum gimbal feedback age ceiling strictly below the 80 ms HAL authority lease ceiling.
const GIMBAL_FEEDBACK_MAX_AGE_CEILING_NS: u64 = 70_000_000;

const YAW_AXIS: usize = GimbalAxis::Yaw.slot();
const ROLL_AXIS: usize = GimbalAxis::Roll.slot();
const YAW_ROLL_VALID_MASK: u8 = (1u8 << YAW_AXIS) | (1u8 << ROLL_AXIS);
/// Continuous body stillness required before latching a drift origin (1.0 s).
const MIN_STILL_BEFORE_ORIGIN_NS: u64 = 1_000_000_000;
/// Yaw/Roll tracking error deadband (~3.0 deg).
const DRIFT_THRESHOLD_RAD: f32 = 0.052;
/// Sustained drift duration above deadband required before bounded `Home` recovery (2.0 s).
const DRIFT_SUSTAIN_NS: u64 = 2_000_000_000;
/// Commanded Yaw/Roll target change threshold that clears any pending drift origin.
const DRIFT_TARGET_CHANGE_EPS_RAD: f32 = 0.005;
/// Tracking-error improvement threshold identifying active slew convergence toward target.
const DRIFT_CONVERGENCE_EPS_RAD: f32 = 0.02;
/// Cooldown after initiating a drift recovery `Home` (15.0 s).
const RECOVERY_COOLDOWN_NS: u64 = 15_000_000_000;
/// Bounded consecutive recovery ceiling strictly `< 3` so gimbal initialization lockout cannot trigger.
const MAX_CONSECUTIVE_RECOVERIES: u8 = 2;

impl GimbalDriftMonitor {
    #[inline]
    pub(super) fn clear_origin_rt(&mut self) {
        self.drift_origin = None;
    }

    /// Evaluates one 50 Hz RT tick of gimbal Yaw/Roll tracking under continuous body stillness.
    ///
    /// Returns `true` only when steady holding drifts beyond [`DRIFT_THRESHOLD_RAD`] without
    /// converging for [`DRIFT_SUSTAIN_NS`] under unbroken `still_since_ns`, outside cooldown,
    /// and strictly below [`MAX_CONSECUTIVE_RECOVERIES`]. Zero heap allocations.
    pub(super) fn evaluate_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        gimbal_op: GimbalOperation,
        gimbal_feedback_stale: bool,
        allow_recovery: bool,
    ) -> bool {
        if !allow_recovery {
            self.drift_origin = None;
            return false;
        }
        let target = match gimbal_op {
            GimbalOperation::Moving { target_rad, .. } => target_rad,
            GimbalOperation::KeepingAlive { .. } => device.gimbal.commanded_rad,
            GimbalOperation::Idle
            | GimbalOperation::OneShotPendingSend { .. }
            | GimbalOperation::OneShotAwaitingAck { .. }
            | GimbalOperation::StopPendingSend { .. }
            | GimbalOperation::StopAwaitingHalConfirm { .. } => {
                self.drift_origin = None;
                return false;
            }
        };
        if !target[YAW_AXIS].is_finite() || !target[ROLL_AXIS].is_finite() {
            self.drift_origin = None;
            return false;
        }
        if !device.gimbal.is_running()
            || device.gimbal.fault_code != 0
            || gimbal_feedback_stale
            || (device.gimbal.valid_mask & YAW_ROLL_VALID_MASK) != YAW_ROLL_VALID_MASK
        {
            self.drift_origin = None;
            return false;
        }
        let measured_yaw = device.gimbal.position_rad[YAW_AXIS];
        let measured_roll = device.gimbal.position_rad[ROLL_AXIS];
        if !measured_yaw.is_finite() || !measured_roll.is_finite() {
            self.drift_origin = None;
            return false;
        }

        let step_target_changed = (target[YAW_AXIS] - self.last_target_rad[YAW_AXIS]).abs()
            > DRIFT_TARGET_CHANGE_EPS_RAD
            || (target[ROLL_AXIS] - self.last_target_rad[ROLL_AXIS]).abs()
                > DRIFT_TARGET_CHANGE_EPS_RAD;
        let cumulative_target_changed = self.drift_origin.is_some_and(|origin| {
            (target[YAW_AXIS] - origin.origin_target_rad[0]).abs() > DRIFT_TARGET_CHANGE_EPS_RAD
                || (target[ROLL_AXIS] - origin.origin_target_rad[1]).abs()
                    > DRIFT_TARGET_CHANGE_EPS_RAD
        });
        self.last_target_rad = target;
        if step_target_changed
            || cumulative_target_changed
            || now_ns < self.recovery_cooldown_until_ns
        {
            self.drift_origin = None;
            return false;
        }

        let still_since_ns = device.imu.still_since_ns;
        if !device.imu.valid || still_since_ns == 0 || still_since_ns > now_ns {
            self.drift_origin = None;
            return false;
        }
        if let Some(origin) = self.drift_origin
            && still_since_ns > origin.started_ns
        {
            self.drift_origin = None;
            return false;
        }
        if now_ns.saturating_sub(still_since_ns) < MIN_STILL_BEFORE_ORIGIN_NS {
            self.drift_origin = None;
            return false;
        }

        let yaw_err = (measured_yaw - target[YAW_AXIS]).abs();
        let roll_err = (measured_roll - target[ROLL_AXIS]).abs();
        if yaw_err <= DRIFT_THRESHOLD_RAD && roll_err <= DRIFT_THRESHOLD_RAD {
            self.drift_origin = None;
            self.consecutive_recoveries = 0;
            return false;
        }

        let Some(origin) = self.drift_origin else {
            self.drift_origin = Some(DriftOrigin {
                started_ns: now_ns,
                yaw_rad: measured_yaw,
                roll_rad: measured_roll,
                origin_target_rad: [target[YAW_AXIS], target[ROLL_AXIS]],
            });
            return false;
        };

        let origin_yaw_err = (origin.yaw_rad - target[YAW_AXIS]).abs();
        let origin_roll_err = (origin.roll_rad - target[ROLL_AXIS]).abs();
        let yaw_improving =
            yaw_err <= DRIFT_THRESHOLD_RAD || yaw_err + DRIFT_CONVERGENCE_EPS_RAD < origin_yaw_err;
        let roll_improving = roll_err <= DRIFT_THRESHOLD_RAD
            || roll_err + DRIFT_CONVERGENCE_EPS_RAD < origin_roll_err;
        if yaw_improving && roll_improving {
            self.drift_origin = Some(DriftOrigin {
                started_ns: now_ns,
                yaw_rad: measured_yaw,
                roll_rad: measured_roll,
                origin_target_rad: [target[YAW_AXIS], target[ROLL_AXIS]],
            });
            return false;
        }

        if now_ns.saturating_sub(origin.started_ns) >= DRIFT_SUSTAIN_NS
            && self.consecutive_recoveries < MAX_CONSECUTIVE_RECOVERIES
        {
            self.drift_origin = None;
            self.consecutive_recoveries = self.consecutive_recoveries.saturating_add(1);
            self.recovery_cooldown_until_ns = now_ns.saturating_add(RECOVERY_COOLDOWN_NS);
            return true;
        }
        false
    }
}

impl GimbalOneShotKind {
    const fn timeout_ns(self) -> u64 {
        match self {
            Self::Home => GIMBAL_HOME_TIMEOUT_NS,
            Self::Calibrate => GIMBAL_CALIBRATE_TIMEOUT_NS,
        }
    }
}

fn verified_reflex_gimbal_targets(
    device: &DeviceState,
    ov: ReflexGimbalOverride,
) -> Option<[f32; MAX_GIMBAL_AXES]> {
    if ov.reflex_mask == 0 {
        return None;
    }
    let present_mask = (ov.present_mask | device.gimbal.calibrated_mask | device.gimbal.valid_mask)
        & VALID_GIMBAL_AXIS_MASK;
    for gi in 0..MAX_GIMBAL_AXES {
        if ((present_mask >> gi) & 1) == 0 {
            continue;
        }
        if !ov.target_rad[gi].is_finite() {
            return None;
        }
        let reflex_owned = ((ov.reflex_mask >> gi) & 1) != 0;
        if !reflex_owned && gimbal_axis_known_angle_rad(&device.gimbal, gi).is_none() {
            return None;
        }
    }
    Some(ov.target_rad)
}

impl RobotKernel {
    /// Admits a fence-exempt, safety-priority gimbal `Stop` directly above energization and
    /// `expected_boot_id` gates.
    pub(super) fn adopt_gimbal_stop_rt(
        &mut self,
        expected_gimbal_generation: u64,
    ) -> RtCommandReply {
        if expected_gimbal_generation != self.authority.gimbal().generation {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "gimbal generation mismatch",
            );
        }
        let new_gen = self.authority.gimbal_mut().bump_generation_rt();
        self.exec.gimbal_drift.clear_origin_rt();
        self.exec.gimbal_op = GimbalOperation::StopPendingSend {
            stop_generation: new_gen,
        };
        self.refresh_snapshot_rt();
        RtCommandReply::GimbalAccepted {
            gimbal_generation: new_gen,
        }
    }

    /// Admits an ordinary non-`Stop` gimbal command (`Home`, `Calibrate`, or `Move`).
    pub(super) fn adopt_gimbal_control_rt(
        &mut self,
        spec: PreparedGimbalControl,
        now_ns: u64,
    ) -> RtCommandReply {
        if let Err(rej) = self
            .authority
            .check_active_gimbal_identity(spec.expected_boot_id, spec.expected_gimbal_generation)
        {
            return self.reject_authority_rt(rej);
        }
        if let Err((code, msg)) = self.check_admission_preconditions() {
            return self.reject_rt(code, msg);
        }
        match self.exec.gimbal_op {
            GimbalOperation::StopPendingSend { .. } => {
                return self.reject_rt(
                    ControlErrorCode::SafetyInhibited,
                    "gimbal stop is pending; ordinary commands are blocked",
                );
            }
            GimbalOperation::StopAwaitingHalConfirm { .. } => {
                return self.reject_rt(
                    ControlErrorCode::SafetyInhibited,
                    "gimbal stop is awaiting HAL confirmation; ordinary commands are blocked",
                );
            }
            GimbalOperation::OneShotPendingSend { .. }
            | GimbalOperation::OneShotAwaitingAck { .. } => {
                return self.reject_rt(
                    ControlErrorCode::SafetyInhibited,
                    "previous gimbal command is still in progress",
                );
            }
            GimbalOperation::Idle
            | GimbalOperation::Moving { .. }
            | GimbalOperation::KeepingAlive { .. } => {}
        }

        let gimbal = self.exec.last_device.gimbal;
        let recoverable_calibrate =
            spec.cmd == ActiveGimbalCmd::Calibrate && gimbal.calibration_recovery_allowed();
        if gimbal.has_fault() && !recoverable_calibrate {
            return self.reject_rt(
                ControlErrorCode::SafetyInhibited,
                if !gimbal.calibration_recovery_allowed() {
                    "gimbal initialization locked (fault 32); power-cycle required"
                } else {
                    "gimbal reports an active hardware fault"
                },
            );
        }
        match spec.cmd {
            ActiveGimbalCmd::Home | ActiveGimbalCmd::Calibrate => {
                if matches!(
                    gimbal.run_state,
                    GimbalRunState::Homing | GimbalRunState::Calibrating
                ) {
                    return self.reject_rt(
                        ControlErrorCode::SafetyInhibited,
                        "gimbal is already homing or calibrating",
                    );
                }
            }
            ActiveGimbalCmd::Move => {
                if !gimbal.is_running() {
                    return self.reject_rt(
                        ControlErrorCode::SafetyInhibited,
                        "gimbal is not ready to move; home the gimbal first",
                    );
                }
            }
        }

        let gimbal_generation = match self.authority.commit_gimbal_command_rt(spec.sequence) {
            Ok(v) => v,
            Err(rej) => return self.reject_authority_rt(rej),
        };
        self.exec.gimbal_op = match spec.cmd {
            ActiveGimbalCmd::Move => GimbalOperation::Moving {
                target_rad: spec.target_rad,
                lease_generation: gimbal_generation,
            },
            ActiveGimbalCmd::Home => {
                self.exec.gimbal_drift.clear_origin_rt();
                GimbalOperation::OneShotPendingSend {
                    kind: GimbalOneShotKind::Home,
                    started_at_ns: now_ns,
                }
            }
            ActiveGimbalCmd::Calibrate => {
                self.exec.gimbal_drift.clear_origin_rt();
                GimbalOperation::OneShotPendingSend {
                    kind: GimbalOneShotKind::Calibrate,
                    started_at_ns: now_ns,
                }
            }
        };
        self.refresh_snapshot_rt();
        RtCommandReply::GimbalAccepted { gimbal_generation }
    }

    pub(super) fn latch_gimbal_abort_rt(&mut self) {
        let stop_generation = self.authority.gimbal_mut().bump_generation_rt();
        self.exec.gimbal_drift.clear_origin_rt();
        self.exec.gimbal_op = GimbalOperation::StopPendingSend { stop_generation };
    }

    /// Advances `StopAwaitingHalConfirm -> Idle` strictly after HAL confirms physical gimbal stop
    /// on a subsequent slot (`device.slot > sent_slot && is_stopped() && stop_confirmed`).
    pub(super) fn reconcile_gimbal_stop_confirm_rt(&mut self, device: &DeviceState) {
        if let GimbalOperation::StopAwaitingHalConfirm { sent_slot, .. } = self.exec.gimbal_op
            && device.slot > sent_slot
            && device.gimbal.is_stopped()
            && device.gimbal.stop_confirmed
        {
            self.exec.gimbal_op = GimbalOperation::Idle;
        }
    }

    fn reconcile_gimbal_feedback_rt(&mut self, device: &DeviceState, now_ns: u64) {
        self.reconcile_gimbal_stop_confirm_rt(device);
        let gimbal = device.gimbal;
        match self.exec.gimbal_op {
            GimbalOperation::Idle
            | GimbalOperation::StopPendingSend { .. }
            | GimbalOperation::StopAwaitingHalConfirm { .. } => {}
            GimbalOperation::Moving { .. } | GimbalOperation::KeepingAlive { .. } => {
                if gimbal.has_fault() || !gimbal.is_running() {
                    self.latch_gimbal_abort_rt();
                }
            }
            GimbalOperation::OneShotPendingSend {
                kind,
                started_at_ns,
            } => {
                let pre_ack_recoverable_cal =
                    kind == GimbalOneShotKind::Calibrate && gimbal.calibration_recovery_allowed();
                if (gimbal.has_fault() && !pre_ack_recoverable_cal)
                    || now_ns.saturating_sub(started_at_ns) >= kind.timeout_ns()
                {
                    self.latch_gimbal_abort_rt();
                }
            }
            GimbalOperation::OneShotAwaitingAck {
                kind,
                sent_slot,
                started_at_ns,
                lease_generation,
            } => {
                let cmd_matched = gimbal.cmd_slot == sent_slot
                    && !matches!(
                        gimbal.cmd_outcome,
                        GimbalCmdOutcome::None | GimbalCmdOutcome::Pending
                    );
                if gimbal.has_fault() {
                    let pre_ack_recoverable_cal = kind == GimbalOneShotKind::Calibrate
                        && !cmd_matched
                        && gimbal.calibration_recovery_allowed();
                    if !pre_ack_recoverable_cal {
                        self.latch_gimbal_abort_rt();
                        return;
                    }
                }
                if now_ns.saturating_sub(started_at_ns) >= kind.timeout_ns() {
                    self.latch_gimbal_abort_rt();
                    return;
                }
                if !cmd_matched {
                    return;
                }
                if gimbal.cmd_outcome == GimbalCmdOutcome::Rejected {
                    self.latch_gimbal_abort_rt();
                    return;
                }
                match kind {
                    GimbalOneShotKind::Home => {
                        if matches!(
                            gimbal.cmd_outcome,
                            GimbalCmdOutcome::Accepted | GimbalCmdOutcome::Completed
                        ) && gimbal.is_running()
                        {
                            self.exec.gimbal_op =
                                GimbalOperation::KeepingAlive { lease_generation };
                        }
                    }
                    GimbalOneShotKind::Calibrate => {
                        if gimbal.cmd_outcome == GimbalCmdOutcome::Completed {
                            if gimbal.is_stopped() {
                                self.authority.gimbal_mut().bump_generation_rt();
                                self.exec.gimbal_op = GimbalOperation::Idle;
                            } else if gimbal.is_running() {
                                self.exec.gimbal_op =
                                    GimbalOperation::KeepingAlive { lease_generation };
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tick_gimbal_rt<T: FramedTransport>(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        adopt_by_ns: u64,
        feedback_stale: bool,
        conn_epoch: u64,
        reflex_gimbal_override: Option<ReflexGimbalOverride>,
        hal_tx: &mut HalRtChannel<T>,
        outcome: &mut RtTickOutcome,
    ) {
        self.reconcile_gimbal_feedback_rt(device, now_ns);

        let current_gen = self.authority.gimbal().generation;
        let safety_adopt_by_ns = now_ns.saturating_add(self.config.timing.adopt_budget_ns);
        let gimbal_feedback_max_age_ns = self
            .config
            .timing
            .period_ns
            .saturating_mul(GIMBAL_FEEDBACK_MAX_AGE_PERIOD_MULT)
            .min(GIMBAL_FEEDBACK_MAX_AGE_CEILING_NS);
        let gimbal_feedback_stale = device.gimbal.sample_ns == 0
            || device.gimbal.sample_ns > now_ns
            || now_ns.saturating_sub(device.gimbal.sample_ns) >= gimbal_feedback_max_age_ns;
        let allow_energized = !feedback_stale && !gimbal_feedback_stale;
        let allow_reflex_move =
            allow_energized && !device.gimbal.has_fault() && device.gimbal.is_running();

        let reflex_override_active = self.is_fall_reflex_active()
            || reflex_gimbal_override.is_some_and(|ov| ov.reflex_mask != 0);
        let allow_drift_recovery = allow_energized
            && !reflex_override_active
            && device.safety.allows_energization()
            && self.exec.pending_emergency_trip.is_none();
        if self.exec.gimbal_drift.evaluate_rt(
            device,
            now_ns,
            self.exec.gimbal_op,
            gimbal_feedback_stale,
            allow_drift_recovery,
        ) {
            self.exec.gimbal_op = GimbalOperation::OneShotPendingSend {
                kind: GimbalOneShotKind::Home,
                started_at_ns: now_ns,
            };
        }

        let make_header = |generation: u64, frame_adopt_by_ns: u64| OutputHeader {
            connection_epoch: conn_epoch,
            generation,
            slot: device.slot,
            adopt_by_ns: frame_adopt_by_ns,
        };

        // Single unified gimbal arbiter:
        // - `StopPendingSend` always emits `Stop` above everything.
        // - `StopAwaitingHalConfirm` suppresses ALL energized outputs (ordinary AND reflex `Move`)
        //   until HAL physically confirms `Stopped + stop_confirmed`.
        // - All non-stop states allow verified reflex `Move` override or ordinary active streaming.
        let maybe_frame = match self.exec.gimbal_op {
            GimbalOperation::StopPendingSend { stop_generation } => Some(GimbalFrame {
                header: make_header(stop_generation, safety_adopt_by_ns),
                cmd: GimbalCmdKind::Stop,
                target_rad: [0.0; MAX_GIMBAL_AXES],
            }),
            GimbalOperation::StopAwaitingHalConfirm { .. } => None,
            _ if reflex_gimbal_override.is_some_and(|ov| ov.reflex_mask != 0) => {
                if allow_reflex_move
                    && let Some(ov) = reflex_gimbal_override
                    && let Some(g_targets) = verified_reflex_gimbal_targets(device, ov)
                {
                    Some(GimbalFrame {
                        header: make_header(current_gen, adopt_by_ns),
                        cmd: GimbalCmdKind::Move,
                        target_rad: g_targets,
                    })
                } else {
                    None
                }
            }
            GimbalOperation::Idle => None,
            GimbalOperation::Moving {
                target_rad,
                lease_generation,
            } if allow_energized => Some(GimbalFrame {
                header: make_header(lease_generation, adopt_by_ns),
                cmd: GimbalCmdKind::Move,
                target_rad,
            }),
            GimbalOperation::OneShotPendingSend { kind, .. } if allow_energized => {
                Some(GimbalFrame {
                    header: make_header(current_gen, adopt_by_ns),
                    cmd: kind.to_hal_cmd(),
                    target_rad: [0.0; MAX_GIMBAL_AXES],
                })
            }
            GimbalOperation::KeepingAlive { lease_generation }
            | GimbalOperation::OneShotAwaitingAck {
                lease_generation, ..
            } if allow_energized => Some(GimbalFrame {
                header: make_header(lease_generation, adopt_by_ns),
                cmd: GimbalCmdKind::KeepAlive,
                target_rad: [0.0; MAX_GIMBAL_AXES],
            }),
            GimbalOperation::Moving { .. }
            | GimbalOperation::KeepingAlive { .. }
            | GimbalOperation::OneShotPendingSend { .. }
            | GimbalOperation::OneShotAwaitingAck { .. } => None,
        };

        let Some(gimbal_frame) = maybe_frame else {
            return;
        };
        match hal_tx.send_frame(&HalRtFrame::GimbalFrame(gimbal_frame)) {
            Ok(_) => {
                outcome.gimbal_frame_sent = true;
                match self.exec.gimbal_op {
                    GimbalOperation::StopPendingSend { stop_generation } => {
                        self.exec.gimbal_op = GimbalOperation::StopAwaitingHalConfirm {
                            stop_generation,
                            sent_slot: device.slot,
                        };
                    }
                    GimbalOperation::OneShotPendingSend {
                        kind,
                        started_at_ns,
                    } if gimbal_frame.cmd == kind.to_hal_cmd() => {
                        self.exec.gimbal_op = GimbalOperation::OneShotAwaitingAck {
                            kind,
                            sent_slot: device.slot,
                            started_at_ns,
                            lease_generation: gimbal_frame.header.generation,
                        };
                    }
                    GimbalOperation::Moving {
                        ref mut lease_generation,
                        ..
                    }
                    | GimbalOperation::KeepingAlive {
                        ref mut lease_generation,
                    }
                    | GimbalOperation::OneShotAwaitingAck {
                        ref mut lease_generation,
                        ..
                    } if gimbal_frame.cmd == GimbalCmdKind::Move => {
                        *lease_generation = (*lease_generation).max(gimbal_frame.header.generation);
                    }
                    GimbalOperation::Idle
                    | GimbalOperation::Moving { .. }
                    | GimbalOperation::KeepingAlive { .. }
                    | GimbalOperation::OneShotPendingSend { .. }
                    | GimbalOperation::OneShotAwaitingAck { .. }
                    | GimbalOperation::StopAwaitingHalConfirm { .. } => {}
                }
            }
            Err(_) => {
                outcome.congestion_dropped = true;
                self.rt.congestion_drops = self.rt.congestion_drops.saturating_add(1);
            }
        }
    }
}

#[cfg(test)]
#[path = "gimbal_tests.rs"]
mod tests;
