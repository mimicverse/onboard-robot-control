// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Operational safety (`EmergencyStop`, `ClearEStop`) handlers for [`RobotKernel`].

use super::{PendingEmergencyTrip, RobotKernel};
#[cfg(any(test, feature = "test-support"))]
use crate::command_prep::{
    BridgeSlotCmd, ControlQuery, NormalizedControlRequest, PolicyPrepTable,
    normalize_control_request_off_rt,
};
use crate::command_prep::{RtCommandReply, RtRetiredResources};
use onboard_hardware_sdk::{
    clock::monotonic_ns,
    hal_rt::{ClearEStop, EmergencyTrip, HalRtChannel, HalRtFrame},
    transport::FramedTransport,
};
use onboard_robot_control_sdk::{ControlErrorCode, ExitAction, MotionPhase, TerminationReason};
#[cfg(any(test, feature = "test-support"))]
use onboard_robot_control_sdk::{ControlRequest, ControlResponse};
use std::io;
#[cfg(any(test, feature = "test-support"))]
use std::sync::atomic::AtomicU64;

/// Bounded pre-clear non-blocking HAL frame drain limit.
const MAX_SYNC_HAL_DRAIN_FRAMES: usize = 32;

impl RobotKernel {
    pub(super) fn handle_take_authority_rt(&mut self, expected_boot_id: u128) -> RtCommandReply {
        if expected_boot_id != 0 && expected_boot_id != self.authority.boot_id() {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "boot id mismatch on authority takeover",
            );
        }
        let taken = self.authority.take_authority_rt();
        self.refresh_snapshot_rt();
        RtCommandReply::AuthorityTaken {
            authority_epoch: taken.authority_epoch,
            generation: taken.generation,
            gimbal_generation: taken.gimbal_generation,
        }
    }

    /// Atomic takeover + targeted exit in ONE RT commit.
    pub(super) fn handle_take_authority_and_exit_rt(
        &mut self,
        expected_boot_id: u128,
        action: ExitAction,
        expected_generation: Option<u64>,
        now_ns: u64,
    ) -> RtCommandReply {
        if expected_boot_id != 0 && expected_boot_id != self.authority.boot_id() {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "boot id mismatch on authority takeover",
            );
        }
        if let Err(reply) = self.check_not_protecting_rt(
            "safety reflex is active; ordinary Stop and Release are blocked (hardware E-Stop only)",
        ) {
            return reply;
        }
        if let Some(exp) = expected_generation
            && (exp != self.authority.generation() || self.phase() == MotionPhase::Idle)
        {
            return self.reject_rt(
                ControlErrorCode::StaleGeneration,
                "generation mismatch on authority exit",
            );
        }
        if action == ExitAction::Stop
            && let Err((code, msg)) = self.check_stop_authorized_rt()
        {
            return self.reject_rt(code, msg);
        }
        let taken = self.authority.take_authority_rt();
        match action {
            ExitAction::Stop => {
                let device = self.exec.last_device;
                let _ = self.begin_controlled_stop_rt(
                    &device,
                    TerminationReason::Stopped,
                    false,
                    now_ns,
                );
            }
            ExitAction::Release => self.revoke_body_core_rt(TerminationReason::Released, false),
        }
        self.refresh_snapshot_rt();
        RtCommandReply::AuthorityTaken {
            authority_epoch: taken.authority_epoch,
            generation: self.authority.generation(),
            gimbal_generation: taken.gimbal_generation,
        }
    }

    /// Highest-priority defense-in-depth emergency stop on the 50 Hz RT thread.
    ///
    /// Immediately revokes all active body and gimbal motion, retiring any displaced `PolicyState`
    /// off-RT via [`RtRetiredResources`]. Skips redundant wire re-transmission when a non-zero
    /// `trip_id` is already confirmed latched by HAL or already pending confirmation.
    /// Guarantees `(0, 0, 0)` heap allocations/deallocations.
    pub fn handle_emergency_stop_rt<T: FramedTransport>(
        &mut self,
        trip_id: u64,
        reason_code: u16,
        now_ns: u64,
        hal: &mut HalRtChannel<T>,
    ) -> (RtCommandReply, RtRetiredResources) {
        let mut retired = RtRetiredResources::default();
        self.exec.deferred_retired.drain_into(&mut retired);
        let was_already_latched = self.exec.last_device.safety.estop_latched;
        let epoch_at_trip = self.exec.last_device.safety.estop_epoch;
        self.authority.bump_authority_epoch_rt();
        self.revoke_all_on_fault_rt(TerminationReason::EStop);
        self.exec.deferred_retired.drain_into(&mut retired);

        let already_confirmed_by_hal = trip_id != 0
            && self.exec.last_device.safety.estop_latched
            && self.exec.last_device.safety.last_estop_trip_id == trip_id;
        let already_pending_sent = trip_id != 0
            && self
                .exec
                .pending_emergency_trip
                .is_some_and(|p| p.trip.trip_id == trip_id && p.sent_to_hal);

        if !already_confirmed_by_hal && !already_pending_sent {
            let trip = EmergencyTrip {
                trip_id,
                reason_code,
                sent_at_ns: now_ns,
            };
            let sent_to_hal = match hal.send_frame(&HalRtFrame::EmergencyTrip(trip)) {
                Ok(_) => true,
                Err(_) => {
                    self.rt.congestion_drops = self.rt.congestion_drops.saturating_add(1);
                    false
                }
            };
            self.exec.pending_emergency_trip = Some(PendingEmergencyTrip {
                trip,
                sent_to_hal,
                was_already_latched,
                epoch_at_trip,
            });
        }

        self.refresh_snapshot_rt();
        (
            RtCommandReply::Accepted {
                generation: self.authority.generation(),
            },
            retired,
        )
    }

    /// Drains already-queued non-blocking HAL `DeviceState` frames, validates clear preconditions,
    /// and forwards `HalRtFrame::ClearEStop` non-blockingly on the RT thread (`(0, 0, 0)` allocs).
    ///
    /// Callers observe HAL's authoritative clear status on `GetSnapshot` via
    /// `safety.{clear_ack_seq, clear_reject_code, clear_accepted(), estop_epoch, allows_energization()}`.
    pub fn handle_clear_estop_rt<T: FramedTransport>(
        &mut self,
        expected_estop_epoch: u64,
        hal: &mut HalRtChannel<T>,
    ) -> RtCommandReply {
        let mut drained_any = false;
        for _ in 0..MAX_SYNC_HAL_DRAIN_FRAMES {
            match hal.recv_frame() {
                Ok(HalRtFrame::DeviceState(state)) => {
                    if !self.matches_hal_epoch(&state) {
                        self.revoke_all_on_fault_rt(TerminationReason::SafetyFault);
                        return self.reject_rt(
                            ControlErrorCode::SafetyInhibited,
                            "HAL DeviceState epoch mismatch with bound session",
                        );
                    }
                    self.observe_safety_only_rt(&state, monotonic_ns());
                    drained_any = true;
                }
                Ok(_) => {
                    drained_any = true;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(_) => {
                    if drained_any {
                        self.refresh_snapshot_rt();
                    }
                    return self.reject_rt(
                        ControlErrorCode::InternalError,
                        "failed to read HAL state before clearing E-Stop",
                    );
                }
            }
        }
        if drained_any {
            self.refresh_snapshot_rt();
        }

        if expected_estop_epoch == 0 {
            return self.reject_rt(
                ControlErrorCode::InvalidRequest,
                "expected E-Stop epoch must be non-zero",
            );
        }
        if self.exec.pending_emergency_trip.is_some() {
            return self.reject_rt(
                ControlErrorCode::SafetyInhibited,
                "cannot clear E-Stop while an E-Stop trip is pending HAL confirmation",
            );
        }
        // Gate ClearEStop on live hardware fault (`body.fault_mask`), NOT latched
        // `safety.fault_mask`, so recovered transient faults forward to HAL `try_clear_estop`
        // (HAL remains final authority and rejects if any live fault remains).
        if self.exec.last_device.body.fault_mask != 0 {
            return self.reject_rt(
                ControlErrorCode::SafetyInhibited,
                "cannot clear E-Stop while a live hardware fault is active",
            );
        }
        // Intentionally allow `ClearEStop` forwarding when `has_unconfirmed_axes()` is true so
        // HAL's physical `ClearVerify` probe can run and clear unconfirmed axes (HAL rejects with
        // `RejectCode::UnconfirmedAxesRemain` if verification fails).
        if expected_estop_epoch != self.exec.last_device.safety.estop_epoch {
            return self.reject_rt(ControlErrorCode::StaleGeneration, "E-Stop epoch mismatch");
        }
        if !self.exec.last_device.safety.needs_clear() {
            return self.reject_rt(
                ControlErrorCode::InvalidRequest,
                "no active safety inhibit latch requires clearing",
            );
        }
        let before_clear_ack_seq = self.exec.last_device.safety.clear_ack_seq;
        let before_estop_epoch = self.exec.last_device.safety.estop_epoch;
        if hal
            .send_frame(&HalRtFrame::ClearEStop(ClearEStop {
                expected_estop_epoch,
            }))
            .is_err()
        {
            return self.reject_rt(
                ControlErrorCode::InternalError,
                "failed to send E-Stop clear request to HAL",
            );
        }
        RtCommandReply::ClearDispatched {
            before_clear_ack_seq,
            before_estop_epoch,
            generation: self.authority.generation(),
        }
    }

    /// Direct in-process `control.sock` request handler (used by unit & invariant tests),
    /// sharing the exact `command_prep` normalization -> `handle_prepared_command_rt` path used
    /// in production.
    #[cfg(any(test, feature = "test-support"))]
    pub fn handle_control_request<T: FramedTransport>(
        &mut self,
        request: ControlRequest,
        policy_table: &PolicyPrepTable,
        now_ns: u64,
        hal: &mut HalRtChannel<T>,
    ) -> ControlResponse {
        let active_policy_idx = self.active_policy_idx().map(|i| i as u32);
        let next_pb_id = AtomicU64::new(self.playback_bank.peek_next_handle_id());
        match normalize_control_request_off_rt(
            request,
            policy_table,
            active_policy_idx,
            &next_pb_id,
        ) {
            Ok(NormalizedControlRequest::Query(ControlQuery::GetSnapshot)) => {
                ControlResponse::Snapshot(Box::new(self.build_motion_snapshot()))
            }
            Ok(NormalizedControlRequest::Query(ControlQuery::GetPlatformInfo)) => {
                ControlResponse::PlatformInfo(Box::new(self.build_platform_info()))
            }
            Ok(NormalizedControlRequest::Slot(BridgeSlotCmd::EmergencyStop {
                trip_id,
                reason_code,
            })) => {
                let (reply, retired) =
                    self.handle_emergency_stop_rt(trip_id, reason_code, now_ns, hal);
                drop(retired);
                reply.into_control_response()
            }
            Ok(NormalizedControlRequest::Slot(BridgeSlotCmd::ClearEStop {
                expected_estop_epoch,
            })) => self
                .handle_clear_estop_rt(expected_estop_epoch, hal)
                .into_control_response(),
            Ok(NormalizedControlRequest::Slot(BridgeSlotCmd::Prepared(action))) => {
                let (reply, retired) = self.handle_prepared_command_rt(action, now_ns);
                drop(retired);
                reply.into_control_response()
            }
            Err(err) => ControlResponse::Rejected {
                code: err.code,
                message: err.message,
                current_generation: self.authority.generation(),
            },
        }
    }
}
