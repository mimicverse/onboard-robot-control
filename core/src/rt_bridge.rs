// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Lean non-blocking SPSC fixed-slot bridge isolating the 50 Hz hard real-time thread (`rt-50hz`)
//! from the non-RT Control/IPC and command preparation thread (`control-ipc`).
//!
//! Strict guarantees on the 50 Hz RT thread:
//! - ZERO blocking `Mutex::lock()` calls (`try_lock()` only under disjoint atomic ownership)
//! - ZERO `Condvar` notifications, ZERO `waiter_thread` unparks, ZERO `thread::sleep`
//! - ZERO `serde_json` / playback / `PolicyState` allocation
//! - Wait-free `ipc_wakeup_eventfd` notification (`write(1u64)`, `(0, 0, 0)` alloc)
//! - Fresh `monotonic_ns()` read right at RT command adoption
//! - Retired heap resources dropped strictly on the non-RT Control/IPC thread

pub use crate::command_prep::BridgeSlotCmd;
use crate::{
    command_prep::{
        CommandPrepError, NormalizedControlRequest, PolicyPrepTable, RtCommandReply,
        RtRetiredResources, normalize_control_request_off_rt,
    },
    rt_loop::{RobotKernel, RtConsistentSnapshot, build_motion_snapshot_from_rt},
};
#[cfg(any(test, feature = "test-support"))]
use onboard_hardware_sdk::release::ActiveRelease;
use onboard_hardware_sdk::{hal_rt::HalRtChannel, transport::FramedTransport};
use onboard_robot_control_policy::{WorkerError, WorkerMissDiagnostics};
use onboard_robot_control_sdk::{ControlRequest, MotionSnapshot, PlatformInfo, monotonic_ns};
#[cfg(target_os = "linux")]
use rustix::event::{EventfdFlags, eventfd};
use std::{
    io,
    os::unix::io::{AsRawFd, OwnedFd, RawFd},
    sync::{
        Mutex, TryLockError,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    },
    time::Duration,
};

/// Control-period multiplier for single-flight IPC -> RT command round-trip timeout.
const COMMAND_ROUNDTRIP_PERIOD_MULT: u64 = 12;
const MIN_COMMAND_ROUNDTRIP_TIMEOUT: Duration = Duration::from_millis(250);

const MAILBOX_EMPTY: u8 = 0;
const MAILBOX_CMD_READY: u8 = 1;
const MAILBOX_RT_BUSY: u8 = 2;
const MAILBOX_REPLY_READY: u8 = 3;

#[cfg(any(test, feature = "test-support"))]
const ZERO_RELEASE: ActiveRelease = ActiveRelease {
    revision: 0,
    platform_digest: [0u8; 32],
    catalog_digest: [0u8; 32],
    approval_digest: [0u8; 32],
    catalog_generation: 0,
};

/// Exact 3-way outcome of cancelling a timed-out RT mailbox command.
///
/// Guarantees a command already claimed by the 50 Hz RT thread (`MAILBOX_RT_BUSY`) is NEVER
/// collapsed into a clean pre-claim rejection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancelPendingOutcome {
    CancelledBeforeClaim,
    Completed(RtCommandReply),
    ClaimedByRt,
}

struct MailboxRequest {
    cmd_seq: u64,
    cmd: BridgeSlotCmd,
}

struct RtReplyEnvelope {
    cmd_seq: u64,
    reply: RtCommandReply,
    _retired: RtRetiredResources,
}

/// Off-RT diagnostic snapshot of an RT inference worker revocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkerErrorReport {
    pub slot: u64,
    pub error: WorkerError,
    pub diag: WorkerMissDiagnostics,
}

fn create_eventfd() -> io::Result<Option<OwnedFd>> {
    #[cfg(target_os = "linux")]
    {
        eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC)
            .map(Some)
            .map_err(|e| io::Error::from_raw_os_error(e.raw_os_error()))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(None)
    }
}

fn write_eventfd(fd: Option<&OwnedFd>) {
    if let Some(fd) = fd {
        let one = 1u64.to_ne_bytes();
        let _ = rustix::io::write(fd, &one);
    }
}

fn drain_eventfd(fd: Option<&OwnedFd>) {
    if let Some(fd) = fd {
        let mut buf = [0u8; 8];
        let _ = rustix::io::read(fd, &mut buf);
    }
}

#[cfg(any(test, feature = "test-support"))]
fn default_platform_info(
    initial_snapshot: &RtConsistentSnapshot,
    policy_table: &PolicyPrepTable,
) -> PlatformInfo {
    PlatformInfo {
        boot_id: initial_snapshot.boot_id,
        hal_boot_id: initial_snapshot.hal_boot_id,
        hal_capabilities: 0,
        active_release: ZERO_RELEASE,
        topology_sha256: [0u8; 32],
        calibration_sha256: [0u8; 32],
        resolved_limits_sha256: [0u8; 32],
        control_period_ns: policy_table.period_ns(),
        body_joints: Vec::new(),
        policies: Vec::new(),
    }
}

/// Shared non-blocking SPSC fixed-slot bridge between the 50 Hz RT thread and `control-ipc`.
pub struct RtSharedBridge {
    snapshot_slot: Mutex<RtConsistentSnapshot>,
    policy_table: PolicyPrepTable,
    platform_info: PlatformInfo,
    next_playback_handle_id: AtomicU64,
    next_cmd_seq: AtomicU64,
    mailbox_state: AtomicU8,
    cmd_slot: Mutex<Option<MailboxRequest>>,
    reply_slot: Mutex<Option<RtReplyEnvelope>>,
    wakeup_eventfd: Option<OwnedFd>,
    ipc_wakeup_eventfd: Option<OwnedFd>,
    rt_alive: AtomicBool,
    worker_error_slot: Mutex<Option<(u64, WorkerError, WorkerMissDiagnostics)>>,
}

impl RtSharedBridge {
    #[cfg(any(test, feature = "test-support"))]
    pub fn new(initial_snapshot: RtConsistentSnapshot, policy_table: PolicyPrepTable) -> Self {
        let info = default_platform_info(&initial_snapshot, &policy_table);
        Self::with_platform_info(initial_snapshot, policy_table, info)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn with_platform_info(
        initial_snapshot: RtConsistentSnapshot,
        policy_table: PolicyPrepTable,
        platform_info: PlatformInfo,
    ) -> Self {
        Self::from_parts(
            initial_snapshot,
            policy_table,
            platform_info,
            create_eventfd().ok().flatten(),
            create_eventfd().ok().flatten(),
        )
    }

    /// Strict production constructor failing closed if Linux `eventfd` creation fails.
    pub fn try_with_platform_info(
        initial_snapshot: RtConsistentSnapshot,
        policy_table: PolicyPrepTable,
        platform_info: PlatformInfo,
    ) -> io::Result<Self> {
        Ok(Self::from_parts(
            initial_snapshot,
            policy_table,
            platform_info,
            create_eventfd()?,
            create_eventfd()?,
        ))
    }

    fn from_parts(
        initial_snapshot: RtConsistentSnapshot,
        policy_table: PolicyPrepTable,
        platform_info: PlatformInfo,
        wakeup_eventfd: Option<OwnedFd>,
        ipc_wakeup_eventfd: Option<OwnedFd>,
    ) -> Self {
        Self {
            snapshot_slot: Mutex::new(initial_snapshot),
            policy_table,
            platform_info,
            next_playback_handle_id: AtomicU64::new(1),
            next_cmd_seq: AtomicU64::new(1),
            mailbox_state: AtomicU8::new(MAILBOX_EMPTY),
            cmd_slot: Mutex::new(None),
            reply_slot: Mutex::new(None),
            wakeup_eventfd,
            ipc_wakeup_eventfd,
            rt_alive: AtomicBool::new(true),
            worker_error_slot: Mutex::new(None),
        }
    }

    pub fn wakeup_raw_fd(&self) -> Option<RawFd> {
        self.wakeup_eventfd.as_ref().map(AsRawFd::as_raw_fd)
    }

    pub fn ipc_wakeup_raw_fd(&self) -> Option<RawFd> {
        self.ipc_wakeup_eventfd.as_ref().map(AsRawFd::as_raw_fd)
    }

    pub fn notify_rt_wakeup(&self) {
        write_eventfd(self.wakeup_eventfd.as_ref());
    }

    pub fn drain_rt_wakeup_rt(&self) {
        drain_eventfd(self.wakeup_eventfd.as_ref());
    }

    pub fn notify_ipc_wakeup_rt(&self) {
        write_eventfd(self.ipc_wakeup_eventfd.as_ref());
    }

    pub fn drain_ipc_wakeup_off_rt(&self) {
        drain_eventfd(self.ipc_wakeup_eventfd.as_ref());
    }

    pub fn record_worker_error_rt(&self, slot: u64, err: WorkerError, diag: WorkerMissDiagnostics) {
        let guard = match self.worker_error_slot.try_lock() {
            Ok(g) => Some(g),
            Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        if let Some(mut g) = guard {
            *g = Some((slot, err, diag));
        }
    }

    pub fn poll_worker_error_off_rt(&self) -> Option<WorkerErrorReport> {
        let mut guard = self
            .worker_error_slot
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let (slot, error, diag) = guard.take()?;
        Some(WorkerErrorReport { slot, error, diag })
    }

    pub fn is_rt_alive(&self) -> bool {
        self.rt_alive.load(Ordering::Acquire)
    }

    pub fn mark_rt_exited(&self) {
        self.rt_alive.store(false, Ordering::Release);
        self.notify_ipc_wakeup_rt();
    }

    /// Publishes the latest fixed-size `Copy` RT snapshot without ever blocking or allocating.
    pub fn publish_snapshot_rt(&self, snapshot: RtConsistentSnapshot) {
        let guard = match self.snapshot_slot.try_lock() {
            Ok(g) => Some(g),
            Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        if let Some(mut g) = guard {
            *g = snapshot;
            drop(g);
            self.notify_ipc_wakeup_rt();
        }
    }

    /// Serves at most one pending pre-prepared control command on the 50 Hz RT thread with
    /// `(0, 0, 0)` heap allocations/deallocations and zero blocking locks.
    pub fn poll_and_handle_command_rt<T: FramedTransport>(
        &self,
        kernel: &mut RobotKernel,
        hal: &mut HalRtChannel<T>,
    ) -> bool {
        if self
            .mailbox_state
            .compare_exchange(
                MAILBOX_CMD_READY,
                MAILBOX_RT_BUSY,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return false;
        }
        let slot_cmd = match self.cmd_slot.try_lock() {
            Ok(mut guard) => guard.take(),
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner().take(),
            Err(TryLockError::WouldBlock) => {
                self.mailbox_state
                    .store(MAILBOX_CMD_READY, Ordering::Release);
                return false;
            }
        };
        let Some(MailboxRequest { cmd_seq, cmd }) = slot_cmd else {
            self.mailbox_state.store(MAILBOX_EMPTY, Ordering::Release);
            return false;
        };

        let now_ns = monotonic_ns();
        let (reply, retired) = match cmd {
            BridgeSlotCmd::Prepared(prepared) => {
                kernel.handle_prepared_command_rt(prepared, now_ns)
            }
            BridgeSlotCmd::EmergencyStop {
                trip_id,
                reason_code,
            } => kernel.handle_emergency_stop_rt(trip_id, reason_code, now_ns, hal),
            BridgeSlotCmd::ClearEStop {
                expected_estop_epoch,
            } => (
                kernel.handle_clear_estop_rt(expected_estop_epoch, hal),
                RtRetiredResources::default(),
            ),
        };

        self.publish_snapshot_rt(*kernel.rt_snapshot());
        let reply_guard = match self.reply_slot.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        if let Some(mut slot) = reply_guard {
            if let Some(old) = slot.replace(RtReplyEnvelope {
                cmd_seq,
                reply,
                _retired: retired,
            }) {
                kernel.stash_deferred_retired_rt(old._retired);
            }
            drop(slot);
            self.mailbox_state
                .store(MAILBOX_REPLY_READY, Ordering::Release);
            self.notify_ipc_wakeup_rt();
        } else {
            // Never drop retired heap payloads on the 50 Hz RT thread and never leave
            // `mailbox_state` permanently deadlocked in `MAILBOX_RT_BUSY`.
            kernel.stash_deferred_retired_rt(retired);
            self.mailbox_state.store(MAILBOX_EMPTY, Ordering::Release);
            self.notify_ipc_wakeup_rt();
        }
        true
    }

    /// Reclaims any completed orphaned reply and drops retired heap resources strictly off-RT.
    pub fn reclaim_completed_off_rt(&self) -> bool {
        if self.mailbox_state.load(Ordering::Acquire) != MAILBOX_REPLY_READY {
            return false;
        }
        let stale = self
            .reply_slot
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        drop(stale);
        self.mailbox_state.store(MAILBOX_EMPTY, Ordering::Release);
        true
    }

    pub fn latest_snapshot(&self) -> MotionSnapshot {
        let rt_snap = self.latest_rt_snapshot();
        let active_policy_id = rt_snap
            .active_policy_idx
            .and_then(|idx| self.policy_table.policy_id(idx as usize));
        build_motion_snapshot_from_rt(&rt_snap, active_policy_id)
    }

    pub fn platform_info(&self) -> PlatformInfo {
        self.platform_info.clone()
    }

    fn latest_rt_snapshot(&self) -> RtConsistentSnapshot {
        *self.snapshot_slot.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn current_generation(&self) -> u64 {
        self.latest_rt_snapshot().generation
    }

    pub fn command_roundtrip_timeout(&self) -> Duration {
        Duration::from_nanos(
            COMMAND_ROUNDTRIP_PERIOD_MULT.saturating_mul(self.policy_table.period_ns()),
        )
        .max(MIN_COMMAND_ROUNDTRIP_TIMEOUT)
    }

    pub fn normalize_request_off_rt(
        &self,
        request: ControlRequest,
    ) -> Result<NormalizedControlRequest, CommandPrepError> {
        let active_policy_idx = self.latest_rt_snapshot().active_policy_idx;
        normalize_control_request_off_rt(
            request,
            &self.policy_table,
            active_policy_idx,
            &self.next_playback_handle_id,
        )
    }

    #[allow(clippy::result_large_err)]
    pub fn try_submit_nonblocking_off_rt(&self, cmd: BridgeSlotCmd) -> Result<u64, BridgeSlotCmd> {
        if !self.is_rt_alive() {
            return Err(cmd);
        }
        self.reclaim_completed_off_rt();
        if self.mailbox_state.load(Ordering::Acquire) != MAILBOX_EMPTY {
            return Err(cmd);
        }
        let cmd_seq = self.next_cmd_seq.fetch_add(1, Ordering::Relaxed);
        *self.cmd_slot.lock().unwrap_or_else(|p| p.into_inner()) =
            Some(MailboxRequest { cmd_seq, cmd });
        *self.reply_slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
        self.mailbox_state
            .store(MAILBOX_CMD_READY, Ordering::Release);
        self.notify_rt_wakeup();
        Ok(cmd_seq)
    }

    pub fn try_take_reply_nonblocking_off_rt(
        &self,
        expected_cmd_seq: u64,
    ) -> Option<RtCommandReply> {
        if self.mailbox_state.load(Ordering::Acquire) != MAILBOX_REPLY_READY {
            return None;
        }
        let mut guard = self.reply_slot.lock().unwrap_or_else(|p| p.into_inner());
        if guard.as_ref().map(|env| env.cmd_seq) != Some(expected_cmd_seq) {
            return None;
        }
        let envelope = guard.take()?;
        drop(guard);
        self.mailbox_state.store(MAILBOX_EMPTY, Ordering::Release);
        let reply = envelope.reply;
        drop(envelope._retired);
        Some(reply)
    }

    /// Cancels an unclaimed pending command, reaps a completed reply, or reports `ClaimedByRt`
    /// when the 50 Hz RT thread already owns the mailbox slot (NEVER collapses `RT_BUSY` to clean cancel).
    pub fn cancel_pending_off_rt(&self, expected_cmd_seq: u64) -> CancelPendingOutcome {
        if self.mailbox_state.load(Ordering::Acquire) == MAILBOX_CMD_READY {
            let mut cmd_guard = self.cmd_slot.lock().unwrap_or_else(|p| p.into_inner());
            if cmd_guard.as_ref().map(|req| req.cmd_seq) == Some(expected_cmd_seq)
                && self
                    .mailbox_state
                    .compare_exchange(
                        MAILBOX_CMD_READY,
                        MAILBOX_EMPTY,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                let _ = cmd_guard.take();
                return CancelPendingOutcome::CancelledBeforeClaim;
            }
        }
        if let Some(reply) = self.try_take_reply_nonblocking_off_rt(expected_cmd_seq) {
            return CancelPendingOutcome::Completed(reply);
        }
        CancelPendingOutcome::ClaimedByRt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_robot_control_policy::EvaluationFailureKind;

    #[test]
    fn worker_error_report_and_eventfd_wakeup_round_trip() {
        let bridge =
            RtSharedBridge::new(RtConsistentSnapshot::default(), PolicyPrepTable::default());
        #[cfg(target_os = "linux")]
        {
            assert!(bridge.wakeup_raw_fd().is_some());
            assert!(bridge.ipc_wakeup_raw_fd().is_some());
        }
        bridge.notify_rt_wakeup();
        bridge.drain_rt_wakeup_rt();
        bridge.notify_ipc_wakeup_rt();
        bridge.drain_ipc_wakeup_off_rt();

        assert!(bridge.poll_worker_error_off_rt().is_none());
        let expected_diag = WorkerMissDiagnostics {
            wakeup_us: 120,
            eval_us: 14_950,
            total_us: 15_070,
            budget_us: 15_000,
            failure_kind: EvaluationFailureKind::NonFiniteOutput,
            policy_idx: 2,
            slot: 42,
        };
        bridge.record_worker_error_rt(42, WorkerError::InferenceFailed, expected_diag);
        let rep = bridge
            .poll_worker_error_off_rt()
            .expect("expected WorkerErrorReport");
        assert_eq!(rep.slot, 42);
        assert_eq!(rep.error, WorkerError::InferenceFailed);
        assert_eq!(rep.diag, expected_diag);
        assert!(bridge.poll_worker_error_off_rt().is_none());
    }

    #[test]
    fn cancel_pending_off_rt_distinguishes_before_claim_completed_and_claimed_by_rt() {
        let bridge =
            RtSharedBridge::new(RtConsistentSnapshot::default(), PolicyPrepTable::default());

        // 1. Unclaimed MAILBOX_CMD_READY -> CancelledBeforeClaim.
        let Ok(seq1) = bridge.try_submit_nonblocking_off_rt(BridgeSlotCmd::ClearEStop {
            expected_estop_epoch: 1,
        }) else {
            panic!("submit seq1 failed");
        };
        assert_eq!(
            bridge.cancel_pending_off_rt(seq1),
            CancelPendingOutcome::CancelledBeforeClaim
        );
        assert_eq!(bridge.mailbox_state.load(Ordering::Acquire), MAILBOX_EMPTY);

        // 2. RT already claimed (MAILBOX_RT_BUSY) -> ClaimedByRt (NEVER CancelledBeforeClaim).
        let Ok(seq2) = bridge.try_submit_nonblocking_off_rt(BridgeSlotCmd::ClearEStop {
            expected_estop_epoch: 2,
        }) else {
            panic!("submit seq2 failed");
        };
        bridge
            .mailbox_state
            .store(MAILBOX_RT_BUSY, Ordering::Release);
        assert_eq!(
            bridge.cancel_pending_off_rt(seq2),
            CancelPendingOutcome::ClaimedByRt
        );

        // 3. RT published reply (MAILBOX_REPLY_READY) -> Completed(reply).
        *bridge.reply_slot.lock().unwrap() = Some(RtReplyEnvelope {
            cmd_seq: seq2,
            reply: RtCommandReply::Accepted { generation: 7 },
            _retired: RtRetiredResources::default(),
        });
        bridge
            .mailbox_state
            .store(MAILBOX_REPLY_READY, Ordering::Release);
        assert_eq!(
            bridge.cancel_pending_off_rt(seq2),
            CancelPendingOutcome::Completed(RtCommandReply::Accepted { generation: 7 })
        );
        assert_eq!(bridge.mailbox_state.load(Ordering::Acquire), MAILBOX_EMPTY);
    }

    #[test]
    fn poll_and_handle_command_rt_recovers_poisoned_and_contended_reply_slot_without_deadlock() {
        use crate::{
            config::KernelTimingConfig, preload::KernelPolicyCatalog, rt_loop::KernelIdentity,
        };
        use onboard_hardware_sdk::hal_rt::MAX_BODY_JOINTS;
        use std::sync::Arc;

        struct NoopTransport;
        impl FramedTransport for NoopTransport {
            fn send_packet(&mut self, _payload: &[u8]) -> io::Result<()> {
                Ok(())
            }
            fn recv_packet(&mut self, _out: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::WouldBlock, "empty"))
            }
        }

        let mut kernel = RobotKernel::new(
            KernelIdentity {
                boot_id: 0xAA,
                hal_boot_id: 0xBB,
                active_release: ActiveRelease {
                    revision: 1,
                    platform_digest: [0x11; 32],
                    catalog_digest: [0x22; 32],
                    approval_digest: [0x33; 32],
                    catalog_generation: 1,
                },
                connection_epoch: 1,
                hal_capabilities: 0,
                joint_names: (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect(),
                topology_sha256: [0x11; 32],
                calibration_sha256: [0x22; 32],
                resolved_limits_sha256: [0x33; 32],
                body_limits_rad: [[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS]
                    .to_vec(),
            },
            KernelPolicyCatalog::default(),
            KernelTimingConfig::default(),
        )
        .expect("kernel");
        let mut hal = HalRtChannel::new(NoopTransport);
        let bridge = Arc::new(RtSharedBridge::new(
            *kernel.rt_snapshot(),
            PolicyPrepTable::default(),
        ));

        // 1. Poison `reply_slot` on a panicking thread, then submit and handle a command on RT.
        let bridge_for_poison = Arc::clone(&bridge);
        let _ = std::thread::spawn(move || {
            let _guard = bridge_for_poison.reply_slot.lock().unwrap();
            panic!("intentional poison");
        })
        .join();
        assert!(bridge.reply_slot.is_poisoned());

        let Ok(seq_poison) = bridge.try_submit_nonblocking_off_rt(BridgeSlotCmd::EmergencyStop {
            trip_id: 1,
            reason_code: 2,
        }) else {
            panic!("submit after poison must succeed");
        };
        assert!(bridge.poll_and_handle_command_rt(&mut kernel, &mut hal));
        assert_eq!(
            bridge.mailbox_state.load(Ordering::Acquire),
            MAILBOX_REPLY_READY
        );
        let reply = bridge
            .try_take_reply_nonblocking_off_rt(seq_poison)
            .expect("poisoned reply_slot must recover and deliver reply");
        assert!(matches!(reply, RtCommandReply::Accepted { .. }));
        assert_eq!(bridge.mailbox_state.load(Ordering::Acquire), MAILBOX_EMPTY);

        // 2. Hold `reply_slot` lock (`WouldBlock`) during RT handling -> mailbox resets to EMPTY
        //    instead of deadlocking permanently in `MAILBOX_RT_BUSY`.
        let Ok(_seq_contended) =
            bridge.try_submit_nonblocking_off_rt(BridgeSlotCmd::EmergencyStop {
                trip_id: 2,
                reason_code: 3,
            })
        else {
            panic!("submit before contention must succeed");
        };
        let held_reply = bridge.reply_slot.lock().unwrap_or_else(|p| p.into_inner());
        assert!(bridge.poll_and_handle_command_rt(&mut kernel, &mut hal));
        drop(held_reply);
        assert_eq!(
            bridge.mailbox_state.load(Ordering::Acquire),
            MAILBOX_EMPTY,
            "contended reply_slot must never deadlock mailbox in MAILBOX_RT_BUSY"
        );
    }
}
