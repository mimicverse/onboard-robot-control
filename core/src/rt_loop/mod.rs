// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pure 50 Hz hard real-time safety and policy microkernel (`S[n] -> A[n]`).
//!
//! Guarantees `(0, 0, 0)` heap allocations across active, switching, congestion,
//! revocation, and fault paths inside [`RobotKernel::tick_rt`].
//! All internal state groups on [`RobotKernel`] are strictly private.

mod control;
mod gimbal;
mod motion;
mod ops;
mod reflex;
mod snapshot;
mod state;
mod timing;

pub use crate::config::{
    CONTROL_PERIOD_NS, DEFAULT_ADOPT_BUDGET_NS, DEFAULT_INFERENCE_BUDGET_NS, KernelTimingConfig,
    RateRamp, SettlePlan, StopPlan,
};
pub use crate::preload::{
    KernelPolicyCatalog, PolicySlotId, PreloadOutcome, PreloadedSafetyReflex, RegisteredPolicy,
    RegisteredPolicyKind,
};
pub use snapshot::{RtConsistentSnapshot, build_motion_snapshot_from_rt, is_ready_off};

use crate::{
    authority::AuthorityLedger,
    command_prep::RtRetiredResources,
    config::{
        find_unique_safety_reflex_index, invalid_data, pack_body_limits_f32, topology_body_mask,
        validate_joint_names,
    },
    playback::PlaybackBank,
    settling::PhysicalSettlingTracker,
};
use onboard_hardware_sdk::{
    clock::monotonic_ns,
    hal_rt::{DeviceState, HalRtChannel, HalRtFrame, MAX_BODY_JOINTS, SlowSensors},
    release::ActiveRelease,
    transport::FramedTransport,
};
use onboard_robot_control_policy::{
    CompiledEntryGate, FallReflexRuntime, InferenceWorker, MAX_MAILBOX_SNAPSHOT_WORDS,
    RtPriorityOutcome, WorkerError, WorkerMissDiagnostics,
};
use onboard_robot_control_sdk::{
    MotionMode, MotionPhase, PlatformInfo, PlatformJointInfo, TerminationReason,
};
use state::{
    ActiveManualBody, ActivePlaybackBody, ActivePolicyBody, BodyExecutor, DeferredRetiredResources,
    DriftOrigin, GimbalDriftMonitor, GimbalOneShotKind, GimbalOperation, MaskShrinkWatch,
    PendingEmergencyTrip, PolicyPhase, StoppablePhase,
};
use std::io;

/// Per-tick monotonic deadline and staleness parameters passed to body actuation stepping.
#[derive(Clone, Copy)]
struct BodyTickTiming {
    now_ns: u64,
    adopt_by_ns: u64,
    safety_adopt_by_ns: u64,
    inference_deadline_ns: u64,
    feedback_stale: bool,
    conn_epoch: u64,
}

/// RT tick telemetry summary returned by [`RobotKernel::tick_rt`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RtTickOutcome {
    pub body_frame_sent: bool,
    pub gimbal_frame_sent: bool,
    pub congestion_dropped: bool,
    pub inference_missed: bool,
    pub worker_error: Option<WorkerError>,
    pub worker_miss_diag: WorkerMissDiagnostics,
}

/// Private immutable kernel configuration & release identity anchors.
struct KernelConfigState {
    timing: KernelTimingConfig,
    active_release: ActiveRelease,
    hal_boot_id: u128,
    connection_epoch: u64,
    hal_capabilities: u64,
    joint_names: Vec<String>,
    topology_sha256: [u8; 32],
    calibration_sha256: [u8; 32],
    resolved_limits_sha256: [u8; 32],
    body_limits_rad: [[f32; 2]; MAX_BODY_JOINTS],
}

/// Private active body/gimbal execution and HAL safety mirror state.
///
/// Body & fall-reflex ownership lives solely on `body: BodyExecutor`,
/// gimbal active/stop ownership lives solely on `gimbal_op: GimbalOperation`.
struct ActiveExecutionState {
    body: BodyExecutor,
    deferred_retired: DeferredRetiredResources,
    termination_reason: TerminationReason,
    /// Generation stamped into active `ActuationFrame.header.generation` (stays stable during
    /// controlled `Stopping` decel even after `Stop` bumps `authority.generation` for CAS fencing).
    active_output_generation: u64,
    /// Expected energized body joint mask & shrink verification state.
    expected_active_mask: u32,
    mask_shrink: MaskShrinkWatch,
    /// Defense-in-depth latched `EmergencyStop` trip retried on `WouldBlock`.
    pending_emergency_trip: Option<PendingEmergencyTrip>,
    last_device: DeviceState,
    last_slow: Option<SlowSensors>,
    last_estop_epoch: u64,
    last_estop_latched: bool,
    gimbal_op: GimbalOperation,
    gimbal_drift: GimbalDriftMonitor,
    reflex_trigger_seq: u64,
}

use timing::{RtTimingTracker, is_body_feedback_fresh};

/// Private settling tracker, published snapshot, rolling latency metrics, and congestion counter.
struct RtRuntimeState {
    settling: PhysicalSettlingTracker,
    snapshot: RtConsistentSnapshot,
    timing: RtTimingTracker,
    congestion_drops: u64,
}

/// Private pre-allocated RT scratch buffers (ZERO heap allocation inside `tick_rt`).
struct RtScratchBuffers {
    obs_snapshot_buf: Box<[f64; MAX_MAILBOX_SNAPSHOT_WORDS]>,
    has_prev_action: bool,
    out_positions_buf: [f64; MAX_BODY_JOINTS],
    out_raw_action_buf: [f64; MAX_BODY_JOINTS],
}

/// Pure 50 Hz hard real-time safety and policy microkernel (`robot-core`).
pub struct RobotKernel {
    config: KernelConfigState,
    authority: AuthorityLedger,
    playback_bank: PlaybackBank,
    policies: Vec<RegisteredPolicy>,
    worker: Option<InferenceWorker>,
    fall_reflex: Option<FallReflexRuntime>,
    exec: ActiveExecutionState,
    rt: RtRuntimeState,
    scratch: RtScratchBuffers,
}

/// Single selected entry condition for a `safety_reflex` policy.
pub(super) enum ReflexEntryCondition<'a> {
    ExplicitGate(&'a CompiledEntryGate),
    UprightFallback {
        stand_hold_targets_rad: [f32; MAX_BODY_JOINTS],
        arm_gravity_target: Option<[f64; 3]>,
    },
}

/// Boot-time identity, active release, verified digests, physical limits, and HAL binding for
/// [`RobotKernel::new`].
pub struct KernelIdentity {
    pub boot_id: u128,
    pub hal_boot_id: u128,
    pub active_release: ActiveRelease,
    pub connection_epoch: u64,
    pub hal_capabilities: u64,
    pub joint_names: Vec<String>,
    pub topology_sha256: [u8; 32],
    pub calibration_sha256: [u8; 32],
    pub resolved_limits_sha256: [u8; 32],
    pub body_limits_rad: Vec<[f64; 2]>,
}

impl RobotKernel {
    pub fn new(
        identity: KernelIdentity,
        catalog: KernelPolicyCatalog,
        timing: KernelTimingConfig,
    ) -> io::Result<Self> {
        timing.validate()?;
        validate_joint_names(&identity.joint_names)?;
        let body_limits_rad =
            pack_body_limits_f32(&identity.body_limits_rad, identity.joint_names.len())?;
        let topo_mask = topology_body_mask(identity.joint_names.len());
        if catalog.registered.len() != catalog.worker_slots.len() {
            return Err(invalid_data(
                "policy catalog registered descriptors count differs from worker_slots count",
            ));
        }
        let reflex_idx = find_unique_safety_reflex_index(
            &catalog.registered,
            RegisteredPolicy::is_safety_reflex,
        )?;
        match (reflex_idx, catalog.safety_reflex.as_ref()) {
            (Some(idx), Some(preloaded)) if preloaded.slot_id.as_usize() == idx => {}
            (None, None) => {}
            _ => {
                return Err(invalid_data(
                    "policy catalog safety_reflex runtime payload inconsistent with registered SafetyReflex descriptor",
                ));
            }
        }
        for (idx, reg) in catalog.registered.iter().enumerate() {
            if reg.slot_id.as_usize() != idx {
                return Err(invalid_data(format!(
                    "registered policy {} slot_id ({}) differs from catalog index ({idx})",
                    reg.policy_id,
                    reg.slot_id.as_u32()
                )));
            }
            if reg.approved_entry_digest == [0u8; 32] {
                return Err(invalid_data(format!(
                    "registered policy {} requires non-zero approved_entry_digest",
                    reg.policy_id
                )));
            }
            if reg.approved_approval_digest == [0u8; 32]
                || reg.approved_approval_digest != identity.active_release.approval_digest
                || reg.approved_catalog_generation == 0
                || reg.approved_catalog_generation != identity.active_release.catalog_generation
            {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "registered policy {} approval binding differs from active_release",
                        reg.policy_id
                    ),
                ));
            }
            if let RegisteredPolicyKind::SafetyReflex { stop_plan, .. } = &reg.kind
                && stop_plan.is_zero_rates()
            {
                return Err(invalid_data(format!(
                    "registered safety_reflex policy {} forbids ZeroRates stop_plan",
                    reg.policy_id
                )));
            }
            let policy_allowed = match (&reg.kind, catalog.safety_reflex.as_ref()) {
                (RegisteredPolicyKind::SafetyReflex { .. }, Some(preloaded)) => {
                    topo_mask & preloaded.bound_axes.body_mask_u32()
                }
                _ => topo_mask & topology_body_mask(reg.action_words),
            };
            if reg.active_mask == 0 || (reg.active_mask & !policy_allowed) != 0 {
                return Err(invalid_data(format!(
                    "registered policy {} active_mask (0x{:x}) exceeds topology/policy body mask (0x{:x})",
                    reg.policy_id, reg.active_mask, policy_allowed
                )));
            }
        }
        let fall_reflex = match catalog.safety_reflex {
            Some(preloaded) => Some(FallReflexRuntime::new(preloaded)?),
            None => None,
        };
        let worker = if catalog.worker_slots.is_empty() {
            None
        } else {
            Some(InferenceWorker::spawn(catalog.worker_slots)?)
        };
        let mut kernel = Self {
            authority: AuthorityLedger::new(identity.boot_id),
            config: KernelConfigState {
                timing,
                active_release: identity.active_release,
                hal_boot_id: identity.hal_boot_id,
                connection_epoch: identity.connection_epoch,
                hal_capabilities: identity.hal_capabilities,
                joint_names: identity.joint_names,
                topology_sha256: identity.topology_sha256,
                calibration_sha256: identity.calibration_sha256,
                resolved_limits_sha256: identity.resolved_limits_sha256,
                body_limits_rad,
            },
            playback_bank: PlaybackBank::new(),
            policies: catalog.registered,
            worker,
            fall_reflex,
            exec: ActiveExecutionState {
                body: BodyExecutor::Standby,
                deferred_retired: DeferredRetiredResources::default(),
                termination_reason: TerminationReason::None,
                active_output_generation: 0,
                expected_active_mask: 0,
                mask_shrink: MaskShrinkWatch::Idle,
                pending_emergency_trip: None,
                last_device: DeviceState::fail_closed(),
                last_slow: None,
                last_estop_epoch: 0,
                last_estop_latched: false,
                gimbal_op: GimbalOperation::Idle,
                gimbal_drift: GimbalDriftMonitor::default(),
                reflex_trigger_seq: 0,
            },
            rt: RtRuntimeState {
                settling: PhysicalSettlingTracker::new(),
                snapshot: RtConsistentSnapshot::default(),
                timing: RtTimingTracker::default(),
                congestion_drops: 0,
            },
            scratch: RtScratchBuffers {
                obs_snapshot_buf: Box::new([0.0; MAX_MAILBOX_SNAPSHOT_WORDS]),
                has_prev_action: false,
                out_positions_buf: [0.0; MAX_BODY_JOINTS],
                out_raw_action_buf: [0.0; MAX_BODY_JOINTS],
            },
        };
        kernel.refresh_snapshot_rt();
        Ok(kernel)
    }

    pub const fn boot_id(&self) -> u128 {
        self.authority.boot_id()
    }

    pub const fn generation(&self) -> u64 {
        self.authority.generation()
    }

    pub const fn authority_epoch(&self) -> u64 {
        self.authority.authority_epoch()
    }

    pub const fn gimbal_generation(&self) -> u64 {
        self.authority.gimbal().generation
    }

    pub const fn hal_capabilities(&self) -> u64 {
        self.config.hal_capabilities
    }

    /// Returns `true` iff `device.epoch` matches the handshake-bound `(hal_boot_id, connection_epoch)`.
    #[inline]
    pub const fn matches_hal_epoch(&self, device: &DeviceState) -> bool {
        device.epoch.hal_boot_id == self.config.hal_boot_id
            && device.epoch.connection_epoch == self.config.connection_epoch
    }

    /// Returns the explicit RT scheduling outcome attained by the spawned `ort-worker` thread,
    /// or `None` when no policies were loaded.
    pub fn worker_rt_priority(&self) -> Option<RtPriorityOutcome> {
        self.worker
            .as_ref()
            .map(InferenceWorker::worker_rt_priority)
    }

    pub const fn mode(&self) -> MotionMode {
        self.exec.body.mode()
    }

    pub const fn phase(&self) -> MotionPhase {
        self.exec.body.phase()
    }

    pub const fn termination_reason(&self) -> TerminationReason {
        self.exec.termination_reason
    }

    pub const fn congestion_drops(&self) -> u64 {
        self.rt.congestion_drops
    }

    pub const fn is_fall_reflex_active(&self) -> bool {
        self.exec.body.is_protecting()
    }

    pub(super) const fn active_policy_idx(&self) -> Option<usize> {
        match &self.exec.body {
            BodyExecutor::Policy(p) => Some(p.policy_idx),
            BodyExecutor::Protecting(_) => match self.fall_reflex.as_ref() {
                Some(r) => Some(r.slot_id().as_usize()),
                None => None,
            },
            BodyExecutor::Standby | BodyExecutor::Manual(_) | BodyExecutor::Playback(_) => None,
        }
    }

    /// Re-stashes retired heap payloads on the kernel so the 50 Hz RT thread never drops heap
    /// memory if `reply_slot.try_lock()` hits `WouldBlock`.
    pub(crate) fn stash_deferred_retired_rt(&mut self, retired: RtRetiredResources) {
        self.exec.deferred_retired.stash_retired(retired);
    }

    pub const fn is_fall_reflex_armed(&self) -> bool {
        match self.fall_reflex.as_ref() {
            Some(r) => r.is_armed(),
            None => false,
        }
    }

    pub(super) fn abort_fall_reflex_rt(&mut self) {
        if let Some(r) = self.fall_reflex.as_mut() {
            r.abort_rt();
        }
    }

    /// Single source of truth for selecting a `safety_reflex` policy's entry condition across
    /// both `GetPlatformInfo` metadata export and `StartPolicy` RT admission.
    pub(super) fn select_reflex_entry_condition<'a>(
        &'a self,
        stand_hold_targets_rad: [f32; MAX_BODY_JOINTS],
        entry_gate: Option<&'a CompiledEntryGate>,
    ) -> ReflexEntryCondition<'a> {
        if let Some(gate) = entry_gate {
            ReflexEntryCondition::ExplicitGate(gate)
        } else {
            ReflexEntryCondition::UprightFallback {
                stand_hold_targets_rad,
                arm_gravity_target: self.fall_reflex.as_ref().map(|r| r.arm_gravity_target()),
            }
        }
    }

    #[inline]
    pub(super) const fn safety_reflex_allowed_rt(&self) -> bool {
        self.exec.body.safety_reflex_allowed()
    }

    pub const fn ready_off(&self) -> bool {
        !self.is_fall_reflex_active()
            && is_ready_off(
                self.mode(),
                self.phase(),
                self.exec.gimbal_op.is_busy(),
                &self.exec.last_device,
            )
    }

    pub const fn rt_snapshot(&self) -> &RtConsistentSnapshot {
        &self.rt.snapshot
    }

    /// Builds immutable startup [`PlatformInfo`] strictly off the RT thread.
    pub fn build_platform_info(&self) -> PlatformInfo {
        let body_joints = self
            .config
            .joint_names
            .iter()
            .enumerate()
            .map(|(idx, name)| {
                let [lo, hi] = self.config.body_limits_rad[idx];
                PlatformJointInfo {
                    assembly_index: idx as u16,
                    name: name.clone(),
                    min_rad: Some(f64::from(lo)),
                    max_rad: Some(f64::from(hi)),
                }
            })
            .collect();
        PlatformInfo {
            boot_id: self.authority.boot_id(),
            hal_boot_id: self.config.hal_boot_id,
            hal_capabilities: self.config.hal_capabilities,
            active_release: self.config.active_release,
            topology_sha256: self.config.topology_sha256,
            calibration_sha256: self.config.calibration_sha256,
            resolved_limits_sha256: self.config.resolved_limits_sha256,
            control_period_ns: self.config.timing.period_ns,
            body_joints,
            policies: self.build_platform_policies(),
        }
    }

    /// Observes an intermediate queued HAL `DeviceState` strictly for safety transitions (epoch
    /// binding, E-Stop, inhibit/fault latches, gimbal stop confirmation, mask-shrink readback,
    /// body/IMU freshness, encoder validity/wrap, and settling continuity) while draining socket
    /// backlog without running policy inference or emitting actuation. Zero heap allocations.
    pub fn observe_safety_only_rt(&mut self, device: &DeviceState, now_ns: u64) {
        if !self.matches_hal_epoch(device) {
            self.revoke_all_on_fault_rt(TerminationReason::SafetyFault);
            return;
        }
        self.exec.last_device = *device;
        self.reconcile_gimbal_stop_confirm_rt(device);
        self.apply_safety_mirror_rt(device);
        self.check_mask_shrink_readback_rt(device);
        self.check_intermediate_feedback_validity_rt(device, now_ns);
        if self.phase() == MotionPhase::Stopping
            && self.rt.settling.observe_slot_discontinuity_rt(now_ns)
        {
            self.revoke_body_rt(TerminationReason::SafetyFault);
        }
    }

    /// Handles a duplicate or regressed HAL `DeviceState` slot without emitting a duplicate
    /// actuation frame: enforces full safety, freshness, encoder-wrap, and settling discontinuity
    /// checks and refreshes the RT snapshot. Zero heap allocations.
    pub fn observe_duplicate_or_regressed_slot_rt(&mut self, device: &DeviceState, now_ns: u64) {
        self.observe_safety_only_rt(device, now_ns);
        self.refresh_snapshot_rt();
    }

    /// Mirrors an incoming `DeviceState` into live safety/telemetry state without emitting a
    /// duplicate actuation frame for the same slot. Zero heap allocations.
    pub fn observe_device_state_rt(&mut self, device: &DeviceState) {
        let obs_now = if device.body.sample_ns != 0 {
            device.body.sample_ns
        } else {
            monotonic_ns()
        };
        self.observe_safety_only_rt(device, obs_now);
        self.refresh_snapshot_rt();
    }

    fn check_intermediate_feedback_validity_rt(&mut self, device: &DeviceState, now_ns: u64) {
        let active_mask = match &self.exec.body {
            BodyExecutor::Manual(m) => Some(m.target.joint_mask),
            BodyExecutor::Playback(pb) => Some(pb.trajectory.joint_mask),
            BodyExecutor::Policy(p) => Some(p.active_mask),
            BodyExecutor::Standby | BodyExecutor::Protecting(_) => None,
        };
        if let Some(mask) = active_mask {
            let body_invalid = (device.body.valid_mask & mask) != mask
                || (device.body.position_invalid_mask & mask) != 0
                || (0..MAX_BODY_JOINTS)
                    .any(|i| ((mask >> i) & 1) != 0 && !device.body.position_rad[i].is_finite());
            if body_invalid {
                self.revoke_body_rt(TerminationReason::SafetyFault);
                return;
            }
        }
        let feedback_stale =
            !timing::is_body_feedback_fresh(device, now_ns, self.config.timing.adopt_budget_ns);
        if feedback_stale {
            if matches!(
                self.exec.body,
                BodyExecutor::Policy(_) | BodyExecutor::Protecting(_) | BodyExecutor::Playback(_)
            ) || (self.phase() == MotionPhase::Stopping
                && self.rt.settling.on_stale_feedback_rt(now_ns))
            {
                self.revoke_body_rt(TerminationReason::SafetyFault);
            }
            return;
        }
        if let BodyExecutor::Policy(p) = &self.exec.body
            && let Some(reg) = self.policies.get(p.policy_idx)
        {
            let imu_ok = match reg.kind {
                RegisteredPolicyKind::SafetyReflex { .. } => {
                    !self.safety_reflex_allowed_rt()
                        || self
                            .fall_reflex
                            .as_ref()
                            .is_some_and(|r| r.has_usable_imu_rt(device, now_ns))
                }
                RegisteredPolicyKind::ChannelDriven { .. }
                | RegisteredPolicyKind::TimedProgram { .. } => {
                    timing::is_imu_fresh(device, now_ns, self.config.timing.adopt_budget_ns)
                }
            };
            if !imu_ok {
                self.revoke_body_rt(TerminationReason::SafetyFault);
            }
        }
    }

    /// Mirrors a low-rate HAL [`SlowSensors`] frame (pressure ADC + touch channels) into the RT
    /// snapshot without allocating.
    pub fn observe_slow_sensors_rt(&mut self, slow: &SlowSensors) {
        self.exec.last_slow = Some(*slow);
        self.refresh_snapshot_rt();
    }

    pub(super) fn record_expected_active_mask_rt(&mut self, new_mask: u32) {
        let prev = self.exec.expected_active_mask | self.exec.last_device.body.torque_on_mask;
        self.exec.expected_active_mask = new_mask;
        if (prev & !new_mask) != 0 {
            self.exec.mask_shrink = MaskShrinkWatch::PendingSend;
        } else if prev == 0 {
            self.exec.mask_shrink = MaskShrinkWatch::Idle;
        }
    }

    fn check_mask_shrink_readback_rt(&mut self, device: &DeviceState) {
        if !self.exec.body.is_standby()
            && let MaskShrinkWatch::AwaitingHalReadback { shrink_slot } = self.exec.mask_shrink
            && device.output.slot > shrink_slot
            && device.output.output_generation == self.exec.active_output_generation
            && (device.output.verified_mask & self.exec.expected_active_mask)
                == self.exec.expected_active_mask
            && (device.output.unknown_mask & self.exec.expected_active_mask) == 0
            && device.output.dispatched_at_ns > 0
            && (device.body.torque_on_mask & !self.exec.expected_active_mask) != 0
        {
            // Unified body revocation cleanly aborts Protecting as well.
            self.revoke_body_rt(TerminationReason::SafetyFault);
        }
    }

    fn apply_safety_mirror_rt(&mut self, device: &DeviceState) {
        if let Some(pending) = self.exec.pending_emergency_trip {
            let trip_id_matched = pending.trip.trip_id != 0
                && device.safety.last_estop_trip_id == pending.trip.trip_id;
            let latch_confirmed = device.safety.estop_latched
                && (trip_id_matched
                    || !pending.was_already_latched
                    || (pending.sent_to_hal
                        && (pending.trip.trip_id == 0
                            || device.safety.estop_epoch > pending.epoch_at_trip)));
            if latch_confirmed {
                self.exec.pending_emergency_trip = None;
            }
        }

        let gimbal_active = self.exec.gimbal_op.is_active();
        let estop_rising = (device.safety.estop_latched && !self.exec.last_estop_latched)
            || (device.safety.estop_epoch != 0
                && device.safety.estop_epoch != self.exec.last_estop_epoch);
        if estop_rising {
            self.exec.last_estop_epoch = device.safety.estop_epoch;
            self.exec.last_estop_latched = device.safety.estop_latched;
            if !self.exec.body.is_standby() || gimbal_active {
                self.revoke_all_on_fault_rt(TerminationReason::EStop);
            } else {
                self.abort_fall_reflex_rt();
                // Unconditionally bump motion & gimbal generation fences on idle E-Stop
                // so any in-flight StartIntent frozen before E-Stop is rejected fail-closed.
                self.authority.bump_generation_rt();
                self.authority.gimbal_mut().bump_generation_rt();
            }
        } else {
            if !device.safety.estop_latched {
                self.exec.last_estop_latched = false;
            }
            if device.safety.blocks_energization()
                && (!self.exec.body.is_standby() || gimbal_active)
            {
                self.revoke_all_on_fault_rt(TerminationReason::SafetyFault);
            }
        }
    }

    /// Executes one deterministic 50 Hz RT control tick (`S[n] -> A[n]`) with **`(0, 0, 0)`**
    /// heap allocations across active, switching, congestion, revocation, and fault paths.
    pub fn tick_rt<T: FramedTransport>(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        hal_tx: &mut HalRtChannel<T>,
    ) -> RtTickOutcome {
        let mut outcome = RtTickOutcome::default();
        if !self.matches_hal_epoch(device) {
            self.revoke_all_on_fault_rt(TerminationReason::SafetyFault);
            self.refresh_snapshot_rt();
            return outcome;
        }
        self.exec.last_device = *device;
        let conn_epoch = self.config.connection_epoch;
        let tick_wall_start_ns = monotonic_ns();
        self.rt
            .timing
            .on_tick_start(device, now_ns, self.config.timing.period_ns);

        // 1. Orthogonal HAL safety & E-Stop mirror check (highest priority; fences idle E-Stop).
        self.apply_safety_mirror_rt(device);

        // 1b. Retry any latched defense-in-depth EmergencyTrip that previously hit WouldBlock.
        if let Some(mut pending) = self.exec.pending_emergency_trip
            && !pending.sent_to_hal
        {
            match hal_tx.send_frame(&HalRtFrame::EmergencyTrip(pending.trip)) {
                Ok(_) => {
                    pending.sent_to_hal = true;
                    self.exec.pending_emergency_trip = Some(pending);
                }
                Err(_) => {
                    outcome.congestion_dropped = true;
                    self.rt.congestion_drops = self.rt.congestion_drops.saturating_add(1);
                }
            }
        }

        // 1c. Verify HAL physically de-torqued axes removed by a shrinking active mask.
        self.check_mask_shrink_readback_rt(device);

        // 2. Anchor inference and adoption deadlines strictly to `device.body.sample_ns`
        //    via the single SSOT freshness check shared with `validate_start_policy_rt`.
        let safety_adopt_by_ns = now_ns.saturating_add(self.config.timing.adopt_budget_ns);
        let feedback_stale =
            !is_body_feedback_fresh(device, now_ns, self.config.timing.adopt_budget_ns);
        let (adopt_by_ns, inference_deadline_ns) = if feedback_stale {
            (0, 0)
        } else {
            (
                device
                    .body
                    .sample_ns
                    .saturating_add(self.config.timing.adopt_budget_ns),
                device
                    .body
                    .sample_ns
                    .saturating_add(self.config.timing.inference_budget_ns),
            )
        };

        if feedback_stale
            && (matches!(
                self.exec.body,
                BodyExecutor::Policy(_) | BodyExecutor::Protecting(_) | BodyExecutor::Playback(_)
            ) || (self.phase() == MotionPhase::Stopping
                && self.rt.settling.on_stale_feedback_rt(now_ns)))
        {
            self.revoke_body_rt(TerminationReason::SafetyFault);
        }

        // 2b. Opt-in safety reflex observation, upright arming, and takeover (strictly non-resident).
        if !feedback_stale {
            self.evaluate_fall_reflex_rt(device, now_ns);
        }

        // 2c. Controller-loss / velocity-TTL deadman safe convergence (never interrupts Protecting;
        //     continuous policies transition via unified controlled stop -> HoldSettled).
        if !feedback_stale && !self.is_fall_reflex_active() {
            self.enforce_controller_deadman_rt(device, now_ns);
        }

        // 3. Compute and transmit body ActuationFrame (never emit energized actuation on stale feedback).
        let reflex_gimbal_override = self.tick_body_actuation_rt(
            device,
            BodyTickTiming {
                now_ns,
                adopt_by_ns,
                safety_adopt_by_ns,
                inference_deadline_ns,
                feedback_stale,
                conn_epoch,
            },
            hal_tx,
            &mut outcome,
        );

        // 4. Unified gimbal arbiter: StopPendingSend & StopAwaitingHalConfirm always preempt
        //    reflex Move and ordinary commands, and reflex overrides are dropped on body send failure.
        self.tick_gimbal_rt(
            device,
            now_ns,
            adopt_by_ns,
            feedback_stale,
            conn_epoch,
            reflex_gimbal_override,
            hal_tx,
            &mut outcome,
        );

        // 5. Finalize RT compute latency and refresh fixed-slot snapshot (zero heap allocations).
        let compute_ns = monotonic_ns().saturating_sub(tick_wall_start_ns);
        self.rt
            .timing
            .on_tick_finish(compute_ns, outcome.inference_missed);
        self.refresh_snapshot_rt();
        outcome
    }
}
