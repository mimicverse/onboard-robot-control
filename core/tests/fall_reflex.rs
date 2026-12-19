// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Targeted verification for opt-in, non-resident safety reflex (`FallReflexRuntime`):
//! - Strictly dormant in Standby, Manual, Playback, and ordinary skills (`arm_safety_reflex: false`)
//! - Dynamic name binding & gimbal role permutation (`head_yaw=0, head_pitch=1, head_roll=2`)
//! - Strict platform limit intersection
//! - Real-robot `TargetDomain::Board` fail-closed gate (`board_motion_allowed = false`)
//! - Explicit `fall_protection` + opt-in `arm_safety_reflex: true` fall takeover, operator fencing,
//!   E-Stop preemption, no getup chaining
//! - Strict `(0, 0, 0)` RT heap allocations across arming, triggering, stepping, and completion.

use onboard_hardware_sdk::{
    hal_rt::{
        ActuationMode, DeviceEpoch, DeviceGuardSnapshot, DeviceState, FramedTransport,
        GimbalCmdKind, GimbalFeedback, GimbalRunState, HAL_CAP_BODY_JOINTS, HAL_CAP_GIMBAL,
        HAL_CAP_IMU, HalRtChannel, HalRtFrame, MAX_BODY_JOINTS, MAX_GIMBAL_AXES,
        VALID_GIMBAL_AXIS_MASK,
    },
    release::ActiveRelease,
};
use onboard_robot_control_core::{
    CONTROL_PERIOD_NS, KernelIdentity, KernelPolicyCatalog, KernelTimingConfig, PolicyPrepEntry,
    PolicyPrepTable, PolicySlotId, PreloadedSafetyReflex, RegisteredPolicy, RegisteredPolicyKind,
    RobotKernel, StopPlan, pack_body_limits_f32, topology_body_mask,
};
use onboard_robot_control_policy::{
    BoundReflexAxes, BoundReflexAxis, CompiledEntryGate, EntryGate, EntryPoseSpec,
    EvaluationFailureKind, PreloadedPolicySlot, ReflexArmingSpec, ReflexAxisTarget,
    ReflexFrameLayout, ReflexLayout, ReflexSettleSpec, ReflexSpec, ReflexTimingSpec,
    ReflexTriggerSpec,
};
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, ControlErrorCode, ControlRequest, ControlResponse, GimbalCommandKind,
    GimbalControlSpec, ManualTarget, MotionMode, MotionPhase, MotionStage, PolicyLaunchSpec,
    PolicyObservation, PolicyState, PolicyStepError, ResourceMask, StartIntent, TerminationReason,
    ValidatedSkillChannels, monotonic_ns,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::BTreeMap,
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

struct CountingAlloc;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
}
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` while counting armed thread-local allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.try_with(Cell::get).unwrap_or(false) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded unchanged to `System`.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ARMED.try_with(Cell::get).unwrap_or(false) {
            DEALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded unchanged to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ARMED.try_with(Cell::get).unwrap_or(false) {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded unchanged to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOCS.store(0, Ordering::SeqCst);
    DEALLOCS.store(0, Ordering::SeqCst);
    REALLOCS.store(0, Ordering::SeqCst);
    ARMED.with(|c| c.set(true));
    let out = f();
    ARMED.with(|c| c.set(false));
    (
        out,
        (
            ALLOCS.load(Ordering::SeqCst),
            DEALLOCS.load(Ordering::SeqCst),
            REALLOCS.load(Ordering::SeqCst),
        ),
    )
}

#[derive(Default)]
struct CaptureTransport {
    sent: Vec<HalRtFrame>,
    fail_next_send_wouldblock: bool,
}

impl FramedTransport for CaptureTransport {
    fn send_packet(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.fail_next_send_wouldblock {
            self.fail_next_send_wouldblock = false;
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        self.sent.push(HalRtFrame::decode_from(bytes)?);
        Ok(())
    }
    fn recv_packet(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::from(io::ErrorKind::WouldBlock))
    }
}

struct SyntheticReflexSlot {
    history_len: usize,
    frame_dim: usize,
    axis_count: usize,
    target_val: f64,
    last_snapshot: Option<Arc<Mutex<Vec<f64>>>>,
}

impl PreloadedPolicySlot for SyntheticReflexSlot {
    fn snapshot_words(&self) -> usize {
        self.history_len * self.frame_dim
    }
    fn action_words(&self) -> usize {
        self.axis_count
    }
    fn evaluate_slot(
        &self,
        snapshot: &[f64],
        _cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        if snapshot.len() != self.snapshot_words() || out_positions.len() != self.axis_count {
            return Err(EvaluationFailureKind::InvalidObservationDim);
        }
        if let Some(cap) = self.last_snapshot.as_ref()
            && let Ok(mut guard) = cap.lock()
        {
            guard.clear();
            guard.extend_from_slice(snapshot);
        }
        out_positions.fill(self.target_val);
        out_raw_action.fill(self.target_val);
        Ok(())
    }
}

struct DummyState;

impl PolicyState for DummyState {
    fn advance(
        &mut self,
        _obs: PolicyObservation<'_>,
        out_snapshot: &mut [f64],
    ) -> Result<MotionStage, PolicyStepError> {
        out_snapshot.fill(0.0);
        Ok(MotionStage::Actor)
    }
}

struct SyntheticWalkSlot {
    snapshot_words: usize,
    action_words: usize,
}

impl PreloadedPolicySlot for SyntheticWalkSlot {
    fn snapshot_words(&self) -> usize {
        self.snapshot_words
    }
    fn action_words(&self) -> usize {
        self.action_words
    }
    fn evaluate_slot(
        &self,
        _snapshot: &[f64],
        _cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        out_positions.fill(0.05);
        out_raw_action.fill(0.05);
        Ok(())
    }
}

fn synthetic_spec(max_slots: u32) -> ReflexSpec {
    let mut stand_ref = BTreeMap::new();
    for i in 0..4 {
        stand_ref.insert(format!("b{i}"), 0.0);
    }
    ReflexSpec {
        protocol: "synthetic.reflex.v1".to_owned(),
        release_id: "test".to_owned(),
        timing: ReflexTimingSpec {
            sample_valid_ns: 40_000_000,
            max_slots,
            unmeasured_velocity_joints: vec!["g_pitch".to_owned()],
        },
        arming: ReflexArmingSpec {
            gravity_target: [0.0, 0.0, -1.0],
            max_tilt_rad: 0.26,
            max_gyro_rad_s: 1.5,
            stable_ticks: 3,
        },
        trigger: ReflexTriggerSpec {
            hard_tilt_rad: 0.42,
            min_tilt_rad: 0.12,
            lead_s: 0.12,
            pred_tilt_rad: 0.40,
            confirm_ticks: 1,
        },
        settle: ReflexSettleSpec {
            window_start_slot: 2,
            window_end_slot: 3,
            consecutive_ticks: 2,
            max_tilt_rad: 0.35,
            max_gyro_rad_s: 0.4,
            max_joint_err_rad: 0.35,
            stand_reference_rad: stand_ref,
        },
    }
}

fn build_synthetic_kernel(max_slots: u32) -> (RobotKernel, PolicyPrepTable) {
    build_synthetic_kernel_with(
        synthetic_spec(max_slots),
        topology_body_mask(4),
        4.0 / 48.0,
        0.0,
        None,
        None,
    )
}

fn build_synthetic_kernel_with(
    spec: ReflexSpec,
    active_mask: u32,
    kp_scale: f32,
    kd_scale: f32,
    reflex_entry_gate: Option<CompiledEntryGate>,
    snapshot_capture: Option<Arc<Mutex<Vec<f64>>>>,
) -> (RobotKernel, PolicyPrepTable) {
    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
    let axis_count = 6; // 4 body + 2 gimbal (permuted: g_pitch -> Gimbal(1), g_yaw -> Gimbal(0))
    let history_len = 4;
    let frame_layout = ReflexFrameLayout::new(axis_count, true).unwrap();
    let frame_dim = frame_layout.frame_dim;
    let mut axes = Vec::with_capacity(axis_count);
    for i in 0..4 {
        axes.push(BoundReflexAxis {
            target: ReflexAxisTarget::Body(i),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.9,
            target_hi: 0.9,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        });
    }
    axes.push(BoundReflexAxis {
        target: ReflexAxisTarget::Gimbal(1),
        sensor_center: 0.0,
        sensor_inv_scale: 1.0,
        target_lo: -0.25,
        target_hi: 0.25,
        vel_unmeasured: true,
        stand_ref_rad: None,
    });
    axes.push(BoundReflexAxis {
        target: ReflexAxisTarget::Gimbal(0),
        sensor_center: 0.0,
        sensor_inv_scale: 1.0,
        target_lo: -0.5,
        target_hi: 0.5,
        vel_unmeasured: false,
        stand_ref_rad: None,
    });
    let preloaded = PreloadedSafetyReflex {
        spec,
        layout: ReflexLayout {
            history_len,
            frame_dim,
            axis_count,
            frame_layout,
            period_ns: CONTROL_PERIOD_NS,
            gyro_scale_rad_s: 2.0,
            velocity_scale_rad_s: 4.0,
            has_remaining_slot: true,
        },
        bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
        active_mask,
        present_gimbal_mask: VALID_GIMBAL_AXIS_MASK,
        kp_scale,
        kd_scale,
        slot_id: PolicySlotId(0),
    };
    let slot = Arc::new(SyntheticReflexSlot {
        history_len,
        frame_dim,
        axis_count,
        target_val: 0.35,
        last_snapshot: snapshot_capture,
    }) as Arc<dyn PreloadedPolicySlot>;
    let release = ActiveRelease {
        revision: 1,
        platform_digest: [0x11; 32],
        approval_digest: [0x22; 32],
        catalog_digest: [0x66; 32],
        catalog_generation: 1,
    };
    let identity = KernelIdentity {
        boot_id: 0xAA,
        hal_boot_id: 0xBB,
        active_release: release,
        connection_epoch: 1,
        hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_GIMBAL | HAL_CAP_IMU,
        joint_names: joints,
        topology_sha256: [0x33; 32],
        calibration_sha256: [0x44; 32],
        resolved_limits_sha256: [0x55; 32],
        body_limits_rad: limits.clone(),
    };
    let packed = pack_body_limits_f32(&limits, 4).unwrap();
    let table = PolicyPrepTable::new(
        vec![
            PolicyPrepEntry {
                policy_id: "fall_protection".to_owned(),
                policy_idx: 0,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: None,
            },
            PolicyPrepEntry {
                policy_id: "walk".to_owned(),
                policy_idx: 1,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(|| Box::new(DummyState))),
            },
        ],
        CONTROL_PERIOD_NS,
        topology_body_mask(4),
        packed,
    );
    let walk_slot = Arc::new(SyntheticWalkSlot {
        snapshot_words: 8,
        action_words: 4,
    }) as Arc<dyn PreloadedPolicySlot>;
    let reg = RegisteredPolicy {
        policy_id: "fall_protection".to_owned(),
        slot_id: PolicySlotId(0),
        snapshot_words: history_len * frame_dim,
        action_words: axis_count,
        active_mask,
        default_kp_scale: kp_scale,
        default_kd_scale: kd_scale,
        kind: RegisteredPolicyKind::SafetyReflex {
            stop_plan: StopPlan::CancelOnly,
            stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
            entry_gate: reflex_entry_gate,
        },
        approved_approval_digest: release.approval_digest,
        approved_catalog_generation: release.catalog_generation,
        approved_entry_digest: [0x77; 32],
    };
    let walk_reg = RegisteredPolicy {
        policy_id: "walk".to_owned(),
        slot_id: PolicySlotId(1),
        snapshot_words: 8,
        action_words: 4,
        active_mask: topology_body_mask(4),
        default_kp_scale: 1.0,
        default_kd_scale: 1.0,
        kind: RegisteredPolicyKind::ChannelDriven {
            stop_plan: StopPlan::CancelOnly,
            entry_policy: None,
        },
        approved_approval_digest: release.approval_digest,
        approved_catalog_generation: release.catalog_generation,
        approved_entry_digest: [0x88; 32],
    };
    let kernel = RobotKernel::new(
        identity,
        KernelPolicyCatalog {
            registered: vec![reg, walk_reg],
            worker_slots: vec![slot, walk_slot],
            safety_reflex: Some(preloaded),
        },
        KernelTimingConfig::default(),
    )
    .unwrap();
    (kernel, table)
}

fn make_body_intent(kernel: &RobotKernel) -> StartIntent {
    StartIntent {
        expected_boot_id: kernel.boot_id(),
        expected_generation: kernel.generation(),
        scope: ResourceMask::BODY,
        platform_digest: [0x11; 32],
        approval_digest: [0x22; 32],
        catalog_generation: 1,
    }
}

fn fence_if_needed(kernel: &RobotKernel, req: ControlRequest) -> ControlRequest {
    req.fenced(kernel.authority_epoch())
}

fn start_manual(
    kernel: &mut RobotKernel,
    table: &PolicyPrepTable,
    hal: &mut HalRtChannel<CaptureTransport>,
    now_ns: u64,
) -> ControlResponse {
    let intent = make_body_intent(kernel);
    let target = ManualTarget {
        joint_mask: 0x0F,
        target_rad: [0.0; MAX_BODY_JOINTS],
        kp_scale: [1.0; MAX_BODY_JOINTS],
        kd_scale: [1.0; MAX_BODY_JOINTS],
    };
    let req = fence_if_needed(kernel, ControlRequest::StartManual { intent, target });
    kernel.handle_control_request(req, table, now_ns, hal)
}

fn start_policy(
    kernel: &mut RobotKernel,
    table: &PolicyPrepTable,
    hal: &mut HalRtChannel<CaptureTransport>,
    now_ns: u64,
    policy_id: &str,
    entry_digest: [u8; 32],
    arm_safety_reflex: bool,
) -> ControlResponse {
    let intent = make_body_intent(kernel);
    let req = fence_if_needed(
        kernel,
        ControlRequest::StartPolicy {
            intent,
            spec: PolicyLaunchSpec {
                policy_id: policy_id.to_owned(),
                entry_digest,
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex,
            },
        },
    );
    kernel.handle_control_request(req, table, now_ns, hal)
}

fn make_device(
    slot: u64,
    now_ns: u64,
    tilt_rad: f32,
    torque_mask: u32,
    estop: bool,
) -> DeviceState {
    let mut dev = DeviceState::fail_closed();
    dev.epoch = DeviceEpoch {
        hal_boot_id: 0xBB,
        connection_epoch: 1,
    };
    dev.slot = slot;
    dev.safety = DeviceGuardSnapshot {
        valid_until_ns: now_ns + 100_000_000,
        estop_epoch: u64::from(estop),
        last_estop_trip_id: 0,
        clear_ack_seq: 0,
        clear_reject_code: 0,
        estop_latched: estop,
        output_inhibited: estop,
        boot_inhibited: false,
        fault_mask: 0,
        unconfirmed_mask: 0,
    };
    dev.body.sample_ns = now_ns.saturating_sub(1_000_000);
    dev.body.valid_mask = 0x0F;
    dev.body.torque_on_mask = torque_mask;
    dev.body.position_rad = [0.0; MAX_BODY_JOINTS];
    dev.body.velocity_rad_per_s = [0.0; MAX_BODY_JOINTS];
    dev.imu.valid = true;
    dev.imu.sample_start_ns = now_ns.saturating_sub(2_000_000);
    dev.imu.sample_end_ns = now_ns.saturating_sub(1_000_000);
    dev.imu.projected_gravity = [tilt_rad.sin(), 0.0, -tilt_rad.cos()];
    dev.imu.angular_velocity_rad_per_s = [0.0, 0.0, 0.0];
    dev.imu.orientation_xyzw = [0.0, 0.0, 0.0, 1.0];
    dev.gimbal = GimbalFeedback {
        sample_ns: now_ns.saturating_sub(1_000_000),
        valid_mask: VALID_GIMBAL_AXIS_MASK,
        run_state: GimbalRunState::Running,
        stop_confirmed: false,
        calibrated_mask: VALID_GIMBAL_AXIS_MASK,
        fault_code: 0,
        cmd_slot: 0,
        cmd_outcome: onboard_hardware_sdk::hal_rt::GimbalCmdOutcome::None,
        position_rad: [0.0; MAX_GIMBAL_AXES],
        commanded_rad: [0.0; MAX_GIMBAL_AXES],
        uncertainty_rad: [0.0; MAX_GIMBAL_AXES],
    };
    dev
}

#[test]
fn fall_reflex_is_non_resident_and_never_affects_other_skills_or_manual() {
    let (mut kernel, table) = build_synthetic_kernel(5);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut slot = 1u64;

    // 1. Standby (even with torque_on_mask != 0) MUST never arm or trigger fall reflex.
    for tilt in [0.02, 0.02, 0.02, 0.02, 0.55, 0.55] {
        let now = monotonic_ns();
        let dev = make_device(slot, now, tilt, 0x0F, false);
        kernel.tick_rt(&dev, now, &mut hal);
        assert!(!kernel.is_fall_reflex_armed());
        assert!(!kernel.is_fall_reflex_active());
        slot += 1;
    }

    // 2. Manual mode MUST never arm or trigger fall reflex.
    let now0 = monotonic_ns();
    kernel.observe_device_state_rt(&make_device(slot, now0, 0.02, 0x0F, false));
    slot += 1;
    assert!(matches!(
        start_manual(&mut kernel, &table, &mut hal, now0),
        ControlResponse::Accepted { .. }
    ));
    for tilt in [0.02, 0.02, 0.02, 0.02, 0.55, 0.55] {
        let now = monotonic_ns();
        kernel.tick_rt(&make_device(slot, now, tilt, 0x0F, false), now, &mut hal);
        assert!(!kernel.is_fall_reflex_armed() && !kernel.is_fall_reflex_active());
        assert_eq!(kernel.mode(), MotionMode::Manual);
        slot += 1;
    }

    // 3. Ordinary Policy (`walk` with `arm_safety_reflex: false`) MUST never arm or trigger.
    let w_resp = start_policy(
        &mut kernel,
        &table,
        &mut hal,
        monotonic_ns(),
        "walk",
        [0x88; 32],
        false,
    );
    assert!(matches!(w_resp, ControlResponse::Accepted { .. }));
    for tilt in [0.02, 0.02, 0.02, 0.02, 0.55, 0.55] {
        let now = monotonic_ns();
        kernel.tick_rt(&make_device(slot, now, tilt, 0x0F, false), now, &mut hal);
        assert!(!kernel.is_fall_reflex_armed() && !kernel.is_fall_reflex_active());
        assert_eq!(kernel.mode(), MotionMode::Policy);
        assert_ne!(
            kernel.termination_reason(),
            TerminationReason::FallProtected
        );
        slot += 1;
    }

    // 4. Opt-in `walk` (`arm_safety_reflex: true`) DOES arm & take over cleanly on fall,
    //    and subsequent normal `walk` is dormant again.
    let w_opt = start_policy(
        &mut kernel,
        &table,
        &mut hal,
        monotonic_ns(),
        "walk",
        [0x88; 32],
        true,
    );
    assert!(matches!(w_opt, ControlResponse::Accepted { .. }));
    for _ in 0..3 {
        let now = monotonic_ns();
        kernel.tick_rt(&make_device(slot, now, 0.02, 0x0F, false), now, &mut hal);
        slot += 1;
    }
    assert!(kernel.is_fall_reflex_armed());
    for _ in 0..5 {
        let now = monotonic_ns();
        kernel.tick_rt(&make_device(slot, now, 0.55, 0x0F, false), now, &mut hal);
        slot += 1;
    }
    assert!(!kernel.is_fall_reflex_active());
    assert_eq!(
        kernel.termination_reason(),
        TerminationReason::FallProtected
    );

    let w_again = start_policy(
        &mut kernel,
        &table,
        &mut hal,
        monotonic_ns(),
        "walk",
        [0x88; 32],
        false,
    );
    assert!(matches!(w_again, ControlResponse::Accepted { .. }));
    for tilt in [0.02, 0.02, 0.02, 0.55] {
        let now = monotonic_ns();
        kernel.tick_rt(&make_device(slot, now, tilt, 0x0F, false), now, &mut hal);
        assert!(!kernel.is_fall_reflex_armed() && !kernel.is_fall_reflex_active());
        slot += 1;
    }
}

#[test]
fn universal_fall_reflex_arms_triggers_takes_over_zero_alloc_and_completes_without_getup() {
    let (mut kernel, table) = build_synthetic_kernel(5);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let base_ns = monotonic_ns();

    // Explicitly start `fall_protection` (`is_safety_reflex == true`) while upright.
    let dev0 = make_device(1, base_ns, 0.02, 0x0F, false);
    kernel.observe_device_state_rt(&dev0);
    let start_resp = start_policy(
        &mut kernel,
        &table,
        &mut hal,
        base_ns,
        "fall_protection",
        [0x77; 32],
        false,
    );
    assert!(matches!(start_resp, ControlResponse::Accepted { .. }));

    // Warm up 1 tick, then prove (0, 0, 0) allocs across arming -> fall takeover -> active steps -> release!
    hal.transport_mut().sent.reserve(64);
    let ((), counts) = count_allocs(|| {
        // 3 upright ticks -> armed
        for i in 0..3u64 {
            let now = monotonic_ns();
            let dev = make_device(2 + i, now, 0.03, 0x0F, false);
            let out = kernel.tick_rt(&dev, now, &mut hal);
            assert!(out.body_frame_sent && !out.inference_missed);
        }
        assert!(kernel.is_fall_reflex_armed());
        assert!(!kernel.is_fall_reflex_active());

        // Sudden 0.50 rad fall -> immediate atomic takeover + 5 reflex slots
        for step in 0..5u64 {
            let now = monotonic_ns();
            let dev = make_device(10 + step, now, 0.55, 0x0F, false);
            let out = kernel.tick_rt(&dev, now, &mut hal);
            assert!(out.body_frame_sent && out.gimbal_frame_sent && !out.inference_missed);
            if step < 4 {
                assert!(kernel.is_fall_reflex_active());
            }
        }
        // After 5th slot completes while fallen, reflex finishes and releases torque (NO getup chaining).
        assert!(!kernel.is_fall_reflex_active());
        assert_eq!(kernel.mode(), MotionMode::Standby);
        assert_eq!(kernel.phase(), MotionPhase::Idle);
        assert_eq!(
            kernel.termination_reason(),
            TerminationReason::FallProtected
        );
    });
    assert_eq!(
        counts,
        (0, 0, 0),
        "FallReflex RT path must be (0, 0, 0) allocs"
    );

    // Verify gimbal axis clamping + permutation (slot 1 clamped to 0.25, slot 0 = 0.35)
    let reflex_gimbal = hal
        .transport_mut()
        .sent
        .iter()
        .find_map(|f| match f {
            HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move => Some(gf.target_rad),
            _ => None,
        })
        .expect("reflex must drive gimbal Move while running");
    assert!((reflex_gimbal[0] - 0.35).abs() < 1e-6);
    assert!((reflex_gimbal[1] - 0.25).abs() < 1e-6);
}

#[test]
fn estop_preempts_active_fall_reflex_and_operator_commands_are_fenced() {
    let (mut kernel, table) = build_synthetic_kernel(10);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let now0 = monotonic_ns();
    kernel.observe_device_state_rt(&make_device(1, now0, 0.02, 0x0F, false));
    let start_resp = start_policy(
        &mut kernel,
        &table,
        &mut hal,
        now0,
        "fall_protection",
        [0x77; 32],
        false,
    );
    assert!(matches!(start_resp, ControlResponse::Accepted { .. }));
    // Arm with energized upright feedback while fall_protection is active.
    for i in 0..3u64 {
        let now = monotonic_ns();
        let dev = make_device(2 + i, now, 0.02, 0x0F, false);
        kernel.tick_rt(&dev, now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());
    let snap_before = kernel.build_motion_snapshot();
    assert!(snap_before.reflex_armed);
    assert!(!snap_before.reflex_active);
    assert_eq!(snap_before.reflex_trigger_seq, 0);
    let ep_before = snap_before.authority_epoch;

    // Trigger fall protection
    let now = monotonic_ns();
    let dev_fall = make_device(5, now, 0.50, 0x0F, false);
    kernel.tick_rt(&dev_fall, now, &mut hal);
    assert!(kernel.is_fall_reflex_active());

    let snap_active = kernel.build_motion_snapshot();
    assert!(snap_active.reflex_active);
    assert_eq!(snap_active.reflex_trigger_seq, 1);
    assert!(snap_active.authority_epoch > ep_before);

    // Unwrapped Stop/Release MUST fail with AuthorityEpochMismatch once reflex bumped authority_epoch.
    for req in [
        ControlRequest::Stop {
            expected_generation: None,
        },
        ControlRequest::Release {
            expected_generation: None,
        },
    ] {
        let rej_unwrapped = kernel.handle_control_request(req.clone(), &table, now0, &mut hal);
        assert!(matches!(
            rej_unwrapped,
            ControlResponse::Rejected {
                code: ControlErrorCode::AuthorityEpochMismatch,
                ..
            }
        ));
        // Even Fenced with live authority_epoch, Stop/Release MUST be rejected with SafetyInhibited!
        let rej_fenced = kernel.handle_control_request(
            ControlRequest::Fenced {
                expected_authority_epoch: snap_active.authority_epoch,
                request: Box::new(req),
            },
            &table,
            now0,
            &mut hal,
        );
        assert!(matches!(
            rej_fenced,
            ControlResponse::Rejected {
                code: ControlErrorCode::SafetyInhibited,
                ..
            }
        ));
    }

    // Ordinary StartManual must be rejected while reflex is active
    let rej = start_manual(&mut kernel, &table, &mut hal, now0);
    assert!(matches!(
        rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // Hardware E-Stop unconditionally preempts active fall reflex
    let now2 = monotonic_ns();
    let dev_estop = make_device(6, now2, 0.50, 0x0F, true);
    kernel.tick_rt(&dev_estop, now2, &mut hal);
    assert!(!kernel.is_fall_reflex_active());
    assert_eq!(kernel.termination_reason(), TerminationReason::EStop);
    let last_body = hal
        .transport_mut()
        .sent
        .iter()
        .rev()
        .find_map(|f| match f {
            HalRtFrame::ActuationFrame(af) => Some(af.mode),
            _ => None,
        })
        .unwrap();
    assert_eq!(last_body, ActuationMode::TorqueOff);
}

#[test]
fn p1_03_reflex_preserves_gimbal_stop_latched_enforces_freshness_and_drops_override_on_body_fail() {
    let (mut kernel, table) = build_synthetic_kernel(6);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();
    kernel.observe_device_state_rt(&make_device(1, now, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(2 + i, now, 0.02, 0x0F, false), now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());

    // 1. Accept Gimbal Stop -> sets StopLatched BEFORE fall reflex triggers!
    let g_gen = kernel.gimbal_generation();
    let stop_resp = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: 0,
            expected_gimbal_generation: g_gen,
            sequence: 1,
            cmd: GimbalCommandKind::Stop,
            target_rad: [0.0; 3],
        }),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(stop_resp, ControlResponse::GimbalAccepted { .. }));

    // Trigger fall reflex -> MUST NOT clear StopLatched; MUST emit GimbalCmdKind::Stop (not Move)!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    kernel.tick_rt(&make_device(5, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(kernel.is_fall_reflex_active());
    let first_gimbal = hal.transport_mut().sent.iter().find_map(|f| match f {
        HalRtFrame::GimbalFrame(gf) => Some(gf.cmd),
        _ => None,
    });
    assert_eq!(first_gimbal, Some(GimbalCmdKind::Stop));

    // Next tick while HAL still reports Running: reflex MUST keep suppressing gimbal Move!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    kernel.tick_rt(&make_device(6, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(
        !hal.transport_mut()
            .sent
            .iter()
            .any(|f| matches!(f, HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move)),
        "reflex must never emit Move after explicit Gimbal Stop"
    );

    // 2. Fresh kernel: body ActuationFrame WouldBlock failure MUST discard reflex gimbal override,
    //    and stale gimbal feedback MUST suppress reflex gimbal Move.
    let (mut k2, t2) = build_synthetic_kernel(6);
    let mut h2 = HalRtChannel::new(CaptureTransport::default());
    let mut now2 = monotonic_ns();
    k2.observe_device_state_rt(&make_device(1, now2, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(
            &mut k2,
            &t2,
            &mut h2,
            now2,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now2 += CONTROL_PERIOD_NS;
        k2.tick_rt(&make_device(2 + i, now2, 0.02, 0x0F, false), now2, &mut h2);
    }
    // Fail body send with WouldBlock on trigger tick -> NO gimbal Move may be sent!
    h2.transport_mut().sent.clear();
    h2.transport_mut().fail_next_send_wouldblock = true;
    now2 += CONTROL_PERIOD_NS;
    let out_fail = k2.tick_rt(&make_device(5, now2, 0.55, 0x0F, false), now2, &mut h2);
    assert!(!out_fail.body_frame_sent && !out_fail.gimbal_frame_sent);
    assert!(h2.transport_mut().sent.is_empty());

    // Stale gimbal feedback (age >= 60ms) -> body frame sends, reflex gimbal Move suppressed!
    h2.transport_mut().sent.clear();
    now2 += CONTROL_PERIOD_NS;
    let mut dev_stale_g = make_device(6, now2, 0.55, 0x0F, false);
    dev_stale_g.gimbal.sample_ns = now2.saturating_sub(100_000_000);
    let out_stale_g = k2.tick_rt(&dev_stale_g, now2, &mut h2);
    assert!(out_stale_g.body_frame_sent);
    assert!(!out_stale_g.gimbal_frame_sent);
}

#[test]
fn p1_04_safety_reflex_enforces_standard_entry_gate_separately_from_arming_limits() {
    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits = vec![[-1.0, 1.0]; 4];
    let mut stand_pose = BTreeMap::new();
    for j in &joints {
        stand_pose.insert(j.clone(), 0.0);
    }
    let gate_spec = EntryGate {
        poses: vec![EntryPoseSpec {
            seed: None,
            projected_gravity: [0.0, 0.0, -1.0],
            joint_positions_rad: Some(stand_pose),
            reset_joint_targets_rad: None,
        }],
        handoff_poses: Vec::new(),
        first_pose_only: true,
        max_joint_error_rad: 0.25,
        joint_rmse_rad: None,
        gravity_error_rad: 0.20,
        angular_speed_rad_per_s: Some(0.50),
    };
    let compiled_gate =
        CompiledEntryGate::from_body_topology(&gate_spec, &joints, Some(&limits), None).unwrap();
    let (mut kernel, table) = build_synthetic_kernel_with(
        synthetic_spec(6),
        topology_body_mask(4),
        4.0 / 48.0,
        0.0,
        Some(compiled_gate),
        None,
    );
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let now = monotonic_ns();

    // Upright gravity, but b0 deviated by 0.8 rad (> 0.25 rad EntryGate) -> MUST be rejected!
    let mut bad_joint = make_device(1, now, 0.02, 0x0F, false);
    bad_joint.body.position_rad[0] = 0.8;
    kernel.observe_device_state_rt(&bad_joint);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // Tilt 0.23 rad (within arming 0.26, violates EntryGate 0.20) -> MUST be rejected!
    let bad_tilt = make_device(2, now, 0.23, 0x0F, false);
    kernel.observe_device_state_rt(&bad_tilt);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // Within EntryGate -> accepted; runtime arming still admits 0.24 rad tilt & 1.0 rad/s gyro.
    let good_entry = make_device(3, now, 0.05, 0x0F, false);
    kernel.observe_device_state_rt(&good_entry);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    let mut t = now;
    for s in 4..=6u64 {
        t += CONTROL_PERIOD_NS;
        let mut dev = make_device(s, t, 0.24, 0x0F, false);
        dev.imu.angular_velocity_rad_per_s = [1.0, 0.0, 0.0];
        kernel.tick_rt(&dev, t, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());
}

#[test]
fn p1_05_p1_08_final_slot_single_frame_cannot_bypass_consecutive_settle_and_gains_mask_preserved() {
    let mut spec = synthetic_spec(6);
    spec.arming.gravity_target = [0.0, -0.1, -0.994_987_437_106_62];
    spec.settle.window_start_slot = 2;
    spec.settle.window_end_slot = 4;
    spec.settle.consecutive_ticks = 3;
    let subset_mask = 0b0101u32;
    let kp = 0.25f32;
    let kd = 0.40f32;

    // 1. P2 PlatformInfo uses validated arming.gravity_target (not hardcoded [0, 0, -1]).
    let (mut kernel, table) =
        build_synthetic_kernel_with(spec.clone(), subset_mask, kp, kd, None, None);
    let info = kernel.build_platform_info();
    assert_eq!(
        info.policies[0].entry_projected_gravity,
        Some(spec.arming.gravity_target)
    );
    assert_eq!(info.policies[0].active_mask, subset_mask);
    assert_eq!(info.policies[0].default_kp_scale, kp);
    assert_eq!(info.policies[0].default_kd_scale, kd);

    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();
    let mut upright = make_device(1, now, 0.0, 0x0F, false);
    upright.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
    kernel.observe_device_state_rt(&upright);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));

    // Stand hold before trigger MUST use configured subset_mask & kp/kd (NOT 0x0F / 1.0).
    for s in 2..=4u64 {
        now += CONTROL_PERIOD_NS;
        let mut d = make_device(s, now, 0.0, subset_mask, false);
        d.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
        kernel.tick_rt(&d, now, &mut hal);
    }
    let hold_frame = hal
        .transport_mut()
        .sent
        .iter()
        .rev()
        .find_map(|f| match f {
            HalRtFrame::ActuationFrame(af) => Some(*af),
            _ => None,
        })
        .unwrap();
    assert_eq!(hold_frame.active_mask, subset_mask);
    assert_eq!(hold_frame.kp_scale[0], kp);
    assert_eq!(hold_frame.kd_scale[0], kd);
    assert!(kernel.is_fall_reflex_armed());

    // P1-05 Counterexample: Stay fallen through slots 0..4, become upright ONLY on final slot 5!
    // MUST emit CompletedRelease (Standby/Idle), NEVER UprightRecovered (Manual/HoldSettled)!
    for step in 0..6u64 {
        now += CONTROL_PERIOD_NS;
        let mut d = make_device(
            10 + step,
            now,
            if step < 5 { 0.55 } else { 0.0 },
            subset_mask,
            false,
        );
        if step == 5 {
            d.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
        }
        kernel.tick_rt(&d, now, &mut hal);
    }
    assert!(!kernel.is_fall_reflex_active());
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.phase(), MotionPhase::Idle);
    assert_eq!(
        kernel.termination_reason(),
        TerminationReason::FallProtected
    );

    // 2. Full consecutive settle on slots 2, 3, 4 -> UprightRecovered (Manual/HoldSettled)
    //    preserving configured subset_mask and kp/kd (zero hardcoded 1.0 gains!).
    let (mut k2, t2) = build_synthetic_kernel_with(spec, subset_mask, kp, kd, None, None);
    let mut h2 = HalRtChannel::new(CaptureTransport::default());
    let mut now2 = monotonic_ns();
    let mut u2 = make_device(1, now2, 0.0, subset_mask, false);
    u2.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
    k2.observe_device_state_rt(&u2);
    assert!(matches!(
        start_policy(
            &mut k2,
            &t2,
            &mut h2,
            now2,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for s in 2..=4u64 {
        now2 += CONTROL_PERIOD_NS;
        let mut d = make_device(s, now2, 0.0, subset_mask, false);
        d.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
        k2.tick_rt(&d, now2, &mut h2);
    }
    assert!(k2.is_fall_reflex_armed());
    // Trigger on slot 10 (elapsed 0), fallen on 11 (elapsed 1), upright consecutively on 12, 13, 14 (elapsed 2, 3, 4)
    for step in 0..5u64 {
        now2 += CONTROL_PERIOD_NS;
        let mut d = make_device(
            10 + step,
            now2,
            if step < 2 { 0.55 } else { 0.0 },
            subset_mask,
            false,
        );
        if step >= 2 {
            d.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
        }
        k2.tick_rt(&d, now2, &mut h2);
    }
    assert!(!k2.is_fall_reflex_active());
    assert_eq!(k2.mode(), MotionMode::Manual);
    // P1-17: UprightRecovered MUST transition through Manual/Stopping (requiring HAL adoption
    // + physical body-velocity settling proof) rather than jumping directly to HoldSettled!
    assert_eq!(k2.phase(), MotionPhase::Stopping);
    assert_eq!(k2.termination_reason(), TerminationReason::FallProtected);
    let reflex_gen = k2.generation();

    // High joint velocity after HAL adoption MUST hold in Stopping (NEVER premature HoldSettled).
    now2 += CONTROL_PERIOD_NS;
    let mut d_fast = make_device(15, now2, 0.0, subset_mask, false);
    d_fast.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
    d_fast.body.velocity_rad_per_s = [0.5; MAX_BODY_JOINTS];
    d_fast.output.slot = 15;
    d_fast.output.output_generation = reflex_gen;
    d_fast.output.sent_mask = subset_mask;
    d_fast.output.verified_mask = subset_mask;
    d_fast.output.dispatched_at_ns = now2 - 1_000_000;
    k2.tick_rt(&d_fast, now2, &mut h2);
    assert_eq!(k2.mode(), MotionMode::Manual);
    assert_eq!(k2.phase(), MotionPhase::Stopping);

    // 3 consecutive fresh low-velocity slots with HAL adoption settle cleanly into HoldSettled
    // while preserving subset_mask, kp, kd!
    for s in 16..=18u64 {
        h2.transport_mut().sent.clear();
        now2 += CONTROL_PERIOD_NS;
        let mut d_post = make_device(s, now2, 0.0, subset_mask, false);
        d_post.imu.projected_gravity = [0.0, -0.1, -0.994_987_4];
        d_post.output.slot = s;
        d_post.output.output_generation = reflex_gen;
        d_post.output.sent_mask = subset_mask;
        d_post.output.verified_mask = subset_mask;
        d_post.output.dispatched_at_ns = now2 - 1_000_000;
        k2.tick_rt(&d_post, now2, &mut h2);
    }
    assert_eq!(k2.mode(), MotionMode::Manual);
    assert_eq!(k2.phase(), MotionPhase::HoldSettled);
    let settled_frame = h2
        .transport_mut()
        .sent
        .iter()
        .find_map(|f| match f {
            HalRtFrame::ActuationFrame(af) => Some(*af),
            _ => None,
        })
        .unwrap();
    assert_eq!(settled_frame.active_mask, subset_mask);
    assert_eq!(settled_frame.kp_scale[0], kp);
    assert_eq!(settled_frame.kd_scale[0], kd);
}

#[test]
fn p1_06_p1_07_imu_freshness_real_dt_slot_window_and_hal_readback_adopted_target() {
    let capture = Arc::new(Mutex::new(Vec::<f64>::new()));
    let (mut kernel, table) = build_synthetic_kernel_with(
        synthetic_spec(5),
        topology_body_mask(4),
        4.0 / 48.0,
        0.0,
        None,
        Some(Arc::clone(&capture)),
    );
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();

    // P1-06: Stale IMU (> 40ms) and future IMU (> now) MUST be rejected on StartPolicy!
    let mut stale_imu = make_device(1, now, 0.02, 0x0F, false);
    stale_imu.imu.sample_end_ns = now.saturating_sub(60_000_000);
    stale_imu.imu.sample_start_ns = stale_imu.imu.sample_end_ns - 1_000_000;
    kernel.observe_device_state_rt(&stale_imu);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    let mut future_imu = make_device(2, now, 0.02, 0x0F, false);
    future_imu.imu.sample_end_ns = now + 5_000_000;
    kernel.observe_device_state_rt(&future_imu);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // Fresh IMU -> StartPolicy accepted; stale IMU ticks while standalone reflex is active
    // MUST fail closed cleanly (Standby/SafetyFault + reflex_armed=false) instead of holding blindly!
    kernel.observe_device_state_rt(&make_device(3, now, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    now += CONTROL_PERIOD_NS;
    let mut stale_active = make_device(4, now, 0.02, 0x0F, false);
    stale_active.imu.sample_end_ns = now.saturating_sub(80_000_000);
    stale_active.imu.sample_start_ns = stale_active.imu.sample_end_ns - 1_000_000;
    kernel.tick_rt(&stale_active, now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
    assert!(
        !kernel.is_fall_reflex_armed(),
        "stale IMU must disarm standalone reflex and revoke cleanly"
    );

    // Re-start with fresh IMU -> 3 fresh upright ticks -> armed.
    now += CONTROL_PERIOD_NS;
    kernel.observe_device_state_rt(&make_device(7, now, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for s in 8..=10u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(s, now, 0.05, 0x0F, false), now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());

    // P1-06 real dt check: jump by 100ms (5 slots skipped) with tilt 0.05 -> 0.15 rad.
    // With bogus fixed 20ms dt, rate = 5.0 rad/s -> pred = 0.15 + 0.12*5.0 = 0.75 >= 0.40 (spurious trigger!).
    // With real 100ms dt, rate = 1.0 rad/s -> pred = 0.15 + 0.12*1.0 = 0.27 < 0.40 (NO spurious trigger!).
    now += 100_000_000;
    kernel.tick_rt(&make_device(15, now, 0.15, 0x0F, false), now, &mut hal);
    assert!(
        !kernel.is_fall_reflex_active(),
        "real dt (100ms) must prevent spurious predictive fall trigger"
    );

    // Trigger genuine fall at slot 16 -> capture history & inspect P1-07 adopted_target!
    now += CONTROL_PERIOD_NS;
    let d16 = make_device(16, now, 0.55, 0x0F, false);
    kernel.tick_rt(&d16, now, &mut hal);
    assert!(kernel.is_fall_reflex_active());
    let reflex_gen = kernel.build_motion_snapshot().generation;

    // Next tick (slot 17) WITHOUT HAL output readback verification (verified_mask == 0):
    // Body adopted_target valid flag in history tail MUST be 0.0 (NOT fabricated from send_frame!).
    now += CONTROL_PERIOD_NS;
    let mut d17 = make_device(17, now, 0.55, 0x0F, false);
    d17.gimbal.commanded_rad = [0.22, -0.11, 0.0];
    kernel.tick_rt(&d17, now, &mut hal);
    let a = 6usize;
    let signals = 6 + 3 * a;
    let frame_dim = 3 * signals + 1;
    let snap17 = capture.lock().unwrap().clone();
    let tail17 = &snap17[(4 - 1) * frame_dim..4 * frame_dim];
    // Body axis 0 adopted_target is at idx = 6 + 2*a + 0; valid flag at signals + idx.
    assert_eq!(
        tail17[signals + 6 + 2 * a],
        0.0,
        "unverified body output must mark adopted_target invalid"
    );
    // Gimbal axis (oi=4 -> Gimbal(1), oi=5 -> Gimbal(0)) MUST reflect HAL commanded_rad!
    assert_eq!(tail17[signals + 6 + 2 * a + 4], 1.0);
    assert!((tail17[6 + 2 * a + 4] - (-0.11)).abs() < 1e-5);
    assert!((tail17[6 + 2 * a + 5] - 0.22).abs() < 1e-5);

    // Tick 18 WITH HAL OutputEvidence verifying slot 17 & reflex_gen on mask 0b0011:
    now += CONTROL_PERIOD_NS;
    let mut d18 = make_device(18, now, 0.55, 0x0F, false);
    d18.output.slot = 17;
    d18.output.output_generation = reflex_gen;
    d18.output.verified_mask = 0b0011;
    d18.output.unknown_mask = 0;
    d18.output.dispatched_at_ns = now - 5_000_000;
    kernel.tick_rt(&d18, now, &mut hal);
    let snap18 = capture.lock().unwrap().clone();
    let tail18 = &snap18[(4 - 1) * frame_dim..4 * frame_dim];
    assert_eq!(
        tail18[signals + 6 + 2 * a],
        1.0,
        "verified axis 0 must be valid"
    );
    assert!((tail18[6 + 2 * a] - 0.35).abs() < 1e-5);
    assert_eq!(
        tail18[signals + 6 + 2 * a + 2],
        0.0,
        "unverified axis 2 must remain invalid"
    );

    // P1-06 HAL slot / monotonic clock protection window bound:
    // Jumping HAL slot to 16 + 5 = 21 (elapsed >= max_slots=5) MUST immediately finish reflex!
    now += CONTROL_PERIOD_NS;
    kernel.tick_rt(&make_device(21, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(
        !kernel.is_fall_reflex_active(),
        "protection window must terminate immediately once HAL slot advances past max_slots"
    );
    assert_eq!(kernel.mode(), MotionMode::Standby);
}

#[test]
fn sparse_reflex_body_mask_accepted_and_unbound_mask_rejected() {
    // R2-02 [HIGH]: 4-joint platform where safety_reflex binds ONLY sparse body joints 0 & 3
    // (body_mask = 0b1001) plus 1 gimbal axis (action_words = 3, gimbal_mask = 0b001).
    // Previously `topology_body_mask(action_words)` produced `0b0111` and wrongly rejected `0b1001`!
    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
    let axis_count = 3;
    let history_len = 2;
    let frame_layout = ReflexFrameLayout::new(axis_count, false).unwrap();
    let frame_dim = frame_layout.frame_dim;
    let bound_axes = BoundReflexAxes::from_axes(Arc::from(vec![
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(3),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Gimbal(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.4,
            target_hi: 0.4,
            vel_unmeasured: false,
            stand_ref_rad: None,
        },
    ]))
    .unwrap();
    assert_eq!(bound_axes.body_mask(), 0b1001);
    assert_eq!(bound_axes.gimbal_mask(), 0b001);

    let make_reg = |active_mask: u32| {
        let release = ActiveRelease {
            revision: 1,
            platform_digest: [0x11; 32],
            approval_digest: [0x22; 32],
            catalog_digest: [0x66; 32],
            catalog_generation: 1,
        };
        let preloaded = PreloadedSafetyReflex {
            spec: synthetic_spec(10),
            layout: ReflexLayout {
                history_len,
                frame_dim,
                axis_count,
                frame_layout,
                period_ns: CONTROL_PERIOD_NS,
                gyro_scale_rad_s: 2.0,
                velocity_scale_rad_s: 4.0,
                has_remaining_slot: false,
            },
            bound_axes: bound_axes.clone(),
            active_mask,
            present_gimbal_mask: bound_axes.gimbal_mask(),
            kp_scale: 1.0,
            kd_scale: 1.0,
            slot_id: PolicySlotId(0),
        };
        let reg = RegisteredPolicy {
            policy_id: "sparse_reflex".to_owned(),
            slot_id: PolicySlotId(0),
            snapshot_words: history_len * frame_dim,
            action_words: axis_count,
            active_mask,
            default_kp_scale: 1.0,
            default_kd_scale: 1.0,
            kind: RegisteredPolicyKind::SafetyReflex {
                stop_plan: StopPlan::CancelOnly,
                stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
                entry_gate: None,
            },
            approved_approval_digest: release.approval_digest,
            approved_catalog_generation: release.catalog_generation,
            approved_entry_digest: [0x77; 32],
        };
        let identity = KernelIdentity {
            boot_id: 0xAA,
            hal_boot_id: 0xBB,
            active_release: release,
            connection_epoch: 1,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_GIMBAL | HAL_CAP_IMU,
            joint_names: joints.clone(),
            topology_sha256: [0x33; 32],
            calibration_sha256: [0x44; 32],
            resolved_limits_sha256: [0x55; 32],
            body_limits_rad: limits.clone(),
        };
        let slot = Arc::new(SyntheticReflexSlot {
            history_len,
            frame_dim,
            axis_count,
            target_val: 0.1,
            last_snapshot: None,
        }) as Arc<dyn PreloadedPolicySlot>;
        RobotKernel::new(
            identity,
            KernelPolicyCatalog {
                registered: vec![reg],
                worker_slots: vec![slot],
                safety_reflex: Some(preloaded),
            },
            KernelTimingConfig::default(),
        )
    };

    // Exact sparse bound mask `0b1001` succeeds!
    assert!(make_reg(0b1001).is_ok());
    // Unbound joint bit (joint 1 in `0b0011` or joint 2 in `0b0101`) fails closed!
    assert_eq!(
        make_reg(0b0011)
            .err()
            .expect("unbound mask must fail")
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        make_reg(0b0101)
            .err()
            .expect("unbound mask must fail")
            .kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn reflex_entry_gate_gravity_matches_between_platform_info_and_start_policy() {
    // R2-09: When an explicit `reflex_entry_gate` has a different gravity target than
    // `arming.gravity_target`, `GetPlatformInfo` MUST publish the explicit gate's gravity
    // AND positions, matching what `StartPolicy` actually admits!
    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
    let gate_gravity = [0.5_f64.sin(), 0.0, -(0.5_f64.cos())];
    let mut gate_pos = BTreeMap::new();
    for (i, name) in joints.iter().enumerate() {
        gate_pos.insert(name.clone(), 0.1 * (i as f64));
    }
    let gate_spec = EntryGate {
        poses: vec![EntryPoseSpec {
            seed: Some(0),
            projected_gravity: gate_gravity,
            joint_positions_rad: Some(gate_pos),
            reset_joint_targets_rad: None,
        }],
        handoff_poses: Vec::new(),
        first_pose_only: true,
        max_joint_error_rad: 0.05,
        joint_rmse_rad: None,
        gravity_error_rad: 0.1,
        angular_speed_rad_per_s: Some(1.0),
    };
    let compiled =
        CompiledEntryGate::from_body_topology(&gate_spec, &joints, Some(&limits), None).unwrap();
    let expected_gravity = compiled.primary_gravity();
    let (mut kernel, table) =
        build_synthetic_kernel_with(synthetic_spec(10), 0x0F, 1.0, 1.0, Some(compiled), None);

    let info = kernel.build_platform_info();
    let fp_info = info
        .policies
        .iter()
        .find(|p| p.policy_id == "fall_protection")
        .expect("fall_protection metadata");
    let pub_grav = fp_info.entry_projected_gravity.expect("entry gravity");
    for k in 0..3 {
        assert!(
            (pub_grav[k] - expected_gravity[k]).abs() < 1e-12,
            "GetPlatformInfo must publish reflex_entry_gate gravity, not arm_gravity_target"
        );
    }
    let pub_pos = fp_info.entry_joint_positions_rad.expect("entry positions");
    assert!((pub_pos[1] - 0.1).abs() < 1e-6);
    assert!((pub_pos[3] - 0.3).abs() < 1e-6);

    // Preparing the exact published posture is admitted by StartPolicy!
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let now = monotonic_ns();
    let mut dev = make_device(1, now, 0.5, 0x0F, false);
    dev.imu.projected_gravity = [pub_grav[0] as f32, pub_grav[1] as f32, pub_grav[2] as f32];
    dev.body.position_rad = pub_pos;
    kernel.observe_device_state_rt(&dev);
    let resp = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_body_intent(&kernel),
            spec: PolicyLaunchSpec {
                policy_id: "fall_protection".into(),
                entry_digest: [0x77; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(kernel.authority_epoch()),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(resp, ControlResponse::Accepted { .. }), "{resp:?}");
}

#[test]
fn r3_01_fall_reflex_rejects_missing_or_out_of_limits_stand_ref_rad_on_active_body_joint() {
    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
    let axis_count = 4;
    let history_len = 2;
    let frame_layout = ReflexFrameLayout::new(axis_count, false).unwrap();
    let frame_dim = frame_layout.frame_dim;

    for bad_stand_ref in [None, Some(1.5f32), Some(f32::NAN)] {
        let mut axes = Vec::with_capacity(axis_count);
        for i in 0..4 {
            axes.push(BoundReflexAxis {
                target: ReflexAxisTarget::Body(i),
                sensor_center: 0.0,
                sensor_inv_scale: 1.0,
                target_lo: -0.9,
                target_hi: 0.9,
                vel_unmeasured: false,
                stand_ref_rad: if i == 2 { bad_stand_ref } else { Some(0.0) },
            });
        }
        let release = ActiveRelease {
            revision: 1,
            platform_digest: [0x11; 32],
            approval_digest: [0x22; 32],
            catalog_digest: [0x66; 32],
            catalog_generation: 1,
        };
        let preloaded = PreloadedSafetyReflex {
            spec: synthetic_spec(10),
            layout: ReflexLayout {
                history_len,
                frame_dim,
                axis_count,
                frame_layout,
                period_ns: CONTROL_PERIOD_NS,
                gyro_scale_rad_s: 2.0,
                velocity_scale_rad_s: 4.0,
                has_remaining_slot: false,
            },
            bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
            active_mask: topology_body_mask(4),
            present_gimbal_mask: 0,
            kp_scale: 1.0,
            kd_scale: 1.0,
            slot_id: PolicySlotId(0),
        };
        let reg = RegisteredPolicy {
            policy_id: "fall_protection".to_owned(),
            slot_id: PolicySlotId(0),
            snapshot_words: history_len * frame_dim,
            action_words: axis_count,
            active_mask: topology_body_mask(4),
            default_kp_scale: 1.0,
            default_kd_scale: 1.0,
            kind: RegisteredPolicyKind::SafetyReflex {
                stop_plan: StopPlan::CancelOnly,
                stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
                entry_gate: None,
            },
            approved_approval_digest: release.approval_digest,
            approved_catalog_generation: release.catalog_generation,
            approved_entry_digest: [0x77; 32],
        };
        let identity = KernelIdentity {
            boot_id: 0xAA,
            hal_boot_id: 0xBB,
            active_release: release,
            connection_epoch: 1,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU,
            joint_names: joints.clone(),
            topology_sha256: [0x33; 32],
            calibration_sha256: [0x44; 32],
            resolved_limits_sha256: [0x55; 32],
            body_limits_rad: limits.clone(),
        };
        let slot = Arc::new(SyntheticReflexSlot {
            history_len,
            frame_dim,
            axis_count,
            target_val: 0.0,
            last_snapshot: None,
        }) as Arc<dyn PreloadedPolicySlot>;
        let err = RobotKernel::new(
            identity,
            KernelPolicyCatalog {
                registered: vec![reg],
                worker_slots: vec![slot],
                safety_reflex: Some(preloaded),
            },
            KernelTimingConfig::default(),
        )
        .err()
        .expect("missing/invalid active stand_ref_rad must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}

#[test]
fn r3_02_sparse_gimbal_reflex_preserves_uncontrolled_axis_hold_and_rejects_when_unavailable() {
    // build_synthetic_kernel binds ONLY Gimbal(0) and Gimbal(1), leaving Gimbal(2) present but
    // uncontrolled by the reflex model!
    let (mut kernel, table) = build_synthetic_kernel(8);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();

    let mut upright = make_device(1, now, 0.02, 0x0F, false);
    upright.gimbal.position_rad = [0.05, -0.05, 0.18];
    kernel.observe_device_state_rt(&upright);
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        let mut d = make_device(2 + i, now, 0.02, 0x0F, false);
        d.gimbal.position_rad = [0.05, -0.05, 0.18];
        kernel.tick_rt(&d, now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());

    // 1. Trigger fall with fresh axis 2 feedback at 0.18 rad -> GimbalFrame Move MUST hold 0.18
    //    on axis 2 (NEVER silently write 0.0!), while reflex drives axis 0 = 0.35, axis 1 = 0.25!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let mut d_trig = make_device(10, now, 0.55, 0x0F, false);
    d_trig.gimbal.position_rad = [0.05, -0.05, 0.18];
    let out1 = kernel.tick_rt(&d_trig, now, &mut hal);
    assert!(out1.body_frame_sent && out1.gimbal_frame_sent);
    let gf1 = hal
        .transport_mut()
        .sent
        .iter()
        .find_map(|f| match f {
            HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move => Some(*gf),
            _ => None,
        })
        .expect("sparse reflex with fresh axis 2 feedback must emit Move");
    assert!((gf1.target_rad[0] - 0.35).abs() < 1e-6);
    assert!((gf1.target_rad[1] - 0.25).abs() < 1e-6);
    assert!(
        (gf1.target_rad[2] - 0.18).abs() < 1e-6,
        "uncontrolled present axis 2 must hold 0.18 rad, got {}",
        gf1.target_rad[2]
    );

    // 2. Next tick: even if axis 2 physically shifts to 0.16 while valid, latched hold stays 0.18!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let mut d_next = make_device(11, now, 0.55, 0x0F, false);
    d_next.gimbal.position_rad = [0.10, 0.10, 0.16];
    let out2 = kernel.tick_rt(&d_next, now, &mut hal);
    assert!(out2.body_frame_sent && out2.gimbal_frame_sent);
    let gf2 = hal
        .transport_mut()
        .sent
        .iter()
        .find_map(|f| match f {
            HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move => Some(*gf),
            _ => None,
        })
        .expect("next tick with fresh axis 2 feedback must emit Move");
    assert!((gf2.target_rad[2] - 0.18).abs() < 1e-6);

    // 3. When uncontrolled present axis 2 drops out of valid_mask (bit 2 = 0), partial gimbal
    //    override MUST be rejected (no Move frame emitted!), while body protection still runs!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let mut d_invalid_axis2 = make_device(12, now, 0.55, 0x0F, false);
    d_invalid_axis2.gimbal.valid_mask = 0b011;
    let out3 = kernel.tick_rt(&d_invalid_axis2, now, &mut hal);
    assert!(out3.body_frame_sent);
    assert!(
        !out3.gimbal_frame_sent,
        "partial gimbal override must be rejected when uncontrolled present axis feedback is unavailable"
    );
    assert!(
        !hal.transport_mut()
            .sent
            .iter()
            .any(|f| matches!(f, HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move))
    );
}

#[test]
fn safety_reflex_hold_current_targets_stop_disarms_and_settles_while_active_brace_and_cancel_only_stay_blocked()
 {
    fn build_reflex_kernel_with_stop(
        stop_behavior: AuthorizedStopBehavior,
        stand_targets: [f32; 4],
    ) -> (RobotKernel, PolicyPrepTable) {
        let mut spec = synthetic_spec(6);
        for (i, &val) in stand_targets.iter().enumerate() {
            spec.settle
                .stand_reference_rad
                .insert(format!("b{i}"), f64::from(val));
        }
        let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
        let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
        let axis_count = 4;
        let history_len = 2;
        let frame_layout = ReflexFrameLayout::new(axis_count, false).unwrap();
        let frame_dim = frame_layout.frame_dim;
        let mut axes = Vec::with_capacity(axis_count);
        let mut stand_hold_targets_rad = [0.0f32; MAX_BODY_JOINTS];
        for (i, &val) in stand_targets.iter().enumerate() {
            stand_hold_targets_rad[i] = val;
            axes.push(BoundReflexAxis {
                target: ReflexAxisTarget::Body(i),
                sensor_center: 0.0,
                sensor_inv_scale: 1.0,
                target_lo: -0.9,
                target_hi: 0.9,
                vel_unmeasured: false,
                stand_ref_rad: Some(val),
            });
        }
        let active_mask = topology_body_mask(4);
        let preloaded = PreloadedSafetyReflex {
            spec,
            layout: ReflexLayout {
                history_len,
                frame_dim,
                axis_count,
                frame_layout,
                period_ns: CONTROL_PERIOD_NS,
                gyro_scale_rad_s: 2.0,
                velocity_scale_rad_s: 4.0,
                has_remaining_slot: false,
            },
            bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
            active_mask,
            present_gimbal_mask: 0,
            kp_scale: 0.5,
            kd_scale: 0.25,
            slot_id: PolicySlotId(0),
        };
        let release = ActiveRelease {
            revision: 1,
            platform_digest: [0x11; 32],
            approval_digest: [0x22; 32],
            catalog_digest: [0x66; 32],
            catalog_generation: 1,
        };
        let timing = KernelTimingConfig::default();
        let stop_plan = StopPlan::compile(&stop_behavior, &[], None, &timing).unwrap();
        let reg = RegisteredPolicy {
            policy_id: "fall_protection".to_owned(),
            slot_id: PolicySlotId(0),
            snapshot_words: history_len * frame_dim,
            action_words: axis_count,
            active_mask,
            default_kp_scale: 0.5,
            default_kd_scale: 0.25,
            kind: RegisteredPolicyKind::SafetyReflex {
                stop_plan,
                stand_hold_targets_rad,
                entry_gate: None,
            },
            approved_approval_digest: release.approval_digest,
            approved_catalog_generation: release.catalog_generation,
            approved_entry_digest: [0x77; 32],
        };
        let identity = KernelIdentity {
            boot_id: 0xAA,
            hal_boot_id: 0xBB,
            active_release: release,
            connection_epoch: 1,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU,
            joint_names: joints,
            topology_sha256: [0x33; 32],
            calibration_sha256: [0x44; 32],
            resolved_limits_sha256: [0x55; 32],
            body_limits_rad: limits.clone(),
        };
        let packed = pack_body_limits_f32(&limits, 4).unwrap();
        let table = PolicyPrepTable::new(
            vec![PolicyPrepEntry {
                policy_id: "fall_protection".to_owned(),
                policy_idx: 0,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: None,
            }],
            CONTROL_PERIOD_NS,
            active_mask,
            packed,
        );
        let slot = Arc::new(SyntheticReflexSlot {
            history_len,
            frame_dim,
            axis_count,
            target_val: 0.35,
            last_snapshot: None,
        }) as Arc<dyn PreloadedPolicySlot>;
        let kernel = RobotKernel::new(
            identity,
            KernelPolicyCatalog {
                registered: vec![reg],
                worker_slots: vec![slot],
                safety_reflex: Some(preloaded),
            },
            timing,
        )
        .unwrap();
        (kernel, table)
    }

    let hold_behavior = AuthorizedStopBehavior::HoldCurrentTargets {
        stop_adoption_budget_ms: 200,
        settled_confirm_ms: 300,
    };
    let stand_targets = [0.12f32, -0.08, 0.15, -0.05];

    // (a) Upright guard configured with HoldCurrentTargets accepts Stop, disarms reflex,
    //     settles cleanly into HoldSettled with torque ON at stand_hold_targets_rad,
    //     and never re-arms or triggers while stopped.
    let (mut kernel, table) = build_reflex_kernel_with_stop(hold_behavior.clone(), stand_targets);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();
    kernel.observe_device_state_rt(&make_device(1, now, 0.02, 0x0F, false));
    let start_gen = match start_policy(
        &mut kernel,
        &table,
        &mut hal,
        now,
        "fall_protection",
        [0x77; 32],
        false,
    ) {
        ControlResponse::Accepted { generation } => generation,
        other => panic!("expected Accepted, got {other:?}"),
    };
    for slot in 2..=4u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(slot, now, 0.02, 0x0F, false), now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());
    assert!(!kernel.is_fall_reflex_active());

    let stop_resp = kernel.handle_control_request(
        ControlRequest::Stop {
            expected_generation: Some(start_gen),
        }
        .fenced(kernel.authority_epoch()),
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(stop_resp, ControlResponse::Accepted { generation } if generation > start_gen),
        "HoldCurrentTargets safety_reflex guard must accept Stop: {stop_resp:?}"
    );
    assert!(!kernel.is_fall_reflex_armed());
    assert!(!kernel.is_fall_reflex_active());
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::Stopping);
    assert_eq!(kernel.termination_reason(), TerminationReason::Stopped);

    // Emit the first stopping frame (slot 5) and settle across slots 6..=8 with (0, 0, 0) allocs.
    hal.transport_mut().sent.clear();
    hal.transport_mut().sent.reserve(16);
    let ((), counts) = count_allocs(|| {
        now += CONTROL_PERIOD_NS;
        let out5 = kernel.tick_rt(&make_device(5, now, 0.02, 0x0F, false), now, &mut hal);
        assert!(out5.body_frame_sent);
        assert_eq!(kernel.phase(), MotionPhase::Stopping);

        for slot in 6..=8u64 {
            now += CONTROL_PERIOD_NS;
            let mut dev = make_device(slot, now, 0.02, 0x0F, false);
            dev.body.sample_ns = now - 500_000;
            dev.output.slot = slot;
            dev.output.output_generation = start_gen;
            dev.output.sent_mask = 0x0F;
            dev.output.verified_mask = 0x0F;
            dev.output.unknown_mask = 0;
            dev.output.dispatched_at_ns = now - 1_000_000;
            let out = kernel.tick_rt(&dev, now, &mut hal);
            assert!(out.body_frame_sent);
        }
    });
    assert_eq!(counts, (0, 0, 0));
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
    assert_eq!(kernel.termination_reason(), TerminationReason::Stopped);
    assert!(!kernel.is_fall_reflex_armed() && !kernel.is_fall_reflex_active());

    // Verify every emitted frame held upright stand_hold_targets_rad without releasing torque.
    let last_body = hal
        .transport_mut()
        .sent
        .iter()
        .rev()
        .find_map(|f| match f {
            HalRtFrame::ActuationFrame(af) => Some(*af),
            _ => None,
        })
        .expect("body ActuationFrame emitted during HoldSettled");
    assert_eq!(last_body.mode, ActuationMode::HoldPosition);
    assert_eq!(last_body.active_mask, 0x0F);
    for (i, &expected) in stand_targets.iter().enumerate() {
        assert!((last_body.target_rad[i] - expected).abs() < 1e-6);
    }

    // Subsequent large tilt while stopped in HoldSettled must NOT re-arm or trigger reflex.
    for slot in 9..=12u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(slot, now, 0.55, 0x0F, false), now, &mut hal);
        assert!(!kernel.is_fall_reflex_armed());
        assert!(!kernel.is_fall_reflex_active());
        assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
    }

    // (b) While actively bracing (`is_fall_reflex_active() == true`), even HoldCurrentTargets
    //     MUST still reject Stop (and Release) with SafetyInhibited!
    let (mut k_brace, t_brace) = build_reflex_kernel_with_stop(hold_behavior, stand_targets);
    let mut h_brace = HalRtChannel::new(CaptureTransport::default());
    let mut now_b = monotonic_ns();
    k_brace.observe_device_state_rt(&make_device(1, now_b, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(
            &mut k_brace,
            &t_brace,
            &mut h_brace,
            now_b,
            "fall_protection",
            [0x77; 32],
            false,
        ),
        ControlResponse::Accepted { .. }
    ));
    for slot in 2..=4u64 {
        now_b += CONTROL_PERIOD_NS;
        k_brace.tick_rt(
            &make_device(slot, now_b, 0.02, 0x0F, false),
            now_b,
            &mut h_brace,
        );
    }
    now_b += CONTROL_PERIOD_NS;
    k_brace.tick_rt(
        &make_device(5, now_b, 0.55, 0x0F, false),
        now_b,
        &mut h_brace,
    );
    assert!(k_brace.is_fall_reflex_active());
    let brace_epoch = k_brace.authority_epoch();
    let stop_during_brace = k_brace.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: brace_epoch,
            request: Box::new(ControlRequest::Stop {
                expected_generation: None,
            }),
        },
        &t_brace,
        now_b,
        &mut h_brace,
    );
    assert!(matches!(
        stop_during_brace,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // (c) CancelOnly safety_reflex STILL rejects Stop with StopNotAuthorized.
    let (mut k_cancel, t_cancel) =
        build_reflex_kernel_with_stop(AuthorizedStopBehavior::CancelOnly, stand_targets);
    let mut h_cancel = HalRtChannel::new(CaptureTransport::default());
    let now_c = monotonic_ns();
    k_cancel.observe_device_state_rt(&make_device(1, now_c, 0.02, 0x0F, false));
    let cancel_gen = match start_policy(
        &mut k_cancel,
        &t_cancel,
        &mut h_cancel,
        now_c,
        "fall_protection",
        [0x77; 32],
        false,
    ) {
        ControlResponse::Accepted { generation } => generation,
        other => panic!("expected Accepted, got {other:?}"),
    };
    let stop_cancel = k_cancel.handle_control_request(
        ControlRequest::Stop {
            expected_generation: Some(cancel_gen),
        }
        .fenced(k_cancel.authority_epoch()),
        &t_cancel,
        now_c,
        &mut h_cancel,
    );
    assert!(matches!(
        stop_cancel,
        ControlResponse::Rejected {
            code: ControlErrorCode::StopNotAuthorized,
            ..
        }
    ));
}

#[test]
fn arch_rc_03_reflex_must_not_emit_gimbal_move_while_stop_awaits_hal_confirm() {
    // Exact `rc.md` window:
    // 1. Arm fall reflex while gimbal is Running.
    // 2. Accept GimbalControl(Stop) -> tick N sends GimbalCmdKind::Stop (StopAwaitingHalConfirm).
    // 3. Tick N+1: HAL STILL reports Running (stop_confirmed = false) AND fall reflex triggers!
    //    Reflex MUST NOT emit GimbalCmdKind::Move while stop is awaiting HAL confirmation!
    // 4. Once HAL confirms Stopped + stop_confirmed = true, GimbalOperation returns to Idle and
    //    subsequent reflex ticks may emit GimbalCmdKind::Move cleanly.
    let (mut kernel, table) = build_synthetic_kernel(10);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();

    kernel.observe_device_state_rt(&make_device(1, now, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(2 + i, now, 0.02, 0x0F, false), now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());

    // Submit GimbalControl(Stop) -> StopPendingSend.
    let gstop = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: 0,
            expected_gimbal_generation: kernel.gimbal_generation(),
            sequence: 0,
            cmd: GimbalCommandKind::Stop,
            target_rad: [0.0; 3],
        }),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(gstop, ControlResponse::GimbalAccepted { .. }));

    // Tick N: emits GimbalCmdKind::Stop and transitions to StopAwaitingHalConfirm.
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let out_n = kernel.tick_rt(&make_device(6, now, 0.02, 0x0F, false), now, &mut hal);
    assert!(out_n.gimbal_frame_sent);
    assert!(
        hal.transport()
            .sent
            .iter()
            .any(|f| matches!(f, HalRtFrame::GimbalFrame(g) if g.cmd == GimbalCmdKind::Stop))
    );

    // Tick N+1: HAL still reports Running / stop_confirmed=false AND hard tilt triggers fall reflex!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let out_n1 = kernel.tick_rt(&make_device(7, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(kernel.is_fall_reflex_active());
    assert!(out_n1.body_frame_sent);
    assert!(
        !hal.transport()
            .sent
            .iter()
            .any(|f| matches!(f, HalRtFrame::GimbalFrame(g) if g.cmd == GimbalCmdKind::Move)),
        "ARCH-RC-03: reflex MUST NOT emit GimbalCmdKind::Move while Stop is awaiting HAL confirm"
    );

    // Tick N+2: HAL physically confirms Stopped + stop_confirmed=true -> clears StopAwaitingHalConfirm
    // to Idle (still no Move while Stopped because `!gimbal.is_running()`).
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let mut dev_confirmed = make_device(8, now, 0.55, 0x0F, false);
    dev_confirmed.gimbal.run_state = GimbalRunState::Stopped;
    dev_confirmed.gimbal.stop_confirmed = true;
    let out_n2 = kernel.tick_rt(&dev_confirmed, now, &mut hal);
    assert!(out_n2.body_frame_sent);
    assert!(!out_n2.gimbal_frame_sent);

    // Tick N+3: Once gimbal is Running again after stop confirmation cleared to Idle, reflex may Move.
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let out_n3 = kernel.tick_rt(&make_device(9, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(out_n3.body_frame_sent);
    assert!(
        hal.transport()
            .sent
            .iter()
            .any(|f| matches!(f, HalRtFrame::GimbalFrame(g) if g.cmd == GimbalCmdKind::Move)),
        "after HAL confirms Stopped and gimbal later returns to Running, reflex gimbal override may resume"
    );
}

#[test]
fn arch_rc_05_mask_shrink_readback_fault_during_protecting_revokes_without_split_brain() {
    // Build a reflex with sparse mask 0b0011 while prior Manual energized 0b1111, so triggering
    // fall reflex shrinks expected_active_mask (0b1111 -> 0b0011). When HAL fails to de-energize
    // bits 2..3 on readback, check_mask_shrink_readback_rt calls revoke_body_rt(SafetyFault) and
    // MUST atomically clear BOTH body mode (Standby/Idle) AND is_fall_reflex_active() == false!
    let (mut kernel, table) =
        build_synthetic_kernel_with(synthetic_spec(10), 0b0011, 4.0 / 48.0, 0.0, None, None);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();

    // Start walk (mask 0x0F) with arm_safety_reflex = true and arm upright.
    kernel.observe_device_state_rt(&make_device(1, now, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(&mut kernel, &table, &mut hal, now, "walk", [0x88; 32], true),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(2 + i, now, 0.02, 0x0F, false), now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());

    // Trigger fall reflex -> BodyExecutor::Protecting with mask 0b0011 (shrink from 0x0F!).
    now += CONTROL_PERIOD_NS;
    let out_trig = kernel.tick_rt(&make_device(6, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(out_trig.body_frame_sent);
    assert!(kernel.is_fall_reflex_active());
    let reflex_gen = kernel.generation();

    // Next tick: HAL reports post-shrink OutputEvidence (slot > 6, matching output_generation,
    // verified_mask covering 0b0011), yet body.torque_on_mask STILL has bits 2..3 energized!
    // check_mask_shrink_readback_rt revokes body -> Standby + Idle + reflex_active == false!
    now += CONTROL_PERIOD_NS;
    let mut bad_readback = make_device(7, now, 0.55, 0x0F, false);
    bad_readback.output.slot = 7;
    bad_readback.output.output_generation = reflex_gen;
    bad_readback.output.sent_mask = 0b0011;
    bad_readback.output.verified_mask = 0b0011;
    bad_readback.output.unknown_mask = 0;
    bad_readback.output.dispatched_at_ns = now;
    let _ = kernel.tick_rt(&bad_readback, now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.phase(), MotionPhase::Idle);
    assert!(!kernel.is_fall_reflex_active());
    assert!(!kernel.rt_snapshot().reflex_active);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);

    // Subsequent tick stays cleanly in Standby/SafetyFault (no split-brain or InferenceMissed!).
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&make_device(8, now, 0.55, 0x00, false), now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert!(!kernel.is_fall_reflex_active());
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
}

#[test]
fn arch_rc_02_and_arch_x_01_unified_stop_deadman_reflex_disarm_and_take_authority_and_exit_brace_lockout()
 {
    use onboard_robot_control_sdk::{ExitAction, StopRamp};

    fn make_walk_with_reflex_kernel() -> (RobotKernel, PolicyPrepTable) {
        let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
        let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
        let axis_count = 4;
        let history_len = 2;
        let frame_layout = ReflexFrameLayout::new(axis_count, false).unwrap();
        let frame_dim = frame_layout.frame_dim;
        let axes: Vec<BoundReflexAxis> = (0..4)
            .map(|i| BoundReflexAxis {
                target: ReflexAxisTarget::Body(i),
                sensor_center: 0.0,
                sensor_inv_scale: 1.0,
                target_lo: -0.9,
                target_hi: 0.9,
                vel_unmeasured: false,
                stand_ref_rad: Some(0.0),
            })
            .collect();
        let active_mask = topology_body_mask(4);
        let release = ActiveRelease {
            revision: 1,
            platform_digest: [0x11; 32],
            approval_digest: [0x22; 32],
            catalog_digest: [0x66; 32],
            catalog_generation: 1,
        };
        let timing = KernelTimingConfig::default();
        let hold_stop = AuthorizedStopBehavior::HoldCurrentTargets {
            stop_adoption_budget_ms: 200,
            settled_confirm_ms: 300,
        };
        let stop_plan = StopPlan::compile(&hold_stop, &[], None, &timing).unwrap();
        let _ = StopRamp::ImmediateZero;
        let preloaded = PreloadedSafetyReflex {
            spec: synthetic_spec(8),
            layout: ReflexLayout {
                history_len,
                frame_dim,
                axis_count,
                frame_layout,
                period_ns: CONTROL_PERIOD_NS,
                gyro_scale_rad_s: 2.0,
                velocity_scale_rad_s: 4.0,
                has_remaining_slot: false,
            },
            bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
            active_mask,
            present_gimbal_mask: 0,
            kp_scale: 1.0,
            kd_scale: 1.0,
            slot_id: PolicySlotId(0),
        };
        let reg_reflex = RegisteredPolicy {
            policy_id: "fall_protection".into(),
            slot_id: PolicySlotId(0),
            snapshot_words: history_len * frame_dim,
            action_words: axis_count,
            active_mask,
            default_kp_scale: 1.0,
            default_kd_scale: 1.0,
            kind: RegisteredPolicyKind::SafetyReflex {
                stop_plan: StopPlan::CancelOnly,
                stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
                entry_gate: None,
            },
            approved_approval_digest: release.approval_digest,
            approved_catalog_generation: release.catalog_generation,
            approved_entry_digest: [0x77; 32],
        };
        let reg_walk = RegisteredPolicy {
            policy_id: "walk".into(),
            slot_id: PolicySlotId(1),
            snapshot_words: 8,
            action_words: 4,
            active_mask,
            default_kp_scale: 1.0,
            default_kd_scale: 1.0,
            kind: RegisteredPolicyKind::ChannelDriven {
                stop_plan,
                entry_policy: None,
            },
            approved_approval_digest: release.approval_digest,
            approved_catalog_generation: release.catalog_generation,
            approved_entry_digest: [0x88; 32],
        };
        let packed = pack_body_limits_f32(&limits, 4).unwrap();
        let table = PolicyPrepTable::new(
            vec![
                PolicyPrepEntry {
                    policy_id: "fall_protection".into(),
                    policy_idx: 0,
                    sorted_channels: ValidatedSkillChannels::default(),
                    state_factory: None,
                },
                PolicyPrepEntry {
                    policy_id: "walk".into(),
                    policy_idx: 1,
                    sorted_channels: ValidatedSkillChannels::default(),
                    state_factory: Some(Arc::new(|| Box::new(DummyState))),
                },
            ],
            CONTROL_PERIOD_NS,
            active_mask,
            packed,
        );
        let kernel = RobotKernel::new(
            KernelIdentity {
                boot_id: 0xAA,
                hal_boot_id: 0xBB,
                active_release: release,
                connection_epoch: 1,
                hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU,
                joint_names: joints,
                topology_sha256: [0x33; 32],
                calibration_sha256: [0x44; 32],
                resolved_limits_sha256: [0x55; 32],
                body_limits_rad: limits,
            },
            KernelPolicyCatalog {
                registered: vec![reg_reflex, reg_walk],
                worker_slots: vec![
                    Arc::new(SyntheticReflexSlot {
                        history_len,
                        frame_dim,
                        axis_count,
                        target_val: 0.2,
                        last_snapshot: None,
                    }),
                    Arc::new(SyntheticWalkSlot {
                        snapshot_words: 8,
                        action_words: 4,
                    }),
                ],
                safety_reflex: Some(preloaded),
            },
            timing,
        )
        .unwrap();
        (kernel, table)
    }

    // (a) Explicit Stop and Deadman expiry BOTH disarm upright reflex identically (`ARCH-RC-02`).
    for via_deadman in [false, true] {
        let (mut kernel, table) = make_walk_with_reflex_kernel();
        let mut hal = HalRtChannel::new(CaptureTransport::default());
        let mut now = monotonic_ns();
        kernel.observe_device_state_rt(&make_device(1, now, 0.02, 0x0F, false));
        let req = ControlRequest::StartPolicy {
            intent: make_body_intent(&kernel),
            spec: PolicyLaunchSpec {
                policy_id: "walk".into(),
                entry_digest: [0x88; 32],
                initial_input: None,
                deadman_ttl_ms: if via_deadman { Some(100) } else { None },
                arm_safety_reflex: true,
            },
        }
        .fenced(kernel.authority_epoch());
        assert!(matches!(
            kernel.handle_control_request(req, &table, now, &mut hal),
            ControlResponse::Accepted { .. }
        ));
        for i in 0..3u64 {
            now += CONTROL_PERIOD_NS;
            kernel.tick_rt(&make_device(2 + i, now, 0.02, 0x0F, false), now, &mut hal);
        }
        assert!(kernel.is_fall_reflex_armed());

        if via_deadman {
            // Advance past 100 ms deadman TTL -> deadman transitions to Stopping & disarms reflex!
            now += 200_000_000;
            kernel.tick_rt(&make_device(10, now, 0.02, 0x0F, false), now, &mut hal);
        } else {
            assert!(matches!(
                kernel.handle_control_request(
                    ControlRequest::Stop {
                        expected_generation: Some(kernel.generation()),
                    }
                    .fenced(kernel.authority_epoch()),
                    &table,
                    now,
                    &mut hal,
                ),
                ControlResponse::Accepted { .. }
            ));
        }
        assert_eq!(kernel.phase(), MotionPhase::Stopping);
        assert!(
            !kernel.is_fall_reflex_armed(),
            "via_deadman={via_deadman}: controlled stop must uniformly disarm upright reflex"
        );
        // Subsequent tilt while Stopping must NOT trigger fall reflex!
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(11, now, 0.55, 0x0F, false), now, &mut hal);
        assert!(!kernel.is_fall_reflex_active());
    }

    // (b) `TakeAuthorityAndExit` (both Stop & Release) MUST preserve mid-fall brace lockout
    //     (`ARCH-X-01`) without mutating authority_epoch!
    let (mut kernel, table) = make_walk_with_reflex_kernel();
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();
    kernel.observe_device_state_rt(&make_device(1, now, 0.02, 0x0F, false));
    assert!(matches!(
        start_policy(&mut kernel, &table, &mut hal, now, "walk", [0x88; 32], true),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(&make_device(2 + i, now, 0.02, 0x0F, false), now, &mut hal);
    }
    now += CONTROL_PERIOD_NS;
    kernel.tick_rt(&make_device(6, now, 0.55, 0x0F, false), now, &mut hal);
    assert!(kernel.is_fall_reflex_active());
    let ep_brace = kernel.authority_epoch();
    for action in [ExitAction::Stop, ExitAction::Release] {
        let resp = kernel.handle_control_request(
            ControlRequest::TakeAuthorityAndExit {
                expected_boot_id: kernel.boot_id(),
                action,
                expected_generation: None,
            },
            &table,
            now,
            &mut hal,
        );
        assert!(matches!(
            resp,
            ControlResponse::Rejected {
                code: ControlErrorCode::SafetyInhibited,
                ..
            }
        ));
        assert_eq!(kernel.authority_epoch(), ep_brace);
        assert!(kernel.is_fall_reflex_active());
    }
}

#[test]
fn rc2_fall_reflex_takeover_revokes_pending_and_aborts_inflight_gimbal_oneshot() {
    use onboard_hardware_sdk::hal_rt::GimbalCmdOutcome;

    // Subcase A: Pending `OneShotPendingSend` (`Home` queued while gimbal is `Stopped`) MUST be
    // revoked on fall-reflex trigger so it is NEVER spontaneously emitted during or after recovery!
    let (mut kernel, table) = build_synthetic_kernel(4);
    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();
    let mut stopped_upright = make_device(1, now, 0.02, 0x0F, false);
    stopped_upright.gimbal.run_state = GimbalRunState::Stopped;
    stopped_upright.gimbal.stop_confirmed = true;
    kernel.observe_device_state_rt(&stopped_upright);

    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        let mut dev = make_device(2 + i, now, 0.02, 0x0F, false);
        dev.gimbal.run_state = GimbalRunState::Stopped;
        dev.gimbal.stop_confirmed = true;
        kernel.tick_rt(&dev, now, &mut hal);
    }
    assert!(kernel.is_fall_reflex_armed());

    // Queue a one-shot Home (enters `OneShotPendingSend` without having run a tick yet).
    let g_gen_before = kernel.gimbal_generation();
    let home_req = fence_if_needed(
        &kernel,
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen_before,
            sequence: 1,
            cmd: GimbalCommandKind::Home,
            target_rad: [0.0; 3],
        }),
    );
    assert_eq!(
        kernel.handle_control_request(home_req, &table, now, &mut hal),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen_before
        }
    );

    // Fall triggers on the very next tick BEFORE `Home` was transmitted: RC-2 must bump gimbal
    // generation and clear `OneShotPendingSend -> Idle` so `Home` is NEVER sent during or after!
    hal.transport_mut().sent.clear();
    for step in 0..8u64 {
        now += CONTROL_PERIOD_NS;
        let mut dev = make_device(10 + step, now, 0.55, 0x0F, false);
        dev.gimbal.run_state = GimbalRunState::Stopped;
        dev.gimbal.stop_confirmed = true;
        kernel.tick_rt(&dev, now, &mut hal);
    }
    assert!(!kernel.is_fall_reflex_active());
    assert_eq!(
        kernel.termination_reason(),
        TerminationReason::FallProtected
    );
    assert!(kernel.gimbal_generation() > g_gen_before);
    let sent_gimbal_cmds: Vec<GimbalCmdKind> = hal
        .transport_mut()
        .sent
        .iter()
        .filter_map(|f| match f {
            HalRtFrame::GimbalFrame(gf) => Some(gf.cmd),
            _ => None,
        })
        .collect();
    assert!(
        !sent_gimbal_cmds.contains(&GimbalCmdKind::Home)
            && !sent_gimbal_cmds.contains(&GimbalCmdKind::Calibrate),
        "stale queued Home/Calibrate must NEVER transmit during or after fall-reflex recovery: {sent_gimbal_cmds:?}"
    );

    // Subcase B: In-flight `OneShotAwaitingAck` (`Home` already sent; gimbal is physically Homing,
    // `!is_running()`): fall-reflex trigger MUST call `latch_gimbal_abort_rt()` and emit `Stop`!
    let (mut kernel_b, table_b) = build_synthetic_kernel(4);
    let mut hal_b = HalRtChannel::new(CaptureTransport::default());
    let mut now_b = monotonic_ns();
    let mut d0_b = make_device(1, now_b, 0.02, 0x0F, false);
    d0_b.gimbal.run_state = GimbalRunState::Stopped;
    d0_b.gimbal.stop_confirmed = true;
    kernel_b.observe_device_state_rt(&d0_b);
    assert!(matches!(
        start_policy(
            &mut kernel_b,
            &table_b,
            &mut hal_b,
            now_b,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now_b += CONTROL_PERIOD_NS;
        let mut dev = make_device(2 + i, now_b, 0.02, 0x0F, false);
        dev.gimbal.run_state = GimbalRunState::Stopped;
        dev.gimbal.stop_confirmed = true;
        kernel_b.tick_rt(&dev, now_b, &mut hal_b);
    }
    assert!(kernel_b.is_fall_reflex_armed());

    let g_gen_b0 = kernel_b.gimbal_generation();
    let home_req_b = fence_if_needed(
        &kernel_b,
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel_b.boot_id(),
            expected_gimbal_generation: g_gen_b0,
            sequence: 1,
            cmd: GimbalCommandKind::Home,
            target_rad: [0.0; 3],
        }),
    );
    assert_eq!(
        kernel_b.handle_control_request(home_req_b, &table_b, now_b, &mut hal_b),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen_b0
        }
    );
    // Tick 5 transmits Home -> kernel enters `OneShotAwaitingAck { sent_slot: 5 }`.
    now_b += CONTROL_PERIOD_NS;
    let mut dev_send = make_device(5, now_b, 0.02, 0x0F, false);
    dev_send.gimbal.run_state = GimbalRunState::Stopped;
    dev_send.gimbal.stop_confirmed = true;
    kernel_b.tick_rt(&dev_send, now_b, &mut hal_b);
    assert!(hal_b.transport_mut().sent.iter().any(|f| matches!(
        f,
        HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Home
    )));
    hal_b.transport_mut().sent.clear();

    // Tick 6: gimbal is physically Homing (`!is_running()`) AND robot falls -> RC-2 latches abort
    // and emits `GimbalCmdKind::Stop` immediately!
    now_b += CONTROL_PERIOD_NS;
    let mut dev_homing_fall = make_device(6, now_b, 0.55, 0x0F, false);
    dev_homing_fall.gimbal.run_state = GimbalRunState::Homing;
    dev_homing_fall.gimbal.stop_confirmed = false;
    dev_homing_fall.gimbal.cmd_slot = 5;
    dev_homing_fall.gimbal.cmd_outcome = GimbalCmdOutcome::Pending;
    kernel_b.tick_rt(&dev_homing_fall, now_b, &mut hal_b);
    assert!(kernel_b.is_fall_reflex_active());
    assert!(kernel_b.gimbal_generation() > g_gen_b0);
    assert!(
        hal_b.transport_mut().sent.iter().any(|f| matches!(
            f,
            HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Stop
        )),
        "in-flight Homing must be aborted with GimbalCmdKind::Stop on fall-reflex takeover"
    );
}

#[test]
fn a2_p1_8_open_loop_pwm_pitch_command_only_reflex_move_and_fail_closed_invalid() {
    // Build a reflex that controls body[0..4] + gimbal Yaw(0) & Roll(2), leaving Pitch(1)
    // uncontrolled — matching open-loop command-only pitch where `valid_mask = 0x05` (bit 1 clear),
    // `uncertainty_rad[1] > 0.0`, and `commanded_rad[1]` holds the last commanded angle.
    let spec = synthetic_spec(6);
    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits: Vec<[f64; 2]> = vec![[-1.0, 1.0]; 4];
    let axis_count = 6; // 4 body + Yaw(0) + Roll(2)
    let history_len = 4;
    let frame_layout = ReflexFrameLayout::new(axis_count, true).unwrap();
    let frame_dim = frame_layout.frame_dim;
    let mut axes = Vec::with_capacity(axis_count);
    for i in 0..4 {
        axes.push(BoundReflexAxis {
            target: ReflexAxisTarget::Body(i),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.9,
            target_hi: 0.9,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        });
    }
    axes.push(BoundReflexAxis {
        target: ReflexAxisTarget::Gimbal(0), // Yaw
        sensor_center: 0.0,
        sensor_inv_scale: 1.0,
        target_lo: -0.5,
        target_hi: 0.5,
        vel_unmeasured: false,
        stand_ref_rad: None,
    });
    axes.push(BoundReflexAxis {
        target: ReflexAxisTarget::Gimbal(2), // Roll
        sensor_center: 0.0,
        sensor_inv_scale: 1.0,
        target_lo: -0.4,
        target_hi: 0.4,
        vel_unmeasured: false,
        stand_ref_rad: None,
    });
    let preloaded = PreloadedSafetyReflex {
        spec,
        layout: ReflexLayout {
            history_len,
            frame_dim,
            axis_count,
            frame_layout,
            period_ns: CONTROL_PERIOD_NS,
            gyro_scale_rad_s: 2.0,
            velocity_scale_rad_s: 4.0,
            has_remaining_slot: true,
        },
        bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
        active_mask: topology_body_mask(4),
        present_gimbal_mask: VALID_GIMBAL_AXIS_MASK,
        kp_scale: 1.0,
        kd_scale: 0.0,
        slot_id: PolicySlotId(0),
    };
    let release = ActiveRelease {
        revision: 1,
        platform_digest: [0x11; 32],
        approval_digest: [0x22; 32],
        catalog_digest: [0x66; 32],
        catalog_generation: 1,
    };
    let packed = pack_body_limits_f32(&limits, 4).unwrap();
    let table = PolicyPrepTable::new(
        vec![PolicyPrepEntry {
            policy_id: "fall_protection".to_owned(),
            policy_idx: 0,
            sorted_channels: ValidatedSkillChannels::default(),
            state_factory: None,
        }],
        CONTROL_PERIOD_NS,
        topology_body_mask(4),
        packed,
    );
    let reg = RegisteredPolicy {
        policy_id: "fall_protection".to_owned(),
        slot_id: PolicySlotId(0),
        snapshot_words: history_len * frame_dim,
        action_words: axis_count,
        active_mask: topology_body_mask(4),
        default_kp_scale: 1.0,
        default_kd_scale: 0.0,
        kind: RegisteredPolicyKind::SafetyReflex {
            stop_plan: StopPlan::CancelOnly,
            stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
            entry_gate: None,
        },
        approved_approval_digest: release.approval_digest,
        approved_catalog_generation: release.catalog_generation,
        approved_entry_digest: [0x77; 32],
    };
    let mut kernel = RobotKernel::new(
        KernelIdentity {
            boot_id: 0xAA,
            hal_boot_id: 0xBB,
            active_release: release,
            connection_epoch: 1,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_GIMBAL | HAL_CAP_IMU,
            joint_names: joints,
            topology_sha256: [0x33; 32],
            calibration_sha256: [0x44; 32],
            resolved_limits_sha256: [0x55; 32],
            body_limits_rad: limits,
        },
        KernelPolicyCatalog {
            registered: vec![reg],
            worker_slots: vec![Arc::new(SyntheticReflexSlot {
                history_len,
                frame_dim,
                axis_count,
                target_val: 0.25,
                last_snapshot: None,
            })],
            safety_reflex: Some(preloaded),
        },
        KernelTimingConfig::default(),
    )
    .unwrap();

    let mut hal = HalRtChannel::new(CaptureTransport::default());
    let mut now = monotonic_ns();
    let make_cmd_only_pitch_dev = |slot: u64, t_ns: u64, tilt: f32, pitch_unc: f32| {
        let mut dev = make_device(slot, t_ns, tilt, 0x0F, false);
        dev.gimbal.valid_mask = 0x05; // Yaw(0) + Roll(2) measured; Pitch(1) open-loop command-only
        dev.gimbal.calibrated_mask = 0x07;
        dev.gimbal.position_rad = [0.1, f32::NAN, -0.1];
        dev.gimbal.commanded_rad = [0.1, -0.18, -0.1];
        dev.gimbal.uncertainty_rad = [0.0, pitch_unc, 0.0];
        dev
    };

    kernel.observe_device_state_rt(&make_cmd_only_pitch_dev(1, now, 0.02, 0.087_266_46));
    assert!(matches!(
        start_policy(
            &mut kernel,
            &table,
            &mut hal,
            now,
            "fall_protection",
            [0x77; 32],
            false
        ),
        ControlResponse::Accepted { .. }
    ));
    for i in 0..3u64 {
        now += CONTROL_PERIOD_NS;
        kernel.tick_rt(
            &make_cmd_only_pitch_dev(2 + i, now, 0.02, 0.087_266_46),
            now,
            &mut hal,
        );
    }
    assert!(kernel.is_fall_reflex_armed());
    hal.transport_mut().sent.clear();

    // Tick 5: Fall triggers with open-loop command-only pitch (`valid_mask = 0x05`,
    // `uncertainty_rad[1] > 0`, finite `commanded_rad[1] = -0.18`). Reflex MUST emit
    // `GimbalCmdKind::Move` driving Yaw=0.25, Roll=0.25, and holding Pitch at -0.18!
    now += CONTROL_PERIOD_NS;
    let out_cmd_only = kernel.tick_rt(
        &make_cmd_only_pitch_dev(5, now, 0.55, 0.087_266_46),
        now,
        &mut hal,
    );
    assert!(out_cmd_only.body_frame_sent && out_cmd_only.gimbal_frame_sent);
    let move_targets = hal
        .transport_mut()
        .sent
        .iter()
        .find_map(|f| match f {
            HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move => Some(gf.target_rad),
            _ => None,
        })
        .expect("open-loop command-only pitch must allow fall-reflex GimbalCmdKind::Move");
    assert!((move_targets[0] - 0.25).abs() < 1e-6);
    assert!(
        (move_targets[1] - (-0.18)).abs() < 1e-6,
        "uncontrolled command-only pitch must latch commanded_rad[1]=-0.18, got {}",
        move_targets[1]
    );
    assert!((move_targets[2] - 0.25).abs() < 1e-6);

    // Tick 6: If Pitch becomes genuinely invalid (`valid_mask` bit 1 clear AND `uncertainty_rad[1] == 0.0`),
    // reflex gimbal override MUST still be suppressed fail-closed!
    hal.transport_mut().sent.clear();
    now += CONTROL_PERIOD_NS;
    let out_invalid = kernel.tick_rt(&make_cmd_only_pitch_dev(6, now, 0.55, 0.0), now, &mut hal);
    assert!(out_invalid.body_frame_sent);
    assert!(
        !hal.transport_mut().sent.iter().any(|f| matches!(
            f,
            HalRtFrame::GimbalFrame(gf) if gf.cmd == GimbalCmdKind::Move
        )),
        "genuinely invalid non-command-only pitch must remain fail-closed (no GimbalCmdKind::Move)"
    );
}
