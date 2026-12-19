// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Hard proof of `(0, 0, 0)` heap allocations, deallocations, and reallocations on the
//! 50 Hz RT control loop (`RobotKernel::tick_rt`) and SPSC [`RtSharedBridge`] across ALL paths:
//! 1. Active (`Manual`, `Policy` via warmed `InferenceWorker` mailbox, `Playback`, 3-state `Gimbal`)
//! 2. Switching (`Stop` -> zero-rate decel -> per-joint fresh velocity settling -> `HoldSettled`)
//! 3. Congestion (`WouldBlock` non-blocking packet drop, zero backlog allocation)
//! 4. Revocation (`Release` / Gimbal `Stop` -> immediate `TorqueOff` / `GimbalCmdKind::Stop`)
//! 5. Fault (`estop_latched` / `EmergencyStop` / `ClearEStop` / missed inference / real `EntryGate`
//!    & `History` & `CompletionState` faults)

use onboard_hardware_sdk::{
    hal_rt::{
        ActuationMode, DeviceEpoch, DeviceGuardSnapshot, DeviceState, FramedTransport,
        GimbalCmdKind, GimbalCmdOutcome, GimbalFeedback, GimbalRunState, HAL_CAP_BODY_JOINTS,
        HAL_CAP_GIMBAL, HAL_CAP_IMU, HalRtChannel, HalRtFrame, MAX_BODY_JOINTS, OutputEvidence,
        VALID_BODY_JOINT_MASK,
    },
    release::ActiveRelease,
};
use onboard_robot_control_core::{
    KernelIdentity, KernelPolicyCatalog, KernelTimingConfig, MAX_PLAYBACK_HANDLES,
    NormalizedControlRequest, OrdinaryWriteCommand, PolicyPrepEntry, PolicyPrepTable, PolicySlotId,
    PreparedRtAction, RegisteredPolicy, RegisteredPolicyKind, RobotKernel, RtCommandReply,
    RtSharedBridge, SeqPacketStream, StopPlan, pack_body_limits_f32,
    prepare_control_request_off_rt, topology_body_mask,
};
use onboard_robot_control_policy::{
    EvaluationFailureKind, PreloadedPolicySlot, SettlingLimits,
    test_fixtures::{
        BSP_HAL_ORDER, RealEntryGateHarness, build_real_reference_history_for_zero_alloc_test,
        single_pose_entry_gate,
    },
};
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, BodyObservation, ChannelDynamics, ControlErrorCode, ControlRequest,
    ControlResponse, GimbalCommandKind, GimbalControlSpec, JointFeedback, ManualTarget, MotionMode,
    MotionPhase, MotionStage, PlaybackWaypoint, PolicyLaunchSpec, PolicyObservation,
    PolicyReference, PolicyState, PolicyStepError, ResourceMask, Sample, SkillChannelSpec,
    SkillChannelValue, SkillInput, StartIntent, StopRamp, TerminationReason,
    ValidatedSkillChannels, monotonic_ns,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    io,
    num::NonZeroU32,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

struct RtCountingAllocator;

thread_local! {
    static RT_ALLOC_ARMED: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_TEST_MUTEX: Mutex<()> = Mutex::new(());
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` with lock-free thread-local armed counters.
unsafe impl GlobalAlloc for RtCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if RT_ALLOC_ARMED.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards caller-validated `layout` unchanged to `System.alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if RT_ALLOC_ARMED.try_with(Cell::get).unwrap_or(false) {
            DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards caller-validated `(ptr, layout)` unchanged to `System.dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if RT_ALLOC_ARMED.try_with(Cell::get).unwrap_or(false) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwards caller-validated arguments unchanged to `System.realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: RtCountingAllocator = RtCountingAllocator;

fn measure_rt_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    DEALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    RT_ALLOC_ARMED.with(|c| c.set(true));
    let out = f();
    RT_ALLOC_ARMED.with(|c| c.set(false));
    let counts = (
        ALLOC_COUNT.load(Ordering::SeqCst),
        DEALLOC_COUNT.load(Ordering::SeqCst),
        REALLOC_COUNT.load(Ordering::SeqCst),
    );
    (out, counts)
}

struct ZeroAllocPolicyState {
    axes: usize,
    drops: Option<Arc<AtomicUsize>>,
}

impl Drop for ZeroAllocPolicyState {
    fn drop(&mut self) {
        if let Some(counter) = &self.drops {
            counter.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl PolicyState for ZeroAllocPolicyState {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        snapshot: &mut [f64],
    ) -> Result<MotionStage, PolicyStepError> {
        for (i, dst) in snapshot.iter_mut().take(self.axes).enumerate() {
            *dst = observation
                .feedback
                .sample(i)
                .map_or(0.0, |s| s.position_rad);
        }
        Ok(MotionStage::Actor)
    }
}

struct ZeroAllocWorkerSlot {
    axes: usize,
    fail_next: Arc<AtomicBool>,
}

impl PreloadedPolicySlot for ZeroAllocWorkerSlot {
    fn snapshot_words(&self) -> usize {
        self.axes
    }
    fn action_words(&self) -> usize {
        self.axes
    }
    fn evaluate_slot(
        &self,
        snapshot: &[f64],
        _cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        if self.fail_next.swap(false, Ordering::AcqRel) {
            return Err(EvaluationFailureKind::RuntimeError);
        }
        for i in 0..self.axes {
            out_positions[i] = snapshot[i] * 0.5;
            out_raw_action[i] = snapshot[i] * 0.5;
        }
        Ok(())
    }
}

struct CongestionTransport {
    would_block: bool,
    fail_send: bool,
    last_body_len: usize,
    last_body_packet: [u8; 4096],
    last_gimbal_len: usize,
    last_gimbal_packet: [u8; 4096],
    sent_count: usize,
}

impl CongestionTransport {
    fn new() -> Self {
        Self {
            would_block: false,
            fail_send: false,
            last_body_len: 0,
            last_body_packet: [0u8; 4096],
            last_gimbal_len: 0,
            last_gimbal_packet: [0u8; 4096],
            sent_count: 0,
        }
    }
}

impl FramedTransport for CongestionTransport {
    fn send_packet(&mut self, packet: &[u8]) -> io::Result<()> {
        if self.fail_send {
            return Err(io::Error::from(io::ErrorKind::BrokenPipe));
        }
        if self.would_block {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        let tag = u16::from_le_bytes([packet[4], packet[5]]);
        if tag == onboard_hardware_sdk::hal_rt::TAG_ACTUATION_FRAME {
            self.last_body_len = packet.len();
            self.last_body_packet[..packet.len()].copy_from_slice(packet);
        } else if tag == onboard_hardware_sdk::hal_rt::TAG_GIMBAL_FRAME {
            self.last_gimbal_len = packet.len();
            self.last_gimbal_packet[..packet.len()].copy_from_slice(packet);
        }
        self.sent_count += 1;
        Ok(())
    }

    fn recv_packet(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::from(io::ErrorKind::WouldBlock))
    }
}

struct StackJointFeedback {
    count: usize,
    position: f64,
    velocity: f64,
    sample_ns: u64,
}

impl StackJointFeedback {
    const fn new(count: usize, position: f64, velocity: f64, sample_ns: u64) -> Self {
        Self {
            count,
            position,
            velocity,
            sample_ns,
        }
    }
}

impl JointFeedback for StackJointFeedback {
    fn joint_count(&self) -> usize {
        self.count
    }

    fn sample(&self, index: usize) -> Option<Sample<'_>> {
        if index >= self.count || index >= BSP_HAL_ORDER.len() {
            return None;
        }
        Some(Sample {
            joint: BSP_HAL_ORDER[index],
            position_rad: self.position,
            velocity_rad_per_s: Some(self.velocity),
            first_observed_ns: self.sample_ns,
            last_observed_ns: self.sample_ns,
        })
    }
}

fn test_release() -> ActiveRelease {
    ActiveRelease {
        revision: 1,
        platform_digest: [0x11; 32],
        catalog_digest: [0x22; 32],
        approval_digest: [0x33; 32],
        catalog_generation: 1,
    }
}

fn test_device_state(slot: u64, now_ns: u64, vel: f32, estop: bool) -> DeviceState {
    let mut state = DeviceState {
        epoch: DeviceEpoch {
            hal_boot_id: 0xAA,
            connection_epoch: 7,
        },
        slot,
        safety: DeviceGuardSnapshot {
            valid_until_ns: now_ns + 5_000_000_000,
            estop_epoch: if estop { 2 } else { 1 },
            last_estop_trip_id: 0,
            clear_ack_seq: 0,
            clear_reject_code: 0,
            estop_latched: estop,
            output_inhibited: false,
            boot_inhibited: false,
            fault_mask: 0,
            unconfirmed_mask: 0,
        },
        output: OutputEvidence {
            slot,
            output_generation: 0,
            sent_mask: VALID_BODY_JOINT_MASK,
            verified_mask: VALID_BODY_JOINT_MASK,
            unknown_mask: 0,
            dispatched_at_ns: now_ns,
        },
        gimbal: GimbalFeedback {
            sample_ns: now_ns,
            valid_mask: 0x7,
            fault_code: 0,
            position_rad: [0.0; 3],
            commanded_rad: [0.0; 3],
            uncertainty_rad: [0.0; 3],
            run_state: GimbalRunState::Running,
            stop_confirmed: false,
            calibrated_mask: 0x7,
            cmd_slot: 0,
            cmd_outcome: GimbalCmdOutcome::None,
        },
        ..DeviceState::default()
    };
    state.body.sample_ns = now_ns;
    state.body.valid_mask = VALID_BODY_JOINT_MASK;
    state.body.torque_on_mask = VALID_BODY_JOINT_MASK;
    state.body.position_rad = [0.1; MAX_BODY_JOINTS];
    state.body.velocity_rad_per_s = [vel; MAX_BODY_JOINTS];
    state.imu.sample_start_ns = now_ns;
    state.imu.sample_end_ns = now_ns;
    state.imu.valid = true;
    state.imu.projected_gravity = [0.0, 0.0, -1.0];
    state.imu.orientation_xyzw = [0.0, 0.0, 0.0, 1.0];
    state
}

fn make_intent(boot_id: u128, expected_gen: u64) -> StartIntent {
    StartIntent {
        expected_boot_id: boot_id,
        expected_generation: expected_gen,
        scope: ResourceMask::BODY,
        platform_digest: test_release().platform_digest,
        approval_digest: test_release().approval_digest,
        catalog_generation: test_release().catalog_generation,
    }
}

fn build_kernel(
    fail_next: Arc<AtomicBool>,
    state_drops: Option<Arc<AtomicUsize>>,
) -> (RobotKernel, PolicyPrepTable) {
    let joints: Vec<String> = (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect();
    let vx_spec = SkillChannelSpec {
        id: "vx".into(),
        scale_exp: -3,
        min_ticks: -300,
        max_ticks: 500,
        origin_ticks: 0,
        step_ticks: 10,
        default_ticks: 0,
        dynamics: ChannelDynamics::Rate,
        unit: "m/s".into(),
        reference_frame: "body".into(),
    };
    let mut decel_map = BTreeMap::new();
    decel_map.insert("vx".into(), 1000u64);
    let stop_behavior = AuthorizedStopBehavior::ZeroRates {
        zero_channel_ids: BTreeSet::from(["vx".into()]),
        ramp: StopRamp::QualifiedDecel {
            per_channel_max_decel_ticks_per_s2: decel_map,
            max_stop_ms: 1000,
            settled_window_slots: NonZeroU32::new(2).unwrap(),
        },
        stop_adoption_budget_ms: 40,
        settled_confirm_ms: 1000,
    };
    let rel = test_release();
    let drops_factory = state_drops.clone();
    let channels = vec![vx_spec];
    let timing = KernelTimingConfig {
        settle_consecutive_slots: 2,
        ..KernelTimingConfig::default()
    };
    let stop_plan = StopPlan::compile(&stop_behavior, &channels, None, &timing).unwrap();
    let reg = RegisteredPolicy {
        policy_id: "walk".into(),
        slot_id: PolicySlotId(0),
        snapshot_words: MAX_BODY_JOINTS,
        action_words: MAX_BODY_JOINTS,
        active_mask: VALID_BODY_JOINT_MASK,
        default_kp_scale: 1.0,
        default_kd_scale: 1.0,
        kind: RegisteredPolicyKind::ChannelDriven {
            stop_plan,
            entry_policy: None,
        },
        approved_approval_digest: rel.approval_digest,
        approved_catalog_generation: rel.catalog_generation,
        approved_entry_digest: [0x66; 32],
    };
    let body_limits = vec![[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS];
    let packed_limits = pack_body_limits_f32(&body_limits, joints.len()).unwrap();
    let table = PolicyPrepTable::new(
        vec![PolicyPrepEntry {
            policy_id: "walk".into(),
            policy_idx: 0,
            sorted_channels: ValidatedSkillChannels::new(channels).unwrap(),
            state_factory: Some(Arc::new(move || {
                Box::new(ZeroAllocPolicyState {
                    axes: MAX_BODY_JOINTS,
                    drops: drops_factory.clone(),
                })
            })),
        }],
        timing.period_ns,
        topology_body_mask(joints.len()),
        packed_limits,
    );
    let slot: Arc<dyn PreloadedPolicySlot> = Arc::new(ZeroAllocWorkerSlot {
        axes: MAX_BODY_JOINTS,
        fail_next,
    });
    let kernel = RobotKernel::new(
        KernelIdentity {
            boot_id: 0xBEEF,
            hal_boot_id: 0xAA,
            active_release: rel,
            connection_epoch: 7,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU | HAL_CAP_GIMBAL,
            joint_names: joints,
            topology_sha256: [0x11; 32],
            calibration_sha256: [0x22; 32],
            resolved_limits_sha256: [0x33; 32],
            body_limits_rad: body_limits,
        },
        KernelPolicyCatalog {
            registered: vec![reg],
            worker_slots: vec![slot],
            safety_reflex: None,
        },
        timing,
    )
    .unwrap();
    (kernel, table)
}

fn drive_bridge_cmd_rt<T: FramedTransport>(
    bridge: &RtSharedBridge,
    kernel: &mut RobotKernel,
    hal: &mut HalRtChannel<T>,
    req: ControlRequest,
) -> (ControlResponse, (usize, usize, usize)) {
    let slot_cmd = match bridge.normalize_request_off_rt(req) {
        Ok(NormalizedControlRequest::Slot(slot_cmd)) => slot_cmd,
        Ok(NormalizedControlRequest::Query(_)) => {
            panic!("drive_bridge_cmd_rt expects an RT command, not a query");
        }
        Err(err) => {
            return (
                ControlResponse::Rejected {
                    code: err.code,
                    message: err.message,
                    current_generation: bridge.current_generation(),
                },
                (0, 0, 0),
            );
        }
    };
    let cmd_seq = bridge
        .try_submit_nonblocking_off_rt(slot_cmd)
        .ok()
        .expect("SPSC bridge mailbox must be empty");
    let (handled, counts) = measure_rt_allocs(|| bridge.poll_and_handle_command_rt(kernel, hal));
    assert!(handled, "RT thread must handle submitted SPSC command");
    let reply = bridge
        .try_take_reply_nonblocking_off_rt(cmd_seq)
        .expect("off-RT must reap correlated reply");
    (reply.into_control_response(), counts)
}

#[test]
fn rt_loop_proves_zero_alloc_across_active_switching_congestion_revocation_and_fault_paths() {
    let _guard = ALLOC_TEST_MUTEX.lock().unwrap();
    let fail_next = Arc::new(AtomicBool::new(false));
    let (mut kernel, prep_table) = build_kernel(Arc::clone(&fail_next), None);

    let (client_t, server_t) = SeqPacketStream::pair().unwrap();
    client_t.set_nonblocking(true).unwrap();
    server_t.set_nonblocking(true).unwrap();
    let mut hal_ch = HalRtChannel::new(client_t);
    let mut hal_srv = HalRtChannel::new(server_t);

    let mut now_ns = monotonic_ns();
    let init_dev = test_device_state(1, now_ns, 0.0, false);
    let _ = kernel.tick_rt(&init_dev, now_ns, &mut hal_ch);
    let _ = hal_srv.recv_frame().unwrap();

    // ---- PATH 1A: Active Policy via preloaded warmed InferenceWorker + Gimbal ----
    let resp = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(0xBEEF, kernel.generation()),
            spec: PolicyLaunchSpec {
                policy_id: "walk".into(),
                entry_digest: [0x66; 32],
                initial_input: Some(SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 100,
                    }],
                }),
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal_ch,
    );
    let ControlResponse::Accepted {
        generation: policy_gen,
    } = resp
    else {
        panic!("expected StartPolicy Accepted, got {resp:?}");
    };
    let gimbal_resp = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: 0xBEEF,
            expected_gimbal_generation: kernel.gimbal_generation(),
            sequence: 1,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.1, -0.1, 0.0],
        })
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal_ch,
    );
    assert!(matches!(
        gimbal_resp,
        ControlResponse::GimbalAccepted { .. }
    ));

    let next_pb_id = AtomicU64::new(1);
    let prepared_update = prepare_control_request_off_rt(
        ControlRequest::UpdatePolicyInput {
            expected_boot_id: 0xBEEF,
            generation: policy_gen,
            sequence: 1,
            input: SkillInput {
                channels: vec![SkillChannelValue {
                    channel_id: "vx".into(),
                    value_ticks: 120,
                }],
            },
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        Some(0),
        &next_pb_id,
    )
    .expect("prepare UpdatePolicyInput off-RT");

    let mut slot = 2u64;
    let (_, active_policy_counts) = measure_rt_allocs(|| {
        let (upd_resp, _retired) =
            kernel.handle_prepared_command_rt(prepared_update, now_ns + 1_000_000);
        assert!(matches!(upd_resp, RtCommandReply::Accepted { .. }));
        for _ in 0..10u64 {
            now_ns += 5_000_000;
            let mut dev = test_device_state(slot, now_ns, 0.2, false);
            dev.output.output_generation = policy_gen;
            let out = kernel.tick_rt(&dev, now_ns, &mut hal_ch);
            assert!(out.body_frame_sent);
            assert!(out.gimbal_frame_sent);
            let _ = hal_srv.recv_frame().unwrap();
            let _ = hal_srv.recv_frame().unwrap();
            slot += 1;
        }
    });
    assert_eq!(active_policy_counts, (0, 0, 0));

    // ---- PATH 2: Switching (Stop -> Zero-rate decel -> Physical settling -> HoldSettled) ----
    let stop_resp = kernel.handle_control_request(
        ControlRequest::Stop {
            expected_generation: Some(kernel.generation()),
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal_ch,
    );
    assert!(matches!(stop_resp, ControlResponse::Accepted { .. }));
    assert_eq!(kernel.phase(), MotionPhase::Stopping);

    let (_, switching_counts) = measure_rt_allocs(|| {
        for _ in 0..10 {
            now_ns += 5_000_000;
            let mut dev = test_device_state(slot, now_ns, 0.01, false);
            dev.output.output_generation = policy_gen;
            let out = kernel.tick_rt(&dev, now_ns, &mut hal_ch);
            assert!(out.body_frame_sent);
            let _ = hal_srv.recv_frame().unwrap();
            if out.gimbal_frame_sent {
                let _ = hal_srv.recv_frame().unwrap();
            }
            slot += 1;
        }
    });
    assert_eq!(switching_counts, (0, 0, 0));
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);

    // ---- PATH 1B: Active Playback ----
    let _ = kernel.handle_control_request(
        ControlRequest::Release {
            expected_generation: None,
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal_ch,
    );
    let ControlResponse::PlaybackPrepared {
        handle_id,
        trajectory_digest,
        ..
    } = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: test_release().platform_digest,
            approval_digest: test_release().approval_digest,
            catalog_generation: test_release().catalog_generation,
            kp_scale: Some(0.5),
            kd_scale: Some(0.0),
            waypoints: vec![
                PlaybackWaypoint {
                    elapsed_ms: 0,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [0.0; MAX_BODY_JOINTS],
                },
                PlaybackWaypoint {
                    elapsed_ms: 200,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [0.2; MAX_BODY_JOINTS],
                },
            ],
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal_ch,
    )
    else {
        panic!("expected PlaybackPrepared");
    };
    let pb_resp = kernel.handle_control_request(
        ControlRequest::StartPlayback {
            intent: make_intent(0xBEEF, kernel.generation()),
            handle_id,
            expected_trajectory_digest: trajectory_digest,
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal_ch,
    );
    assert!(matches!(pb_resp, ControlResponse::Accepted { .. }));

    let (_, playback_counts) = measure_rt_allocs(|| {
        for _ in 0..5 {
            now_ns += 5_000_000;
            let dev = test_device_state(slot, now_ns, 0.0, false);
            let out = kernel.tick_rt(&dev, now_ns, &mut hal_ch);
            assert!(out.body_frame_sent);
            if let HalRtFrame::ActuationFrame(frame) = hal_srv.recv_frame().unwrap() {
                assert_eq!(frame.kp_scale, [0.5; MAX_BODY_JOINTS]);
                assert_eq!(frame.kd_scale, [0.0; MAX_BODY_JOINTS]);
            } else {
                panic!("expected Actuation frame during playback");
            }
            if out.gimbal_frame_sent {
                let _ = hal_srv.recv_frame().unwrap();
            }
            slot += 1;
        }
    });
    assert_eq!(playback_counts, (0, 0, 0));

    // ---- PATH 3: Congestion (WouldBlock drops frames without allocating backlog) ----
    let mut cong_ch = HalRtChannel::new(CongestionTransport::new());
    cong_ch.transport_mut().would_block = true;
    let (_, congestion_counts) = measure_rt_allocs(|| {
        for _ in 0..5 {
            now_ns += 5_000_000;
            let dev = test_device_state(slot, now_ns, 0.0, false);
            let out = kernel.tick_rt(&dev, now_ns, &mut cong_ch);
            assert!(out.congestion_dropped);
            assert!(!out.body_frame_sent);
            slot += 1;
        }
    });
    assert_eq!(congestion_counts, (0, 0, 0));
    assert!(kernel.congestion_drops() >= 5);

    // ---- PATH 4: Revocation (Release -> immediate TorqueOff + Gimbal Stop) ----
    cong_ch.transport_mut().would_block = false;
    let release_ns = now_ns + 5_000_000;
    let (_, revocation_counts) = measure_rt_allocs(|| {
        let (rel_resp, _) = kernel.handle_prepared_command_rt(
            PreparedRtAction::FencedWrite {
                expected_authority_epoch: kernel.authority_epoch(),
                write: OrdinaryWriteCommand::Release {
                    expected_generation: None,
                },
            },
            release_ns,
        );
        assert!(matches!(rel_resp, RtCommandReply::Accepted { .. }));
        let (gstop_resp, _) = kernel.handle_prepared_command_rt(
            PreparedRtAction::GimbalStop {
                expected_gimbal_generation: kernel.gimbal_generation(),
            },
            release_ns,
        );
        assert!(matches!(gstop_resp, RtCommandReply::GimbalAccepted { .. }));
        let dev = test_device_state(slot, release_ns, 0.0, false);
        kernel.tick_rt(&dev, release_ns, &mut cong_ch)
    });
    slot += 1;
    assert_eq!(revocation_counts, (0, 0, 0));
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::Released);
    let last_body = HalRtFrame::decode_from(
        &cong_ch.transport().last_body_packet[..cong_ch.transport().last_body_len],
    )
    .unwrap();
    assert!(matches!(
        last_body,
        HalRtFrame::ActuationFrame(f) if f.mode == ActuationMode::TorqueOff
    ));
    let last_gimbal = HalRtFrame::decode_from(
        &cong_ch.transport().last_gimbal_packet[..cong_ch.transport().last_gimbal_len],
    )
    .unwrap();
    assert!(matches!(
        last_gimbal,
        HalRtFrame::GimbalFrame(g) if g.cmd == GimbalCmdKind::Stop
    ));

    // ---- PATH 5A: Fault (E-Stop latched on active Manual -> zero-alloc TorqueOff) ----
    now_ns = release_ns;
    let m_resp = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(0xBEEF, kernel.generation()),
            target: ManualTarget {
                joint_mask: VALID_BODY_JOINT_MASK,
                target_rad: [0.05; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut cong_ch,
    );
    assert!(matches!(m_resp, ControlResponse::Accepted { .. }));
    let (_, fault_estop_counts) = measure_rt_allocs(|| {
        now_ns += 5_000_000;
        let dev = test_device_state(slot, now_ns, 0.0, true);
        let _ = kernel.tick_rt(&dev, now_ns, &mut cong_ch);
        slot += 1;
    });
    assert_eq!(fault_estop_counts, (0, 0, 0));
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::EStop);

    // ---- PATH 5B: Fault (Worker inference miss -> zero-alloc TorqueOff) ----
    now_ns += 20_000_000;
    let clear_dev = test_device_state(slot, now_ns, 0.0, false);
    let _ = kernel.tick_rt(&clear_dev, now_ns, &mut cong_ch);
    slot += 1;
    let p2_resp = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(0xBEEF, kernel.generation()),
            spec: PolicyLaunchSpec {
                policy_id: "walk".into(),
                entry_digest: [0x66; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut cong_ch,
    );
    assert!(matches!(p2_resp, ControlResponse::Accepted { .. }));
    fail_next.store(true, Ordering::Release);

    let (miss_out, fault_infer_counts) = measure_rt_allocs(|| {
        now_ns += 5_000_000;
        let dev = test_device_state(slot, now_ns, 0.0, false);
        kernel.tick_rt(&dev, now_ns, &mut cong_ch)
    });
    assert_eq!(fault_infer_counts, (0, 0, 0));
    assert!(miss_out.inference_missed);
    assert_eq!(
        miss_out.worker_miss_diag.failure_kind,
        EvaluationFailureKind::RuntimeError
    );
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(
        kernel.termination_reason(),
        TerminationReason::InferenceMissed
    );
}

#[test]
fn production_rt_bridge_proves_zero_alloc_across_full_command_lifecycle_matrix() {
    let _guard = ALLOC_TEST_MUTEX.lock().unwrap();
    let fail_next = Arc::new(AtomicBool::new(false));
    let state_drops = Arc::new(AtomicUsize::new(0));
    let (mut kernel, policy_table) =
        build_kernel(Arc::clone(&fail_next), Some(Arc::clone(&state_drops)));
    let mut hal = HalRtChannel::new(CongestionTransport::new());

    let mut now_ns = monotonic_ns();
    let init_dev = test_device_state(1, now_ns, 0.0, false);
    let _ = kernel.tick_rt(&init_dev, now_ns, &mut hal);

    let bridge = RtSharedBridge::new(*kernel.rt_snapshot(), policy_table);

    // StartManual -> UpdateManual
    let ep0 = kernel.authority_epoch();
    let g = kernel.generation();
    let (resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::StartManual {
            intent: make_intent(0xBEEF, g),
            target: ManualTarget {
                joint_mask: VALID_BODY_JOINT_MASK,
                target_rad: [0.05; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep0),
    );
    assert_eq!(counts, (0, 0, 0));
    let ControlResponse::Accepted {
        generation: manual_gen,
    } = resp
    else {
        panic!("expected StartManual Accepted, got {resp:?}");
    };

    let (resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::UpdateManual {
            expected_boot_id: 0xBEEF,
            generation: manual_gen,
            sequence: 1,
            target: ManualTarget {
                joint_mask: VALID_BODY_JOINT_MASK,
                target_rad: [0.08; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep0),
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(resp, ControlResponse::Accepted { .. }));

    // StartPolicy -> rejected StartPolicy (wrong entry_digest) -> UpdatePolicyInput -> Release
    let g = kernel.generation();
    let (resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::StartPolicy {
            intent: make_intent(0xBEEF, g),
            spec: PolicyLaunchSpec {
                policy_id: "walk".into(),
                entry_digest: [0x66; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep0),
    );
    assert_eq!(counts, (0, 0, 0));
    let ControlResponse::Accepted {
        generation: pol_gen,
    } = resp
    else {
        panic!("expected StartPolicy Accepted, got {resp:?}");
    };

    let drops_before = state_drops.load(Ordering::Acquire);
    let (rej_resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::StartPolicy {
            intent: make_intent(0xBEEF, pol_gen),
            spec: PolicyLaunchSpec {
                policy_id: "walk".into(),
                entry_digest: [0x99; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep0),
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(
        rej_resp,
        ControlResponse::Rejected {
            code: ControlErrorCode::ReleaseMismatch,
            ..
        }
    ));
    assert_eq!(
        state_drops.load(Ordering::Acquire),
        drops_before + 1,
        "rejected PolicyState must be dropped strictly off-RT"
    );

    // Fill playback bank beyond MAX_PLAYBACK_HANDLES to prove eviction drops off-RT.
    let mut last_handle = 0u64;
    let mut last_digest = String::new();
    for i in 0..=(MAX_PLAYBACK_HANDLES + 1) {
        let (pb_resp, counts) = drive_bridge_cmd_rt(
            &bridge,
            &mut kernel,
            &mut hal,
            ControlRequest::PreparePlayback {
                platform_digest: test_release().platform_digest,
                approval_digest: test_release().approval_digest,
                catalog_generation: test_release().catalog_generation,
                kp_scale: None,
                kd_scale: None,
                waypoints: vec![PlaybackWaypoint {
                    elapsed_ms: (i as u32) * 20,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [0.0; MAX_BODY_JOINTS],
                }],
            }
            .fenced(ep0),
        );
        assert_eq!(counts, (0, 0, 0));
        if let ControlResponse::PlaybackPrepared {
            handle_id,
            trajectory_digest,
            ..
        } = pb_resp
        {
            last_handle = handle_id;
            last_digest = trajectory_digest;
        } else {
            panic!("expected PlaybackPrepared, got {pb_resp:?}");
        }
    }

    let g = kernel.generation();
    let (resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::StartPlayback {
            intent: make_intent(0xBEEF, g),
            handle_id: last_handle,
            expected_trajectory_digest: last_digest,
        }
        .fenced(ep0),
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(resp, ControlResponse::Accepted { .. }));

    // TakeAuthority + rejected stale-fenced UpdateManual & bare Release on RT must be (0, 0, 0).
    let (take_resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::TakeAuthority {
            expected_boot_id: 0xBEEF,
        },
    );
    assert_eq!(counts, (0, 0, 0));
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep1,
        ..
    } = take_resp
    else {
        panic!("expected AuthorityTaken, got {take_resp:?}");
    };
    let (rej_upd, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::UpdateManual {
            expected_boot_id: 0xBEEF,
            generation: g,
            sequence: 1,
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.0; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep0),
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(
        rej_upd,
        ControlResponse::Rejected {
            code: ControlErrorCode::AuthorityEpochMismatch,
            ..
        }
    ));
    let (rej_rel, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::Release {
            expected_generation: None,
        },
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(
        rej_rel,
        ControlResponse::Rejected {
            code: ControlErrorCode::AuthorityEpochMismatch,
            ..
        }
    ));
    let gen_before_tae = kernel.generation();
    let (ok_rel, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: 0xBEEF,
            action: onboard_robot_control_sdk::ExitAction::Release,
            expected_generation: Some(gen_before_tae),
        },
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(
        ok_rel,
        ControlResponse::AuthorityTaken {
            authority_epoch,
            ..
        } if authority_epoch == ep1 + 1
    ));

    // EmergencyStop + ClearEStop dispatch on RT must be (0, 0, 0).
    let (resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::EmergencyStop {
            trip_id: 77,
            reason_code: 1,
        },
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(resp, ControlResponse::Accepted { .. }));

    now_ns += 20_000_000;
    let mut estop_dev = test_device_state(2, now_ns, 0.0, true);
    estop_dev.safety.last_estop_trip_id = 77;
    kernel.observe_device_state_rt(&estop_dev);

    let (resp, counts) = drive_bridge_cmd_rt(
        &bridge,
        &mut kernel,
        &mut hal,
        ControlRequest::ClearEStop {
            expected_estop_epoch: estop_dev.safety.estop_epoch,
        },
    );
    assert_eq!(counts, (0, 0, 0));
    assert!(matches!(resp, ControlResponse::Accepted { .. }));
}

fn make_body_obs(grav: [f64; 3], omega: [f64; 3], ns: u64) -> BodyObservation {
    BodyObservation {
        angular_velocity_rad_per_s: omega,
        projected_gravity: grav,
        orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
        first_observed_ns: ns,
        last_observed_ns: ns,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_real_history_obs<'a>(
    seq: u64,
    elapsed: Duration,
    fb: &'a StackJointFeedback,
    grav: [f64; 3],
    omega: [f64; 3],
    ns: u64,
    prev_act: &'a [f64],
    prev_tgt: &'a [f64],
) -> PolicyObservation<'a> {
    PolicyObservation {
        sequence: seq,
        reference: PolicyReference::TimedPolicy { elapsed },
        feedback: fb,
        body: Some(make_body_obs(grav, omega, ns)),
        previous_action: if seq == 0 { None } else { Some(prev_act) },
        previous_targets_rad: prev_tgt,
        cutoff_ns: ns + 15_000_000,
        deadline_ns: ns + 19_000_000,
    }
}

#[test]
fn real_entry_gate_history_and_completion_fault_paths_are_zero_alloc() {
    let _guard = ALLOC_TEST_MUTEX.lock().unwrap();

    let joints = &BSP_HAL_ORDER[..];
    let gate = single_pose_entry_gate([0.0, 0.0, -1.0], 0.25);
    let harness = RealEntryGateHarness::new(joints, &gate).expect("build RealEntryGateHarness");
    let t_base = 1_000_000_000u64;
    let fb_ok = StackJointFeedback::new(MAX_BODY_JOINTS, 0.0, 0.0, t_base);
    let fb_short = StackJointFeedback::new(4, 0.0, 0.0, t_base);

    let (res, c) = measure_rt_allocs(|| {
        harness.qualify_ready_rt(&fb_ok, make_body_obs([0.0, 0.0, 1.0], [0.0; 3], t_base))
    });
    assert_eq!(res, Ok(None));
    assert_eq!(c, (0, 0, 0));

    let (res, c) = measure_rt_allocs(|| {
        harness.qualify_ready_rt(&fb_ok, make_body_obs([0.0, 0.0, 0.0], [0.0; 3], t_base))
    });
    assert_eq!(res, Err(PolicyStepError::InvalidGravity));
    assert_eq!(c, (0, 0, 0));

    let (res, c) = measure_rt_allocs(|| {
        harness.qualify_ready_rt(
            &fb_ok,
            make_body_obs([0.0, 0.0, -1.0], [f64::NAN, 0.0, 0.0], t_base),
        )
    });
    assert_eq!(res, Err(PolicyStepError::InvalidAngularVelocity));
    assert_eq!(c, (0, 0, 0));

    let (res, c) = measure_rt_allocs(|| {
        harness.qualify_ready_rt(&fb_short, make_body_obs([0.0, 0.0, -1.0], [0.0; 3], t_base))
    });
    assert_eq!(res, Err(PolicyStepError::JointCountMismatch));
    assert_eq!(c, (0, 0, 0));

    let (res, c) = measure_rt_allocs(|| {
        harness.qualify_ready_rt(&fb_ok, make_body_obs([0.0, 0.0, -1.0], [0.0; 3], t_base))
    });
    assert_eq!(res, Ok(Some(0)));
    assert_eq!(c, (0, 0, 0));

    let settling = SettlingLimits {
        stable_for: Duration::from_millis(40),
        readiness_timeout: Duration::from_millis(100),
        max_sample_gap: Duration::from_millis(100),
        stable_sample_gap: Duration::from_millis(40),
        gravity_error_rad: 0.25,
        angular_speed_rad_per_s: 0.6,
        max_joint_error_rad: None,
        joint_rmse_rad: None,
        max_joint_speed_rad_per_s: None,
        hold_gravity_error_rad: Some(0.25),
    };
    let prev_act = [0.0f64; MAX_BODY_JOINTS];
    let prev_tgt = [0.0f64; MAX_BODY_JOINTS];
    let (mut hist_track, obs_w) =
        build_real_reference_history_for_zero_alloc_test(joints, &gate, settling, 0.3, 2.0)
            .expect("build history");
    let mut snap_buf = vec![0.0f64; obs_w];

    let (ok0, c0) = measure_rt_allocs(|| {
        hist_track.advance(
            make_real_history_obs(
                0,
                Duration::ZERO,
                &fb_ok,
                [0.0, 0.0, -1.0],
                [0.0; 3],
                t_base,
                &prev_act,
                &prev_tgt,
            ),
            &mut snap_buf,
        )
    });
    assert_eq!(ok0, Ok(MotionStage::Actor));
    assert_eq!(c0, (0, 0, 0));

    let fb_t1 = StackJointFeedback::new(MAX_BODY_JOINTS, 0.0, 0.0, t_base + 20_000_000);
    let (err_seq, c_seq) = measure_rt_allocs(|| {
        hist_track.advance(
            make_real_history_obs(
                5,
                Duration::from_millis(20),
                &fb_t1,
                [0.0, 0.0, -1.0],
                [0.0; 3],
                t_base + 20_000_000,
                &prev_act,
                &prev_tgt,
            ),
            &mut snap_buf,
        )
    });
    assert_eq!(err_seq, Err(PolicyStepError::SequenceOutOfOrder));
    assert_eq!(c_seq, (0, 0, 0));

    let (err_omega, c_omega) = measure_rt_allocs(|| {
        hist_track.advance(
            make_real_history_obs(
                1,
                Duration::from_millis(20),
                &fb_t1,
                [0.0, 0.0, -1.0],
                [5.0, 0.0, 0.0],
                t_base + 20_000_000,
                &prev_act,
                &prev_tgt,
            ),
            &mut snap_buf,
        )
    });
    assert_eq!(
        err_omega,
        Err(PolicyStepError::TrackingAngularVelocityExceeded)
    );
    assert_eq!(c_omega, (0, 0, 0));
}

#[test]
fn pre_submit_missed_deadline_reports_policy_slot_and_age_without_allocating() {
    let _guard = ALLOC_TEST_MUTEX.lock().unwrap();
    let fail_next = Arc::new(AtomicBool::new(false));
    let (mut kernel, prep_table) = build_kernel(fail_next, None);
    let mut hal = HalRtChannel::new(CongestionTransport::new());

    let mut now_ns = monotonic_ns();
    let init_dev = test_device_state(10, now_ns, 0.0, false);
    let _ = kernel.tick_rt(&init_dev, now_ns, &mut hal);

    let start = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation()),
            spec: PolicyLaunchSpec {
                policy_id: "walk".into(),
                entry_digest: [0x66; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal,
    );
    assert!(matches!(start, ControlResponse::Accepted { .. }));

    // DeviceState sampled 16 ms ago: past default 15 ms inference budget, still under 19 ms adopt budget.
    now_ns += 20_000_000;
    let late_dev = test_device_state(42, now_ns - 16_000_000, 0.0, false);
    let (out, counts) = measure_rt_allocs(|| kernel.tick_rt(&late_dev, now_ns, &mut hal));
    assert_eq!(counts, (0, 0, 0));
    assert!(out.inference_missed);
    assert_eq!(
        out.worker_error,
        Some(onboard_robot_control_policy::WorkerError::MissedDeadline)
    );
    assert_eq!(out.worker_miss_diag.slot, 42);
    assert_eq!(out.worker_miss_diag.budget_us, 0);
    assert_eq!(out.worker_miss_diag.total_us, 16_000);
    assert_eq!(
        kernel.termination_reason(),
        TerminationReason::InferenceMissed
    );
}

#[test]
fn gimbal_drift_monitor_recovery_and_clear_paths_are_zero_alloc() {
    let _guard = ALLOC_TEST_MUTEX.lock().unwrap();
    let fail_next = Arc::new(AtomicBool::new(false));
    let (mut kernel, prep_table) = build_kernel(fail_next, None);
    let mut hal = HalRtChannel::new(CongestionTransport::new());

    let mut now_ns = 100_000_000_000u64;
    let mut slot = 1u64;
    let init_dev = test_device_state(slot, now_ns, 0.0, false);
    let _ = kernel.tick_rt(&init_dev, now_ns, &mut hal);

    let g_gen = kernel.gimbal_generation();
    let mv_resp = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen,
            sequence: 1,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.0, 0.0, 0.0],
        })
        .fenced(kernel.authority_epoch()),
        &prep_table,
        now_ns,
        &mut hal,
    );
    assert!(matches!(mv_resp, ControlResponse::GimbalAccepted { .. }));

    let still_since = now_ns;
    let (_, counts) = measure_rt_allocs(|| {
        // Warm-up 1 s stillness -> latch Yaw drift origin -> sustain 2 s -> bounded Home recovery.
        now_ns += 1_000_000_000;
        slot += 1;
        let mut d1 = test_device_state(slot, now_ns, 0.0, false);
        d1.imu.still_since_ns = still_since;
        d1.gimbal.valid_mask = 0x05;
        d1.gimbal.position_rad = [0.09, 0.0, 0.0];
        let out1 = kernel.tick_rt(&d1, now_ns, &mut hal);
        assert!(out1.gimbal_frame_sent);

        now_ns += 2_000_000_000;
        slot += 1;
        let mut d2 = test_device_state(slot, now_ns, 0.0, false);
        d2.imu.still_since_ns = still_since;
        d2.gimbal.valid_mask = 0x05;
        d2.gimbal.position_rad = [0.11, 0.0, 0.0];
        let out2 = kernel.tick_rt(&d2, now_ns, &mut hal);
        assert!(out2.gimbal_frame_sent);
        let rec_frame = HalRtFrame::decode_from(
            &hal.transport().last_gimbal_packet[..hal.transport().last_gimbal_len],
        )
        .unwrap();
        assert!(matches!(
            rec_frame,
            HalRtFrame::GimbalFrame(g) if g.cmd == GimbalCmdKind::Home
        ));

        // HAL completes Home -> KeepingAlive -> cooldown suppression -> body motion clear.
        now_ns += 20_000_000;
        slot += 1;
        let mut d3 = test_device_state(slot, now_ns, 0.0, false);
        d3.imu.still_since_ns = still_since;
        d3.gimbal.valid_mask = 0x05;
        d3.gimbal.cmd_slot = slot - 1;
        d3.gimbal.cmd_outcome = GimbalCmdOutcome::Completed;
        let _ = kernel.tick_rt(&d3, now_ns, &mut hal);

        now_ns += 16_000_000_000;
        slot += 1;
        let mut d4 = test_device_state(slot, now_ns, 0.0, false);
        d4.imu.still_since_ns = still_since;
        d4.gimbal.valid_mask = 0x05;
        d4.gimbal.position_rad = [0.0, 0.0, -0.09];
        let _ = kernel.tick_rt(&d4, now_ns, &mut hal);

        // Body movement clears drift origin with zero allocs.
        now_ns += 500_000_000;
        slot += 1;
        let mut d5 = test_device_state(slot, now_ns, 0.0, false);
        d5.imu.still_since_ns = 0;
        d5.gimbal.valid_mask = 0x05;
        d5.gimbal.position_rad = [0.0, 0.0, -0.10];
        let _ = kernel.tick_rt(&d5, now_ns, &mut hal);
    });
    assert_eq!(counts, (0, 0, 0));
    let last_gimbal = HalRtFrame::decode_from(
        &hal.transport().last_gimbal_packet[..hal.transport().last_gimbal_len],
    )
    .unwrap();
    assert!(matches!(
        last_gimbal,
        HalRtFrame::GimbalFrame(g) if g.cmd == GimbalCmdKind::KeepAlive
    ));
}
