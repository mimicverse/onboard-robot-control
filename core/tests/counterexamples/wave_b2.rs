// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Wave B2 structural consolidation regression tests covering:
//! - `ARCH-X-01`: atomic `TakeAuthorityAndExit` (`Stop` & `Release`, guards, no self-stale)
//! - `ARCH-SD-04`: explicit source-bound `EntryGate.handoff_poses`
//! - `ARCH-RC-01`: non-evictable active playback ownership & pre-first-tick `Stop` `t=0` freeze
//! - `ARCH-RC-02`: deadman × `StopPlan` compile & admission contract
//! - `ARCH-RC-04`: `StopPlan` strict `< deadline` boundary parity & `f64 -> f32 inf` rejection
//! - `ARCH-RC-07`: unified `--check-config` / preload ORT-free compilation (`normalized_phase`)
//! - `ARCH-RC-08`: mandatory `ResourceMask::BODY` scope & ingress `Fenced` normalization
//! - `ARCH-RC-09`: unified body + gimbal sequence watermark reset on `TakeAuthority`

use crate::harness::{
    MockHalTransport, PassPolicySlot, PassPolicyState, device_state, make_intent, make_kernel,
    minimal_inline_onnx_bytes, platform_digest_v2, rel, rel_with_platform, temp_path,
    write_bsp_topology_json, write_hardware_limits_json,
};
use onboard_hardware_sdk::{
    hal_rt::{
        ActuationMode, GimbalRunState, HAL_CAP_BODY_JOINTS, HAL_CAP_IMU, HalRtChannel,
        MAX_BODY_JOINTS, VALID_BODY_JOINT_MASK,
    },
    hex::format_hex_32,
    release::persist_active_release,
};
use onboard_robot_control_core::{
    CONTROL_PERIOD_NS, CoreConfig, KernelIdentity, KernelPolicyCatalog, KernelTimingConfig,
    MAX_PLAYBACK_HANDLES, PhysicalSettlingTracker, PolicyConfigEntry, PolicyPrepEntry,
    PolicyPrepTable, PolicySlotId, PreloadedSafetyReflex, RegisteredPolicy, RegisteredPolicyKind,
    RobotKernel, SettlingBudget, SettlingStatus, StopPlan, TargetDomain, cold_check_config,
    compute_approval_digest_v1, pack_body_limits_f32, topology_body_mask,
};
use onboard_robot_control_policy::{
    BoundReflexAxes, BoundReflexAxis, CompiledEntryGate, EntryGate, EntryPoseSpec,
    EvaluationFailureKind, PreloadedPolicySlot, ReflexArmingSpec, ReflexAxisTarget,
    ReflexFrameLayout, ReflexLayout, ReflexSettleSpec, ReflexSpec, ReflexTimingSpec,
    ReflexTriggerSpec, SettlingLimits,
};
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, ChannelDynamics, ControlErrorCode, ControlRequest, ControlResponse,
    ExitAction, GimbalCommandKind, GimbalControlSpec, ManualTarget, MotionMode, MotionPhase,
    MotionStage, PlaybackWaypoint, PolicyLaunchSpec, PolicyObservation, PolicyState,
    PolicyStepError, ResourceMask, SkillChannelSpec, SkillChannelValue, SkillInput, StartIntent,
    StopRamp, TerminationReason, ValidatedSkillChannels, monotonic_ns,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    num::NonZeroU32,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

#[test]
fn arch_x_01_take_authority_and_exit_atomic_stop_release_and_rejection_guards() {
    let r1 = rel(1, 0xA1, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    // 1. Targeted TakeAuthorityAndExit when body is Idle MUST reject StaleGeneration
    //    without mutating authority_epoch or generation.
    let idle_epoch = kernel.authority_epoch();
    let idle_gen = kernel.generation();
    let resp_idle = kernel.handle_control_request(
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: kernel.boot_id(),
            action: ExitAction::Stop,
            expected_generation: Some(idle_gen),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        resp_idle,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));
    assert_eq!(kernel.authority_epoch(), idle_epoch);
    assert_eq!(kernel.generation(), idle_gen);

    // 2. Start bipedal_walk (gen = walk_gen), drive non-zero vx rate.
    let ControlResponse::Accepted {
        generation: walk_gen,
    } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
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
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected bipedal_walk Accepted");
    };

    // 3. Wrong expected_generation (walk_gen - 1) rejects StaleGeneration without disturbing
    //    active walk or bumping authority_epoch!
    let ep_before = kernel.authority_epoch();
    let wrong_gen_resp = kernel.handle_control_request(
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: kernel.boot_id(),
            action: ExitAction::Stop,
            expected_generation: Some(walk_gen - 1),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        wrong_gen_resp,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));
    assert_eq!(kernel.authority_epoch(), ep_before);
    assert_eq!(kernel.generation(), walk_gen);
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::Active);

    // 4. Matching TakeAuthorityAndExit { Stop, Some(walk_gen) } succeeds ATOMICALLY
    //    (NO StaleGeneration!), bumps authority_epoch & generations, and enters Stopping!
    let stop_resp = kernel.handle_control_request(
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: kernel.boot_id(),
            action: ExitAction::Stop,
            expected_generation: Some(walk_gen),
        },
        &table,
        now,
        &mut hal,
    );
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep_after_stop,
        generation: gen_after_stop,
        gimbal_generation: ggen_after_stop,
    } = stop_resp
    else {
        panic!("expected AuthorityTaken, got {stop_resp:?}");
    };
    assert_eq!(ep_after_stop, ep_before + 1);
    assert_eq!(gen_after_stop, walk_gen + 1);
    assert!(ggen_after_stop > 1);
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::Stopping);
    assert_eq!(kernel.termination_reason(), TerminationReason::Stopped);

    // Settle cleanly into HoldSettled while active_output_generation remains walk_gen.
    for s in 2..20u64 {
        now += CONTROL_PERIOD_NS;
        let mut dev = device_state(s, now, VALID_BODY_JOINT_MASK, 0.01);
        dev.output.output_generation = walk_gen;
        let _ = kernel.tick_rt(&dev, now, &mut hal);
    }
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);

    // 5. CancelOnly timed_transition rejects TakeAuthorityAndExit(Stop) with StopNotAuthorized
    //    without mutating authority_epoch, while TakeAuthorityAndExit(Release) succeeds atomically!
    let ControlResponse::Accepted {
        generation: timed_gen,
    } = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep_after_stop,
            request: Box::new(ControlRequest::StartPolicy {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                spec: PolicyLaunchSpec {
                    policy_id: "timed_transition".into(),
                    entry_digest: [0x55; 32],
                    initial_input: None,
                    deadman_ttl_ms: None,
                    arm_safety_reflex: false,
                },
            }),
        },
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected timed_transition Accepted");
    };
    let cancel_stop_resp = kernel.handle_control_request(
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: kernel.boot_id(),
            action: ExitAction::Stop,
            expected_generation: Some(timed_gen),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        cancel_stop_resp,
        ControlResponse::Rejected {
            code: ControlErrorCode::StopNotAuthorized,
            ..
        }
    ));
    assert_eq!(kernel.authority_epoch(), ep_after_stop);
    assert_eq!(kernel.phase(), MotionPhase::Active);

    let rel_resp = kernel.handle_control_request(
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: kernel.boot_id(),
            action: ExitAction::Release,
            expected_generation: Some(timed_gen),
        },
        &table,
        now,
        &mut hal,
    );
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep_after_rel,
        generation: gen_after_rel,
        ..
    } = rel_resp
    else {
        panic!("expected AuthorityTaken on Release, got {rel_resp:?}");
    };
    assert_eq!(ep_after_rel, ep_after_stop + 1);
    assert_eq!(gen_after_rel, timed_gen + 1);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.phase(), MotionPhase::Idle);
    assert_eq!(kernel.termination_reason(), TerminationReason::Released);
}

#[test]
fn arch_sd_04_handoff_poses_reject_direct_start_admit_matching_completed_source_and_clear_on_exit()
{
    struct ToggleCompleteState(Arc<AtomicBool>);
    impl PolicyState for ToggleCompleteState {
        fn advance(
            &mut self,
            _obs: PolicyObservation<'_>,
            snapshot: &mut [f64],
        ) -> Result<MotionStage, PolicyStepError> {
            snapshot.fill(0.0);
            if self.0.load(Ordering::Acquire) {
                Ok(MotionStage::HoldingEndpoint)
            } else {
                Ok(MotionStage::Actor)
            }
        }
    }

    struct FourAxisSlot {
        snapshot_words: usize,
        action_words: usize,
    }
    impl PreloadedPolicySlot for FourAxisSlot {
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
            out_positions.fill(0.0);
            out_raw_action.fill(0.0);
            Ok(())
        }
    }

    let joints: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
    let limits = vec![[-1.5, 1.5]; 4];
    let direct_pose: BTreeMap<String, f64> = joints.iter().map(|j| (j.clone(), 0.0)).collect();
    let handoff_pose: BTreeMap<String, f64> = joints.iter().map(|j| (j.clone(), 0.8)).collect();

    // JSON round-trip with #[serde(deny_unknown_fields)] preserves explicit `handoff_poses`.
    let gate_json = serde_json::json!({
        "poses": [{
            "projected_gravity": [0.0, 0.0, -1.0],
            "joint_positions_rad": direct_pose,
        }],
        "handoff_poses": [{
            "source_skill_id": "bipedal_to_quadrupedal",
            "pose": {
                "projected_gravity": [0.0, 0.0, -1.0],
                "joint_positions_rad": handoff_pose,
            }
        }],
        "first_pose_only": true,
        "max_joint_error_rad": 0.15,
        "gravity_error_rad": 0.2,
        "angular_speed_rad_per_s": 0.5
    });
    let gate: EntryGate = serde_json::from_value(gate_json).expect("parse EntryGate handoff_poses");
    assert_eq!(gate.poses.len(), 1);
    assert_eq!(gate.handoff_poses.len(), 1);
    assert_eq!(
        gate.handoff_poses[0].source_skill_id,
        "bipedal_to_quadrupedal"
    );

    let mut compiled_gate =
        CompiledEntryGate::from_body_topology(&gate, &joints, Some(&limits), None).unwrap();
    // Slot 0 = bipedal_to_quadrupedal (matching source), Slot 1 = other_transition, Slot 2 = receiver.
    compiled_gate.bind_handoff_sources(|id| match id {
        "bipedal_to_quadrupedal" => Some(0),
        "other_transition" => Some(1),
        "receiver_skill" => Some(2),
        _ => None,
    });

    // Build a 3-slot kernel where slot 2 carries the compiled handoff EntryGate.
    let frame_layout = ReflexFrameLayout::new(4, false).unwrap();
    let frame_dim = frame_layout.frame_dim;
    let axes: Vec<BoundReflexAxis> = (0..4)
        .map(|i| BoundReflexAxis {
            target: ReflexAxisTarget::Body(i),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -1.4,
            target_hi: 1.4,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        })
        .collect();
    let mut stand_ref = BTreeMap::new();
    for j in &joints {
        stand_ref.insert(j.clone(), 0.0);
    }
    let reflex_spec = ReflexSpec {
        protocol: "test.handoff.v1".into(),
        release_id: "test".into(),
        timing: ReflexTimingSpec {
            sample_valid_ns: 40_000_000,
            max_slots: 10,
            unmeasured_velocity_joints: Vec::new(),
        },
        arming: ReflexArmingSpec {
            gravity_target: [0.0, 0.0, -1.0],
            max_tilt_rad: 0.25,
            max_gyro_rad_s: 1.5,
            stable_ticks: 3,
        },
        trigger: ReflexTriggerSpec {
            hard_tilt_rad: 0.5,
            min_tilt_rad: 0.12,
            lead_s: 0.12,
            pred_tilt_rad: 0.45,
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
    };
    let r1 = rel(1, 0xB4, 1);
    let source_done = Arc::new(AtomicBool::new(false));
    let other_done = Arc::new(AtomicBool::new(true));
    let sd_clone = Arc::clone(&source_done);
    let od_clone = Arc::clone(&other_done);
    let topo_mask = topology_body_mask(4);
    let preloaded = PreloadedSafetyReflex {
        spec: reflex_spec,
        layout: ReflexLayout {
            history_len: 2,
            frame_dim,
            axis_count: 4,
            frame_layout,
            period_ns: CONTROL_PERIOD_NS,
            gyro_scale_rad_s: 2.0,
            velocity_scale_rad_s: 4.0,
            has_remaining_slot: false,
        },
        bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
        active_mask: topo_mask,
        present_gimbal_mask: 0,
        kp_scale: 1.0,
        kd_scale: 1.0,
        slot_id: PolicySlotId(2),
    };
    let catalog = KernelPolicyCatalog {
        registered: vec![
            RegisteredPolicy {
                policy_id: "bipedal_to_quadrupedal".into(),
                slot_id: PolicySlotId(0),
                snapshot_words: 4,
                action_words: 4,
                active_mask: topo_mask,
                default_kp_scale: 1.0,
                default_kd_scale: 1.0,
                kind: RegisteredPolicyKind::TimedProgram {
                    has_completion: true,
                    entry_policy: None,
                },
                approved_approval_digest: r1.approval_digest,
                approved_catalog_generation: r1.catalog_generation,
                approved_entry_digest: [0x11; 32],
            },
            RegisteredPolicy {
                policy_id: "other_transition".into(),
                slot_id: PolicySlotId(1),
                snapshot_words: 4,
                action_words: 4,
                active_mask: topo_mask,
                default_kp_scale: 1.0,
                default_kd_scale: 1.0,
                kind: RegisteredPolicyKind::TimedProgram {
                    has_completion: true,
                    entry_policy: None,
                },
                approved_approval_digest: r1.approval_digest,
                approved_catalog_generation: r1.catalog_generation,
                approved_entry_digest: [0x22; 32],
            },
            RegisteredPolicy {
                policy_id: "receiver_skill".into(),
                slot_id: PolicySlotId(2),
                snapshot_words: 2 * frame_dim,
                action_words: 4,
                active_mask: topo_mask,
                default_kp_scale: 1.0,
                default_kd_scale: 1.0,
                kind: RegisteredPolicyKind::SafetyReflex {
                    stop_plan: StopPlan::CancelOnly,
                    stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
                    entry_gate: Some(compiled_gate),
                },
                approved_approval_digest: r1.approval_digest,
                approved_catalog_generation: r1.catalog_generation,
                approved_entry_digest: [0x33; 32],
            },
        ],
        worker_slots: vec![
            Arc::new(FourAxisSlot {
                snapshot_words: 4,
                action_words: 4,
            }),
            Arc::new(FourAxisSlot {
                snapshot_words: 4,
                action_words: 4,
            }),
            Arc::new(FourAxisSlot {
                snapshot_words: 2 * frame_dim,
                action_words: 4,
            }),
        ],
        safety_reflex: Some(preloaded),
    };
    let packed = pack_body_limits_f32(&limits, 4).unwrap();
    let table = PolicyPrepTable::new(
        vec![
            PolicyPrepEntry {
                policy_id: "bipedal_to_quadrupedal".into(),
                policy_idx: 0,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(move || {
                    Box::new(ToggleCompleteState(Arc::clone(&sd_clone)))
                })),
            },
            PolicyPrepEntry {
                policy_id: "other_transition".into(),
                policy_idx: 1,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(move || {
                    Box::new(ToggleCompleteState(Arc::clone(&od_clone)))
                })),
            },
            PolicyPrepEntry {
                policy_id: "receiver_skill".into(),
                policy_idx: 2,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: None,
            },
        ],
        CONTROL_PERIOD_NS,
        topo_mask,
        packed,
    );
    let mut kernel = RobotKernel::new(
        KernelIdentity {
            boot_id: 0x5D04,
            hal_boot_id: 0xAA,
            active_release: r1,
            connection_epoch: 10,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU,
            joint_names: joints,
            topology_sha256: [0x11; 32],
            calibration_sha256: [0x22; 32],
            resolved_limits_sha256: [0x33; 32],
            body_limits_rad: limits,
        },
        catalog,
        KernelTimingConfig::default(),
    )
    .unwrap();
    let mut hal = HalRtChannel::new(MockHalTransport::new());
    let mut now = monotonic_ns();

    let handoff_device = |slot: u64, t_ns: u64| {
        let mut dev = device_state(slot, t_ns, topo_mask, 0.0);
        dev.body.valid_mask = topo_mask;
        dev.body.position_rad = [0.8; MAX_BODY_JOINTS];
        dev
    };

    // 1. Direct start from Standby at handoff pose (0.8 rad) MUST fail closed!
    let ep = kernel.authority_epoch();
    kernel.observe_device_state_rt(&handoff_device(1, now));
    let direct_rej = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "receiver_skill".into(),
                entry_digest: [0x33; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        direct_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // 2. Completing an UNRELATED source skill (`other_transition`) STILL rejects handoff pose!
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartPolicy {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                spec: PolicyLaunchSpec {
                    policy_id: "other_transition".into(),
                    entry_digest: [0x22; 32],
                    initial_input: None,
                    deadman_ttl_ms: None,
                    arm_safety_reflex: false,
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&handoff_device(2, now), now, &mut hal);
    assert_eq!(kernel.phase(), MotionPhase::Completed);
    let wrong_source_rej = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "receiver_skill".into(),
                entry_digest: [0x33; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        wrong_source_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // 3. Running matching `bipedal_to_quadrupedal` while still Active rejects handoff; once it
    //    reaches `Completed`, `receiver_skill` ADMITS the handoff pose!
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartPolicy {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                spec: PolicyLaunchSpec {
                    policy_id: "bipedal_to_quadrupedal".into(),
                    entry_digest: [0x11; 32],
                    initial_input: None,
                    deadman_ttl_ms: None,
                    arm_safety_reflex: false,
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&handoff_device(3, now), now, &mut hal);
    assert_eq!(kernel.phase(), MotionPhase::Active);
    let while_active_rej = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "receiver_skill".into(),
                entry_digest: [0x33; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        while_active_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    source_done.store(true, Ordering::Release);
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&handoff_device(4, now), now, &mut hal);
    assert_eq!(kernel.phase(), MotionPhase::Completed);
    let handoff_ok = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "receiver_skill".into(),
                entry_digest: [0x33; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(handoff_ok, ControlResponse::Accepted { .. }),
        "matching completed source_skill_id must admit handoff pose, got {handoff_ok:?}"
    );

    // 4. After Release leaves completion, direct start at that same handoff pose is rejected again!
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::Release {
                expected_generation: None,
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    let after_release_rej = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "receiver_skill".into(),
                entry_digest: [0x33; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        after_release_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));
}

#[test]
fn arch_rc_01_active_playback_survives_bank_eviction_and_freezes_t0_before_first_tick() {
    let r1 = rel(1, 0xC1, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    // (a) Prepare trajectory A (0.10 -> 0.40 over 60 ms) and start it.
    let ep = kernel.authority_epoch();
    let ControlResponse::PlaybackPrepared {
        boot_id: boot_a,
        handle_id: handle_a,
        trajectory_digest: digest_a,
        ..
    } = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: Some(0.8),
            kd_scale: Some(0.2),
            waypoints: vec![
                PlaybackWaypoint {
                    elapsed_ms: 0,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [0.10; MAX_BODY_JOINTS],
                },
                PlaybackWaypoint {
                    elapsed_ms: 60,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [0.40; MAX_BODY_JOINTS],
                },
            ],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected PlaybackPrepared A");
    };
    assert_eq!(boot_a, kernel.boot_id());
    assert_eq!(digest_a.len(), 64);
    let ControlResponse::Accepted {
        generation: pb_gen_a,
    } = kernel.handle_control_request(
        ControlRequest::StartPlayback {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            handle_id: handle_a,
            expected_trajectory_digest: digest_a,
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected StartPlayback A Accepted");
    };

    // Evict handle_a completely from PlaybackBank by preparing MAX_PLAYBACK_HANDLES + 2 new items!
    let mut handle_b = 0u64;
    let mut digest_b = String::new();
    for i in 0..(MAX_PLAYBACK_HANDLES + 2) {
        let pos = if i == MAX_PLAYBACK_HANDLES + 1 {
            0.25
        } else {
            0.05
        };
        let ControlResponse::PlaybackPrepared {
            handle_id,
            trajectory_digest,
            ..
        } = kernel.handle_control_request(
            ControlRequest::PreparePlayback {
                platform_digest: r1.platform_digest,
                approval_digest: r1.approval_digest,
                catalog_generation: r1.catalog_generation,
                kp_scale: None,
                kd_scale: None,
                waypoints: vec![
                    PlaybackWaypoint {
                        elapsed_ms: 0,
                        joint_mask: VALID_BODY_JOINT_MASK,
                        positions_rad: [pos; MAX_BODY_JOINTS],
                    },
                    PlaybackWaypoint {
                        elapsed_ms: 100,
                        joint_mask: VALID_BODY_JOINT_MASK,
                        positions_rad: [pos + 0.1; MAX_BODY_JOINTS],
                    },
                ],
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        )
        else {
            panic!("expected eviction PreparePlayback");
        };
        handle_b = handle_id;
        digest_b = trajectory_digest;
    }

    // Active playback A MUST continue uninterrupted to Completed -> HoldSettled with ZERO SafetyFault!
    for s in 2..12u64 {
        now += CONTROL_PERIOD_NS;
        let mut dev = device_state(s, now, VALID_BODY_JOINT_MASK, 0.01);
        dev.output.output_generation = pb_gen_a;
        let out = kernel.tick_rt(&dev, now, &mut hal);
        assert!(out.body_frame_sent);
        assert_eq!(kernel.mode(), MotionMode::Playback);
        assert_ne!(kernel.termination_reason(), TerminationReason::SafetyFault);
    }
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
    assert_eq!(kernel.termination_reason(), TerminationReason::Completed);
    let final_a = hal.transport().last_actuation().unwrap();
    assert!((final_a.target_rad[0] - 0.40).abs() < 1e-5);

    // (b) Start playback B (t=0 target = 0.25) and IMMEDIATELY call Stop BEFORE any tick_rt!
    //     Frozen target MUST be B's t=0 (0.25), NOT stale A's final target (0.40) or 0.0!
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartPlayback {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                handle_id: handle_b,
                expected_trajectory_digest: digest_b,
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::Stop {
                expected_generation: Some(kernel.generation()),
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    assert_eq!(kernel.phase(), MotionPhase::Stopping);
    now += CONTROL_PERIOD_NS;
    let dev = device_state(15, now, VALID_BODY_JOINT_MASK, 0.01);
    let _ = kernel.tick_rt(&dev, now, &mut hal);
    let frozen_b = hal.transport().last_actuation().unwrap();
    assert_eq!(frozen_b.mode, ActuationMode::HoldPosition);
    assert!(
        (frozen_b.target_rad[0] - 0.25).abs() < 1e-5,
        "pre-first-tick Stop must freeze B's t=0 target (0.25), got {}",
        frozen_b.target_rad[0]
    );
}

#[test]
fn arch_rc_02_deadman_stop_plan_contract_and_cancel_only_rate_channel_rejection() {
    let vx = SkillChannelSpec {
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
    let channels = ValidatedSkillChannels::new(vec![vx.clone()]).unwrap();
    // 1. Continuous policy with Rate channel + CancelOnly MUST fail closed!
    assert!(
        AuthorizedStopBehavior::CancelOnly
            .validate(channels.as_slice())
            .is_err(),
        "Rate channel must forbid CancelOnly stop behavior"
    );
    assert_eq!(
        StopPlan::compile(
            &AuthorizedStopBehavior::CancelOnly,
            &[vx],
            None,
            &KernelTimingConfig::default()
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );

    // 2. Continuous CancelOnly policy (no Rate channels) rejects positive deadman_ttl_ms,
    //    while finite TimedProgram ignores deadman_ttl_ms (`deadman_applicable == false`).
    let r1 = rel(1, 0xC2, 1);
    let joints: Vec<String> = (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect();
    let limits = vec![[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS];
    let packed = pack_body_limits_f32(&limits, joints.len()).unwrap();
    let timing = KernelTimingConfig::default();
    let table = PolicyPrepTable::new(
        vec![
            PolicyPrepEntry {
                policy_id: "continuous_cancel_only".into(),
                policy_idx: 0,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(|| Box::new(PassPolicyState))),
            },
            PolicyPrepEntry {
                policy_id: "finite_prog".into(),
                policy_idx: 1,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(|| Box::new(PassPolicyState))),
            },
        ],
        timing.period_ns,
        topology_body_mask(joints.len()),
        packed,
    );
    let mut kernel = RobotKernel::new(
        KernelIdentity {
            boot_id: 0x0C02,
            hal_boot_id: 0xAA,
            active_release: r1,
            connection_epoch: 10,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU,
            joint_names: joints,
            topology_sha256: [0x11; 32],
            calibration_sha256: [0x22; 32],
            resolved_limits_sha256: [0x33; 32],
            body_limits_rad: limits,
        },
        KernelPolicyCatalog {
            registered: vec![
                RegisteredPolicy {
                    policy_id: "continuous_cancel_only".into(),
                    slot_id: PolicySlotId(0),
                    snapshot_words: MAX_BODY_JOINTS,
                    action_words: MAX_BODY_JOINTS,
                    active_mask: VALID_BODY_JOINT_MASK,
                    default_kp_scale: 1.0,
                    default_kd_scale: 1.0,
                    kind: RegisteredPolicyKind::ChannelDriven {
                        stop_plan: StopPlan::CancelOnly,
                        entry_policy: None,
                    },
                    approved_approval_digest: r1.approval_digest,
                    approved_catalog_generation: r1.catalog_generation,
                    approved_entry_digest: [0x55; 32],
                },
                RegisteredPolicy {
                    policy_id: "finite_prog".into(),
                    slot_id: PolicySlotId(1),
                    snapshot_words: MAX_BODY_JOINTS,
                    action_words: MAX_BODY_JOINTS,
                    active_mask: VALID_BODY_JOINT_MASK,
                    default_kp_scale: 1.0,
                    default_kd_scale: 1.0,
                    kind: RegisteredPolicyKind::TimedProgram {
                        has_completion: true,
                        entry_policy: None,
                    },
                    approved_approval_digest: r1.approval_digest,
                    approved_catalog_generation: r1.catalog_generation,
                    approved_entry_digest: [0x55; 32],
                },
            ],
            worker_slots: vec![Arc::new(PassPolicySlot), Arc::new(PassPolicySlot)],
            safety_reflex: None,
        },
        timing,
    )
    .unwrap();
    let mut hal = HalRtChannel::new(MockHalTransport::new());
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let ep = kernel.authority_epoch();
    let rej = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "continuous_cancel_only".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: Some(200),
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::InvalidRequest,
            ..
        }
    ));

    // Finite program ignores deadman_ttl_ms and stays Active beyond 200 ms.
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartPolicy {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                spec: PolicyLaunchSpec {
                    policy_id: "finite_prog".into(),
                    entry_digest: [0x55; 32],
                    initial_input: None,
                    deadman_ttl_ms: Some(100),
                    arm_safety_reflex: false,
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    now += 500_000_000;
    let _ = kernel.tick_rt(
        &device_state(2, now, VALID_BODY_JOINT_MASK, 0.0),
        now,
        &mut hal,
    );
    assert_eq!(kernel.phase(), MotionPhase::Active);
}

#[test]
fn arch_rc_04_stop_plan_boundary_matches_rt_strict_deadline_and_rejects_f32_inf_velocity() {
    let timing = KernelTimingConfig::default(); // 20 ms
    let vx = SkillChannelSpec {
        id: "vx".into(),
        scale_exp: -3,
        min_ticks: -500,
        max_ticks: 500,
        origin_ticks: 0,
        step_ticks: 10,
        default_ticks: 0,
        dynamics: ChannelDynamics::Rate,
        unit: "m/s".into(),
        reference_frame: "body".into(),
    };
    let mk_stop = |max_stop_ms: u32| AuthorizedStopBehavior::ZeroRates {
        zero_channel_ids: BTreeSet::from(["vx".into()]),
        ramp: StopRamp::QualifiedDecel {
            per_channel_max_decel_ticks_per_s2: BTreeMap::from([("vx".into(), 500u64)]),
            max_stop_ms,
            settled_window_slots: NonZeroU32::new(2).unwrap(),
        },
        stop_adoption_budget_ms: 40,
        settled_confirm_ms: 200,
    };

    // 1. 500 ticks at 500 ticks/s^2 (10 ticks/tick @ 50 Hz) takes 50 ticks = 1000 ms.
    //    Confirm PhysicalSettlingTracker rejects t_stop + 1000ms (strict `< deadline`), AND
    //    StopPlan::compile rejects max_stop_ms = 1000 while admitting max_stop_ms = 1020!
    let mut tracker = PhysicalSettlingTracker::new();
    let t0 = 10_000_000_000u64;
    tracker.begin(SettlingBudget {
        active_mask: VALID_BODY_JOINT_MASK,
        decel_deadline_ns: Some(t0 + 1_000_000_000),
        adoption_budget_ns: Some(40_000_000),
        settle_deadline_ns: t0 + 1_500_000_000,
        velocity_threshold_rad_per_s: 0.1,
        required_consecutive_slots: 2,
        stable_sample_gap_ns: CONTROL_PERIOD_NS * 2,
        starts_at_zero: false,
        started_at_ns: t0,
    });
    tracker.mark_zero_command_reached_rt(t0 + 1_000_000_000);
    let mut dev = device_state(50, t0 + 1_000_000_000, VALID_BODY_JOINT_MASK, 0.0);
    dev.output.output_generation = 2;
    assert_eq!(
        tracker.evaluate_rt(&dev, 2, t0 + 1_000_000_000),
        SettlingStatus::TimedOut,
        "exact boundary tick 50 at t0+1000ms must time out under strict `< deadline`"
    );
    assert_eq!(
        StopPlan::compile(&mk_stop(1000), std::slice::from_ref(&vx), None, &timing)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert!(StopPlan::compile(&mk_stop(1020), std::slice::from_ref(&vx), None, &timing).is_ok());

    // 2. Finite f64 `max_joint_speed_rad_per_s = 1e300` overflows to f32::INFINITY -> MUST fail closed!
    let inf_settling = SettlingLimits {
        stable_for: Duration::from_millis(40),
        readiness_timeout: Duration::from_millis(500),
        max_sample_gap: Duration::from_millis(100),
        stable_sample_gap: Duration::from_millis(40),
        gravity_error_rad: 0.25,
        angular_speed_rad_per_s: 0.6,
        max_joint_error_rad: None,
        joint_rmse_rad: None,
        max_joint_speed_rad_per_s: Some(1e300_f64),
        hold_gravity_error_rad: None,
    };
    assert_eq!(
        StopPlan::compile(
            &mk_stop(1020),
            std::slice::from_ref(&vx),
            Some(inf_settling),
            &timing
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData,
        "f64->f32 inf max_joint_speed_rad_per_s must fail closed at compile time"
    );
    // Also reject f64 underflow to 0.0f32!
    let underflow_settling = SettlingLimits {
        max_joint_speed_rad_per_s: Some(1e-50_f64),
        ..inf_settling
    };
    assert_eq!(
        StopPlan::compile(&mk_stop(1020), &[vx], Some(underflow_settling), &timing)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn arch_rc_07_cold_check_config_catches_normalized_phase_missing_command_obs() {
    let rel_path = temp_path("arch-rc-07");
    let dir = rel_path.parent().unwrap().to_path_buf();
    let topo_path = dir.join("topology.json");
    let lim_path = dir.join("limits.json");
    let topo_hex = write_bsp_topology_json(&topo_path, &["j0", "j1"]);
    let lim_hex = write_hardware_limits_json(&lim_path, &["j0", "j1"], &[[-1.0, 1.0], [-1.0, 1.0]]);
    let cal_hex = format_hex_32(&[0x44; 32]);
    let pd = platform_digest_v2(&topo_hex, &cal_hex, &lim_hex, CONTROL_PERIOD_NS);
    let mut r = rel_with_platform(1, 0x77, 1, pd);

    // Minimal valid ONNX header with command_semantics = "normalized_phase".
    let model_bytes = minimal_inline_onnx_bytes("normalized_phase");
    let model_path = dir.join("phase_prog.onnx");
    fs::write(&model_path, &model_bytes).unwrap();
    let model_sha = format!("{:x}", Sha256::digest(&model_bytes));

    // Contract intentionally OMITS "command" from observations while declaring normalized_phase!
    let contract_doc = serde_json::json!({
        "contract_version": 1,
        "model_version": "phase_prog_v1",
        "sha256": model_sha,
        "input": {"name": "obs", "dtype": "float32", "shape": [1, 4]},
        "output": {"name": "action", "dtype": "float32", "shape": [1, 2]},
        "action_joints": ["j0", "j1"],
        "default_joint_pos": [0.0, 0.0],
        "action_scale": [1.0, 1.0],
        "joint_limits": [[-1.0, 1.0], [-1.0, 1.0]],
        "observations": [
            {"term": "joint_pos", "dim": 2},
            {"term": "joint_vel", "dim": 2}
        ],
        "history_length": 1,
        "history_layout": "term_major",
        "command_semantics": "normalized_phase",
        "control_dt_s": 0.02
    });
    let contract_bytes = serde_json::to_vec_pretty(&contract_doc).unwrap();
    let contract_path = dir.join("phase_prog.contract.json");
    fs::write(&contract_path, &contract_bytes).unwrap();
    let contract_sha = format!("{:x}", Sha256::digest(&contract_bytes));

    let entry_gate = EntryGate {
        poses: vec![EntryPoseSpec {
            seed: None,
            projected_gravity: [0.0, 0.0, -1.0],
            joint_positions_rad: Some(BTreeMap::from([("j0".into(), 0.0), ("j1".into(), 0.0)])),
            reset_joint_targets_rad: None,
        }],
        handoff_poses: Vec::new(),
        first_pose_only: true,
        max_joint_error_rad: 0.25,
        joint_rmse_rad: None,
        gravity_error_rad: 0.25,
        angular_speed_rad_per_s: Some(0.5),
    };
    let policies = vec![PolicyConfigEntry {
        policy_id: "phase_prog".into(),
        model_path,
        contract_path,
        entry_digest_sha256: format_hex_32(&[0x55; 32]),
        model_sha256: model_sha,
        contract_sha256: contract_sha,
        reference_sha256: None,
        board_motion_allowed: false,
        reference_path: None,
        motion_contract: None,
        traversal: None,
        reference_limits: None,
        phase_ramp_duration_ms: Some(200),
        tracking_angular_speed_rad_per_s: None,
        channels: None,
        stop_behavior: None,
        entry_gate: Some(entry_gate),
        settling: None,
        joint_mapping: None,
        default_actuation: None,
        safety_reflex: None,
    }];
    r.approval_digest = compute_approval_digest_v1(
        &r.platform_digest,
        &r.catalog_digest,
        &KernelTimingConfig::default(),
        &policies,
        false,
    )
    .unwrap();
    persist_active_release(&rel_path, &r).unwrap();
    let cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: dir.join("hal-rt.sock"),
        control_socket: dir.join("control.sock"),
        active_release_path: rel_path,
        app_uid: Some(1000),
        app_user: None,
        hal_uid: Some(1000),
        hal_user: None,
        target_domain: TargetDomain::Simulation,
        enable_gimbal: false,
        require_rt_scheduling: false,
        timing: KernelTimingConfig::default(),
        ort_library_path: None,
        topology_path: topo_path,
        resolved_limits_path: Some(lim_path),
        joint_names: vec!["j0".into(), "j1".into()],
        topology_sha256: topo_hex,
        calibration_sha256: cal_hex,
        resolved_limits_sha256: lim_hex,
        approval_digest_sha256: format_hex_32(&r.approval_digest),
        trial_override: false,
        policies,
    };
    let cfg_path = dir.join("core.json");
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    // Unified ORT-free compilation pipeline MUST catch the missing `Command` observation term
    // during `--check-config`, before any ORT runtime is ever loaded!
    let err = cold_check_config(&cfg_path)
        .expect_err("normalized_phase missing Command obs must fail closed in --check-config");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string().contains("command"),
        "expected error mentioning missing command observation term, got: {err}"
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn arch_rc_08_body_start_requires_body_scope_and_fenced_normalizes_non_fencable_ops() {
    let r1 = rel(1, 0xC8, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let gimbal_only_intent = StartIntent {
        expected_boot_id: kernel.boot_id(),
        expected_generation: kernel.generation(),
        scope: ResourceMask::GIMBAL,
        platform_digest: r1.platform_digest,
        approval_digest: r1.approval_digest,
        catalog_generation: r1.catalog_generation,
    };

    // 1. StartManual / StartPolicy / StartPlayback lacking ResourceMask::BODY ALL reject InvalidRequest!
    let ep = kernel.authority_epoch();
    let ControlResponse::PlaybackPrepared {
        handle_id,
        trajectory_digest,
        ..
    } = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: None,
            kd_scale: None,
            waypoints: vec![PlaybackWaypoint {
                elapsed_ms: 0,
                joint_mask: VALID_BODY_JOINT_MASK,
                positions_rad: [0.0; MAX_BODY_JOINTS],
            }],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected PlaybackPrepared");
    };

    for req in [
        ControlRequest::StartManual {
            intent: gimbal_only_intent,
            target: ManualTarget {
                joint_mask: VALID_BODY_JOINT_MASK,
                target_rad: [0.0; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        },
        ControlRequest::StartPolicy {
            intent: gimbal_only_intent,
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        },
        ControlRequest::StartPlayback {
            intent: gimbal_only_intent,
            handle_id,
            expected_trajectory_digest: trajectory_digest,
        },
    ] {
        let resp = kernel.handle_control_request(req.fenced(ep), &table, now, &mut hal);
        assert!(
            matches!(
                resp,
                ControlResponse::Rejected {
                    code: ControlErrorCode::InvalidRequest,
                    ..
                }
            ),
            "body start lacking ResourceMask::BODY must reject InvalidRequest, got {resp:?}"
        );
    }

    // 2. Non-fencable operations wrapped in `Fenced` reject InvalidRequest cleanly.
    for inner in [
        ControlRequest::GetSnapshot,
        ControlRequest::GetPlatformInfo,
        ControlRequest::EmergencyStop {
            trip_id: 1,
            reason_code: 1,
        },
        ControlRequest::ClearEStop {
            expected_estop_epoch: 1,
        },
        ControlRequest::TakeAuthority {
            expected_boot_id: 0,
        },
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: 0,
            action: ExitAction::Stop,
            expected_generation: None,
        },
        ControlRequest::Fenced {
            expected_authority_epoch: 1,
            request: Box::new(ControlRequest::Release {
                expected_generation: None,
            }),
        },
    ] {
        let resp = kernel.handle_control_request(
            ControlRequest::Fenced {
                expected_authority_epoch: 1,
                request: Box::new(inner),
            },
            &table,
            now,
            &mut hal,
        );
        assert!(
            matches!(
                resp,
                ControlResponse::Rejected {
                    code: ControlErrorCode::InvalidRequest,
                    ..
                }
            ),
            "Fenced wrapping non-fencable request must reject InvalidRequest, got {resp:?}"
        );
    }

    // 3. Gimbal Stop wrapped in a stale Fenced epoch STILL bypasses the fence!
    let stale_gstop = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: 999,
            request: Box::new(ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: 0,
                expected_gimbal_generation: kernel.gimbal_generation(),
                sequence: 0,
                cmd: GimbalCommandKind::Stop,
                target_rad: [0.0; 3],
            })),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        stale_gstop,
        ControlResponse::GimbalAccepted { .. }
    ));
}

#[test]
fn arch_rc_09_take_authority_resets_body_and_gimbal_sequence_watermarks_for_new_writer() {
    let r1 = rel(1, 0xC9, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let mut dev = device_state(1, now, 0, 0.0);
    dev.gimbal.run_state = GimbalRunState::Running;
    dev.gimbal.stop_confirmed = false;
    let _ = kernel.tick_rt(&dev, now, &mut hal);

    // Controller A starts Manual and drives body sequence = 100 and gimbal sequence = 50.
    let ep_a = kernel.authority_epoch();
    let ControlResponse::Accepted { generation: gen_a } = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: VALID_BODY_JOINT_MASK,
                target_rad: [0.0; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep_a),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("expected StartManual Accepted");
    };
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::UpdateManual {
                expected_boot_id: kernel.boot_id(),
                generation: gen_a,
                sequence: 100,
                target: ManualTarget {
                    joint_mask: VALID_BODY_JOINT_MASK,
                    target_rad: [0.05; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }
            .fenced(ep_a),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: kernel.boot_id(),
                expected_gimbal_generation: kernel.gimbal_generation(),
                sequence: 50,
                cmd: GimbalCommandKind::Move,
                target_rad: [0.1, 0.0, 0.0],
            })
            .fenced(ep_a),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::GimbalAccepted { .. }
    ));

    // Controller B calls TakeAuthority -> bumps epoch, body generation, gimbal generation,
    // AND atomically resets BOTH body and gimbal sequence watermarks!
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep_b,
        generation: gen_b,
        gimbal_generation: ggen_b,
    } = kernel.handle_control_request(
        ControlRequest::TakeAuthority {
            expected_boot_id: kernel.boot_id(),
        },
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected AuthorityTaken");
    };

    // Controller B sends body UpdateManual at sequence = 1 (previously rejected SequenceViolation!)
    let body_b = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep_b,
            request: Box::new(ControlRequest::UpdateManual {
                expected_boot_id: kernel.boot_id(),
                generation: gen_b,
                sequence: 1,
                target: ManualTarget {
                    joint_mask: VALID_BODY_JOINT_MASK,
                    target_rad: [0.08; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(body_b, ControlResponse::Accepted { generation } if generation == gen_b),
        "Controller B starting at sequence=1 after TakeAuthority must succeed, got {body_b:?}"
    );

    // Controller B sends gimbal Move at sequence = 1 -> ALSO succeeds!
    let gimbal_b = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep_b,
            request: Box::new(ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: kernel.boot_id(),
                expected_gimbal_generation: ggen_b,
                sequence: 1,
                cmd: GimbalCommandKind::Move,
                target_rad: [-0.1, 0.0, 0.0],
            })),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(gimbal_b, ControlResponse::GimbalAccepted { .. }),
        "Controller B gimbal sequence=1 after TakeAuthority must succeed, got {gimbal_b:?}"
    );

    // Also verify Policy UpdatePolicyInput resets sequence watermark on TakeAuthority!
    let ControlResponse::Accepted {
        generation: walk_gen_a,
    } = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep_b,
            request: Box::new(ControlRequest::StartPolicy {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                spec: PolicyLaunchSpec {
                    policy_id: "bipedal_walk".into(),
                    entry_digest: [0x55; 32],
                    initial_input: None,
                    deadman_ttl_ms: None,
                    arm_safety_reflex: false,
                },
            }),
        },
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected StartPolicy Accepted");
    };
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::Fenced {
                expected_authority_epoch: ep_b,
                request: Box::new(ControlRequest::UpdatePolicyInput {
                    expected_boot_id: kernel.boot_id(),
                    generation: walk_gen_a,
                    sequence: 77,
                    input: SkillInput {
                        channels: vec![SkillChannelValue {
                            channel_id: "vx".into(),
                            value_ticks: 50,
                        }],
                    },
                }),
            },
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep_c,
        generation: walk_gen_c,
        ..
    } = kernel.handle_control_request(
        ControlRequest::TakeAuthority {
            expected_boot_id: kernel.boot_id(),
        },
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected AuthorityTaken C");
    };
    let pol_c = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep_c,
            request: Box::new(ControlRequest::UpdatePolicyInput {
                expected_boot_id: kernel.boot_id(),
                generation: walk_gen_c,
                sequence: 1,
                input: SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 20,
                    }],
                },
            }),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(pol_c, ControlResponse::Accepted { generation } if generation == walk_gen_c),
        "Controller C UpdatePolicyInput at sequence=1 after TakeAuthority must succeed, got {pol_c:?}"
    );
}
