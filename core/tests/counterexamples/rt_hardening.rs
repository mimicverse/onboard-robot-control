// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Regression tests for:
//! 1. Unified policy-mode startup RT input freshness SSOT (`body.sample_ns` & `imu.sample_end_ns`
//!    matching `tick_rt`'s `adopt_budget_ns` deadline across `ChannelDriven` & `TimedProgram`).
//! 2. Sustained Yaw/Roll gimbal drift recovery (`GimbalDriftMonitor`) under continuous body
//!    stillness (`BodyObservation.still_since_ns`), bounded `< 3` recoveries, cooldown, and safety
//!    gate isolation.
//! 3. Encoder wrap snapshot passthrough (`joint_position_invalid_mask`, `joint_raw_position_word`)
//!    and fail-closed rejection on entry-gate, policy admission, and active policy execution.

use crate::harness::{PassPolicySlot, device_state, make_intent, make_kernel, rel};
use onboard_hardware_sdk::hal_rt::{
    ActuationMode, ChannelLeaseState, GimbalCmdKind, GimbalCmdOutcome, GimbalRunState,
    HAL_CAP_BODY_JOINTS, HAL_CAP_IMU, HalRtFrame, MAX_BODY_JOINTS, VALID_BODY_JOINT_MASK,
};
use onboard_robot_control_core::{
    CONTROL_PERIOD_NS, DEFAULT_ADOPT_BUDGET_NS, KernelIdentity, KernelPolicyCatalog,
    KernelTimingConfig, PolicySlotId, RegisteredPolicy, RegisteredPolicyKind, RobotKernel,
    StopPlan,
};
use onboard_robot_control_policy::{
    CompiledEntryGate, DeviceJointFeedbackView, EntryGate, EntryPoseSpec,
    body_observation_from_device,
};
use onboard_robot_control_sdk::{
    ControlErrorCode, ControlRequest, ControlResponse, GimbalCommandKind, GimbalControlSpec,
    ManualTarget, MotionMode, MotionPhase, PlaybackWaypoint, PolicyLaunchSpec, PolicyStepError,
    TerminationReason, monotonic_ns,
};
use std::{collections::BTreeMap, io, sync::Arc};

#[test]
fn start_policy_enforces_tick_rt_ssot_body_and_imu_freshness_across_channel_and_timed() {
    let r1 = rel(1, 0x91, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let budget = DEFAULT_ADOPT_BUDGET_NS;

    let try_start =
        |kernel: &mut onboard_robot_control_core::RobotKernel,
         hal: &mut onboard_hardware_sdk::hal_rt::HalRtChannel<crate::harness::MockHalTransport>,
         policy_id: &str| {
            kernel.handle_control_request(
                ControlRequest::StartPolicy {
                    intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                    spec: PolicyLaunchSpec {
                        policy_id: policy_id.into(),
                        entry_digest: [0x55; 32],
                        initial_input: None,
                        deadman_ttl_ms: None,
                        arm_safety_reflex: false,
                    },
                }
                .fenced(kernel.authority_epoch()),
                &table,
                now,
                hal,
            )
        };

    for policy_id in ["bipedal_walk", "timed_transition"] {
        // 1. Stale (age == adopt_budget_ns), zero, and future body.sample_ns MUST fail closed.
        for bad_body_ns in [0u64, now - budget, now + 1] {
            let mut dev = device_state(1, now, 0, 0.0);
            dev.body.sample_ns = bad_body_ns;
            kernel.observe_device_state_rt(&dev);
            let resp = try_start(&mut kernel, &mut hal, policy_id);
            assert!(
                matches!(
                    resp,
                    ControlResponse::Rejected {
                        code: ControlErrorCode::SafetyInhibited,
                        ..
                    }
                ),
                "{policy_id}: bad body.sample_ns={bad_body_ns} must reject SafetyInhibited, got {resp:?}"
            );
        }

        // 2. Invalid, zero, stale (age == adopt_budget_ns), inverted, and future IMU MUST fail closed.
        let bad_imu_cases: [fn(&mut onboard_hardware_sdk::hal_rt::DeviceState, u64, u64); 5] = [
            |d, _, _| {
                d.imu.valid = false;
            },
            |d, _, _| {
                d.imu.sample_start_ns = 0;
                d.imu.sample_end_ns = 0;
            },
            |d, now_ns, max_age| {
                d.imu.sample_end_ns = now_ns - max_age;
                d.imu.sample_start_ns = d.imu.sample_end_ns - 1_000_000;
            },
            |d, now_ns, _| {
                d.imu.sample_end_ns = now_ns + 1;
                d.imu.sample_start_ns = now_ns;
            },
            |d, now_ns, _| {
                d.imu.sample_start_ns = now_ns;
                d.imu.sample_end_ns = now_ns - 1;
            },
        ];
        for mutate_imu in bad_imu_cases {
            let mut dev = device_state(2, now, 0, 0.0);
            mutate_imu(&mut dev, now, budget);
            kernel.observe_device_state_rt(&dev);
            let resp = try_start(&mut kernel, &mut hal, policy_id);
            assert!(
                matches!(
                    resp,
                    ControlResponse::Rejected {
                        code: ControlErrorCode::SafetyInhibited,
                        ..
                    }
                ),
                "{policy_id}: invalid/stale IMU must reject SafetyInhibited, got {resp:?}"
            );
        }

        // 3. Exact fresh boundary (age == adopt_budget_ns - 1) succeeds and matches tick_rt!
        let mut fresh = device_state(3, now, 0, 0.0);
        fresh.body.sample_ns = now - budget + 1;
        fresh.imu.sample_end_ns = now - budget + 1;
        fresh.imu.sample_start_ns = fresh.imu.sample_end_ns - 1_000_000;
        kernel.observe_device_state_rt(&fresh);
        let ok = try_start(&mut kernel, &mut hal, policy_id);
        assert!(
            matches!(ok, ControlResponse::Accepted { .. }),
            "{policy_id}: age=adopt_budget-1 must be admitted, got {ok:?}"
        );
        let _ = kernel.handle_control_request(
            ControlRequest::Release {
                expected_generation: None,
            }
            .fenced(kernel.authority_epoch()),
            &table,
            now,
            &mut hal,
        );
    }
}

#[test]
fn kernel_gimbal_drift_monitor_recovers_yaw_and_roll_under_stillness_and_caps_below_three() {
    let r1 = rel(1, 0x92, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = 50_000_000_000u64;
    let mut slot = 1u64;

    let mut init = device_state(slot, now, 0, 0.0);
    init.gimbal.run_state = GimbalRunState::Running;
    init.gimbal.stop_confirmed = false;
    init.gimbal.valid_mask = 0x05; // Yaw + Roll measured (open-loop PWM Pitch)
    let _ = kernel.tick_rt(&init, now, &mut hal);

    // Authorize gimbal Move to [0.0, 0.0, 0.0].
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
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        mv_resp,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen,
        }
    );

    let still_since = now;
    let make_gimbal_dev = |slot: u64, t: u64, pos: [f32; 3]| {
        let mut d = device_state(slot, t, 0, 0.0);
        d.imu.still_since_ns = still_since;
        d.gimbal.run_state = GimbalRunState::Running;
        d.gimbal.stop_confirmed = false;
        d.gimbal.valid_mask = 0x05;
        d.gimbal.position_rad = pos;
        d.gimbal.commanded_rad = [0.0, 0.0, 0.0];
        d
    };

    // 1 s continuous stillness warm-up + 2 s sustained Yaw drift -> bounded Home #1.
    now += 1_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(&make_gimbal_dev(slot, now, [0.09, 0.0, 0.0]), now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Move
    );

    now += 2_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(&make_gimbal_dev(slot, now, [0.11, 0.0, 0.0]), now, &mut hal);
    let home1 = hal.transport().last_gimbal().unwrap();
    assert_eq!(home1.cmd, GimbalCmdKind::Home);
    assert_eq!(home1.header.generation, g_gen);

    // Complete recovery Home #1 -> KeepingAlive.
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let mut done1 = make_gimbal_dev(slot, now, [0.0, 0.0, 0.0]);
    done1.gimbal.cmd_slot = slot - 1;
    done1.gimbal.cmd_outcome = GimbalCmdOutcome::Completed;
    let _ = kernel.tick_rt(&done1, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::KeepAlive
    );

    // During 15 s cooldown: Roll drift MUST NOT trigger Home.
    now += 10_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(
        &make_gimbal_dev(slot, now, [0.0, 0.0, -0.10]),
        now,
        &mut hal,
    );
    now += 2_500_000_000;
    slot += 1;
    let _ = kernel.tick_rt(
        &make_gimbal_dev(slot, now, [0.0, 0.0, -0.12]),
        now,
        &mut hal,
    );
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::KeepAlive
    );

    // After 15 s cooldown: sustained Roll drift triggers Home #2.
    now += 3_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(
        &make_gimbal_dev(slot, now, [0.0, 0.0, -0.10]),
        now,
        &mut hal,
    );
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::KeepAlive
    );
    now += 2_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(
        &make_gimbal_dev(slot, now, [0.0, 0.0, -0.11]),
        now,
        &mut hal,
    );
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Home
    );

    // Complete recovery Home #2 -> KeepingAlive.
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let mut done2 = make_gimbal_dev(slot, now, [0.0, 0.0, 0.0]);
    done2.gimbal.cmd_slot = slot - 1;
    done2.gimbal.cmd_outcome = GimbalCmdOutcome::Completed;
    let _ = kernel.tick_rt(&done2, now, &mut hal);

    // After 2nd cooldown: 3rd consecutive recovery MUST be blocked (< 3).
    now += 16_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(&make_gimbal_dev(slot, now, [0.15, 0.0, 0.0]), now, &mut hal);
    now += 3_000_000_000;
    slot += 1;
    let _ = kernel.tick_rt(&make_gimbal_dev(slot, now, [0.16, 0.0, 0.0]), now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::KeepAlive,
        "consecutive drift recovery cap (< 3) must suppress 3rd unrecovered Home"
    );

    // Settling post-cooldown resets consecutive_recoveries, while E-Stop strictly preempts any drift recovery.
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let _ = kernel.tick_rt(&make_gimbal_dev(slot, now, [0.0, 0.0, 0.0]), now, &mut hal);
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let _ = kernel.tick_rt(&make_gimbal_dev(slot, now, [0.12, 0.0, 0.0]), now, &mut hal);
    now += 2_000_000_000;
    slot += 1;
    let mut estop_dev = make_gimbal_dev(slot, now, [0.15, 0.0, 0.0]);
    estop_dev.safety.estop_latched = true;
    estop_dev.safety.estop_epoch = 2;
    let _ = kernel.tick_rt(&estop_dev, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Stop,
        "E-Stop must unconditionally preempt gimbal drift recovery"
    );
}

#[test]
fn encoder_wrap_position_invalid_mask_passes_through_snapshot_and_fails_closed_on_policy() {
    let r1 = rel(1, 0x93, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();

    // 1. EntryGate + DeviceJointFeedbackView strictly rejects any joint with position_invalid_mask set
    //    (both with valid_mask bit cleared and defense-in-depth even if valid_mask bit were set).
    let joints: Vec<String> = (0..4).map(|i| format!("j{i}")).collect();
    let limits = vec![[-1.5, 1.5]; 4];
    let gate = EntryGate {
        poses: vec![EntryPoseSpec {
            seed: None,
            projected_gravity: [0.0, 0.0, -1.0],
            joint_positions_rad: Some(BTreeMap::from([
                ("j0".into(), 0.0),
                ("j1".into(), 0.0),
                ("j2".into(), 0.0),
                ("j3".into(), 0.0),
            ])),
            reset_joint_targets_rad: None,
        }],
        handoff_poses: Vec::new(),
        first_pose_only: true,
        max_joint_error_rad: 0.2,
        joint_rmse_rad: None,
        gravity_error_rad: 0.2,
        angular_speed_rad_per_s: Some(0.5),
    };
    let compiled = CompiledEntryGate::from_body_topology(&gate, &joints, Some(&limits), None)
        .expect("compile entry gate");
    let mut wrapped_dev = device_state(1, now, 0, 0.0);
    wrapped_dev.body.valid_mask = VALID_BODY_JOINT_MASK & !(1u32 << 2);
    wrapped_dev.body.position_invalid_mask = 1u32 << 2;
    wrapped_dev.body.raw_position_word[2] = 0xFFFF;
    let body_obs = body_observation_from_device(&wrapped_dev);
    let view = DeviceJointFeedbackView::new(&joints, &wrapped_dev, 4);
    assert_eq!(
        compiled.check_entry_ready_rt(&view, body_obs),
        Err(PolicyStepError::MissingObservation)
    );
    // Defense-in-depth even if an in-process caller left valid_mask bit set alongside position_invalid_mask.
    let mut overlap_dev = wrapped_dev;
    overlap_dev.body.valid_mask = VALID_BODY_JOINT_MASK;
    let overlap_view = DeviceJointFeedbackView::new(&joints, &overlap_dev, 4);
    assert_eq!(
        compiled.check_entry_ready_rt(&overlap_view, body_obs),
        Err(PolicyStepError::MissingObservation)
    );

    // 2. MotionSnapshot passes through joint_position_invalid_mask & joint_raw_position_word verbatim,
    //    and StartPolicy rejects fail-closed with SafetyInhibited.
    kernel.observe_device_state_rt(&wrapped_dev);
    let snap = kernel.build_motion_snapshot();
    assert_eq!(snap.joint_valid_mask, wrapped_dev.body.valid_mask);
    assert_eq!(snap.joint_position_invalid_mask, 1u32 << 2);
    assert_eq!(snap.joint_raw_position_word[2], 0xFFFF);

    let start_rej = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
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
    assert!(matches!(
        start_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // 3. Starting cleanly on valid feedback, then hitting encoder wrap mid-policy revokes SafetyFault!
    let clean = device_state(2, now, 0, 0.0);
    let _ = kernel.tick_rt(&clean, now, &mut hal);
    let start_ok = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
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
    assert!(matches!(start_ok, ControlResponse::Accepted { .. }));
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::Active);

    now += CONTROL_PERIOD_NS;
    let mut wrap_mid = device_state(3, now, VALID_BODY_JOINT_MASK, 0.0);
    wrap_mid.body.valid_mask = VALID_BODY_JOINT_MASK & !(1u32 << 5);
    wrap_mid.body.position_invalid_mask = 1u32 << 5;
    wrap_mid.body.raw_position_word[5] = 0xE001;
    let _ = kernel.tick_rt(&wrap_mid, now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
    let post_snap = kernel.build_motion_snapshot();
    assert_eq!(post_snap.joint_position_invalid_mask, 1u32 << 5);
    assert_eq!(post_snap.joint_raw_position_word[5], 0xE001);
}

#[test]
fn runtime_imu_staleness_revokes_active_policy_fail_closed() {
    let r1 = rel(1, 0x94, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let budget = DEFAULT_ADOPT_BUDGET_NS;

    let mut slot = 1u64;
    let cases: [fn(&mut onboard_hardware_sdk::hal_rt::DeviceState, u64, u64); 3] = [
        |d, _, _| {
            d.imu.valid = false;
        },
        |d, now_ns, max_age| {
            d.imu.sample_end_ns = now_ns - max_age;
            d.imu.sample_start_ns = d.imu.sample_end_ns - 1_000_000;
        },
        |d, now_ns, _| {
            d.imu.sample_end_ns = now_ns + 1;
            d.imu.sample_start_ns = now_ns;
        },
    ];
    for mutate_imu in cases {
        now += CONTROL_PERIOD_NS;
        slot += 1;
        let _ = kernel.tick_rt(&device_state(slot, now, 0, 0.0), now, &mut hal);
        let resp = kernel.handle_control_request(
            ControlRequest::StartPolicy {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                spec: PolicyLaunchSpec {
                    policy_id: "bipedal_walk".into(),
                    entry_digest: [0x55; 32],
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
        assert!(matches!(resp, ControlResponse::Accepted { .. }));
        assert_eq!(kernel.mode(), MotionMode::Policy);

        now += CONTROL_PERIOD_NS;
        slot += 1;
        let mut stale_imu = device_state(slot, now, VALID_BODY_JOINT_MASK, 0.0);
        mutate_imu(&mut stale_imu, now, budget);
        let _ = kernel.tick_rt(&stale_imu, now, &mut hal);
        assert_eq!(kernel.mode(), MotionMode::Standby);
        assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
        assert_eq!(
            hal.transport().last_actuation().unwrap().mode,
            ActuationMode::TorqueOff
        );
    }
}

#[test]
fn playback_handle_binds_boot_id_and_trajectory_digest_fail_closed() {
    let r1 = rel(1, 0x95, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);
    let ep = kernel.authority_epoch();

    let mk_prepare = |pos: f32, kp: Option<f32>| {
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: kp,
            kd_scale: Some(0.1),
            waypoints: vec![
                PlaybackWaypoint {
                    elapsed_ms: 0,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [0.0; MAX_BODY_JOINTS],
                },
                PlaybackWaypoint {
                    elapsed_ms: 100,
                    joint_mask: VALID_BODY_JOINT_MASK,
                    positions_rad: [pos; MAX_BODY_JOINTS],
                },
            ],
        }
        .fenced(ep)
    };

    let ControlResponse::PlaybackPrepared {
        boot_id: boot1,
        handle_id: h1,
        trajectory_digest: d1,
        ..
    } = kernel.handle_control_request(mk_prepare(0.2, Some(0.5)), &table, now, &mut hal)
    else {
        panic!("expected PlaybackPrepared 1");
    };
    let ControlResponse::PlaybackPrepared {
        boot_id: boot2,
        trajectory_digest: d2,
        ..
    } = kernel.handle_control_request(mk_prepare(0.2, Some(0.5)), &table, now, &mut hal)
    else {
        panic!("expected PlaybackPrepared 2");
    };
    let ControlResponse::PlaybackPrepared {
        trajectory_digest: d3,
        ..
    } = kernel.handle_control_request(mk_prepare(0.25, Some(0.5)), &table, now, &mut hal)
    else {
        panic!("expected PlaybackPrepared 3");
    };
    assert_eq!(boot1, kernel.boot_id());
    assert_eq!(boot2, kernel.boot_id());
    assert_eq!(d1.len(), 64);
    assert_eq!(d1, d2, "identical trajectory must produce identical digest");
    assert_ne!(d1, d3, "modified waypoint must produce distinct digest");

    // Empty and malformed digests reject InvalidRequest off-RT.
    for bad in ["", "not-a-hex-digest", "AABB"] {
        let rej = kernel.handle_control_request(
            ControlRequest::StartPlayback {
                intent: make_intent(boot1, kernel.generation(), r1),
                handle_id: h1,
                expected_trajectory_digest: bad.to_owned(),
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
    }

    // Wrong 64-hex digest rejects PlaybackHandleNotFound.
    let wrong_digest = kernel.handle_control_request(
        ControlRequest::StartPlayback {
            intent: make_intent(boot1, kernel.generation(), r1),
            handle_id: h1,
            expected_trajectory_digest: d3,
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        wrong_digest,
        ControlResponse::Rejected {
            code: ControlErrorCode::PlaybackHandleNotFound,
            ..
        }
    ));

    // Wrong boot_id rejects StaleGeneration.
    let wrong_boot = kernel.handle_control_request(
        ControlRequest::StartPlayback {
            intent: make_intent(boot1 ^ 1, kernel.generation(), r1),
            handle_id: h1,
            expected_trajectory_digest: d1.clone(),
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        wrong_boot,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));

    // Exact (boot_id, handle_id, trajectory_digest) succeeds.
    let ok = kernel.handle_control_request(
        ControlRequest::StartPlayback {
            intent: make_intent(boot1, kernel.generation(), r1),
            handle_id: h1,
            expected_trajectory_digest: d1,
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(ok, ControlResponse::Accepted { .. }));
}

#[test]
fn kernel_new_rejects_mismatched_or_zero_policy_approval_digest() {
    let r1 = rel(1, 0x96, 1);
    let joints: Vec<String> = (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect();
    let limits = vec![[-1.0, 1.0]; MAX_BODY_JOINTS];
    for bad_digest in [[0u8; 32], [0xEE; 32]] {
        let reg = RegisteredPolicy {
            policy_id: "walk".into(),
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
            approved_approval_digest: bad_digest,
            approved_catalog_generation: r1.catalog_generation,
            approved_entry_digest: [0x55; 32],
        };
        let err = RobotKernel::new(
            KernelIdentity {
                boot_id: 0x1234,
                hal_boot_id: 0xAA,
                active_release: r1,
                connection_epoch: 10,
                hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU,
                joint_names: joints.clone(),
                topology_sha256: [0x11; 32],
                calibration_sha256: [0x22; 32],
                resolved_limits_sha256: [0x33; 32],
                body_limits_rad: limits.clone(),
            },
            KernelPolicyCatalog {
                registered: vec![reg],
                worker_slots: vec![Arc::new(PassPolicySlot)],
                safety_reflex: None,
            },
            KernelTimingConfig::default(),
        )
        .err()
        .expect("mismatched/zero approved_approval_digest must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }
}

#[test]
fn take_authority_preserves_active_hal_gimbal_lease_renewal_against_real_channel_lease_state() {
    let r1 = rel(1, 0x97, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut lease = ChannelLeaseState::new();
    let lease_dur_ns = 100_000_000u64;
    let mut now = monotonic_ns();
    let mut slot = 1u64;

    let _ = kernel.tick_rt(&device_state(slot, now, 0, 0.0), now, &mut hal);
    let ep0 = kernel.authority_epoch();
    let g0 = kernel.gimbal_generation();

    // 1. Issue Home at g0 -> tick emits Home -> commit on real HWI SafetyLeaseState.
    assert_eq!(
        kernel.handle_control_request(
            ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: kernel.boot_id(),
                expected_gimbal_generation: g0,
                sequence: 1,
                cmd: GimbalCommandKind::Home,
                target_rad: [0.0; 3],
            })
            .fenced(ep0),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g0,
        }
    );
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let _ = kernel.tick_rt(&device_state(slot, now, 0, 0.0), now, &mut hal);
    let home_frame = hal.transport().last_gimbal().unwrap();
    assert_eq!(home_frame.cmd, GimbalCmdKind::Home);
    assert_eq!(home_frame.header.generation, g0);
    lease
        .validate_and_commit_actuation(
            home_frame.header.generation,
            home_frame.header.slot,
            now,
            home_frame.header.adopt_by_ns,
            lease_dur_ns,
        )
        .expect("HWI accepts Home");

    // 2. While OneShotAwaitingAck, body TakeAuthority bumps control-plane gimbal_generation to g1.
    //    Next KeepAlive MUST still renew the active HAL lease generation g0!
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep1,
        gimbal_generation: g1,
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
        panic!("expected AuthorityTaken 1");
    };
    assert_eq!(g1, g0 + 1);
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let mut homing = device_state(slot, now, 0, 0.0);
    homing.gimbal.run_state = GimbalRunState::Homing;
    homing.gimbal.stop_confirmed = false;
    homing.gimbal.cmd_slot = home_frame.header.slot;
    homing.gimbal.cmd_outcome = GimbalCmdOutcome::Pending;
    let _ = kernel.tick_rt(&homing, now, &mut hal);
    let ka1 = hal.transport().last_gimbal().unwrap();
    assert_eq!(ka1.cmd, GimbalCmdKind::KeepAlive);
    assert_eq!(ka1.header.generation, g0);
    lease
        .authorize_keep_alive(
            ka1.header.generation,
            ka1.header.slot,
            now,
            ka1.header.adopt_by_ns,
            lease_dur_ns,
        )
        .expect("HWI must accept KeepAlive renewing leased g0 during OneShotAwaitingAck after TakeAuthority");

    // 3. Home completes -> KeepingAlive { lease_generation: g0 }. Second TakeAuthority bumps to g2.
    //    KeepAlive STILL renews g0 cleanly!
    now += CONTROL_PERIOD_NS;
    slot += 1;
    let mut running = device_state(slot, now, 0, 0.0);
    running.gimbal.run_state = GimbalRunState::Running;
    running.gimbal.stop_confirmed = false;
    running.gimbal.cmd_slot = home_frame.header.slot;
    running.gimbal.cmd_outcome = GimbalCmdOutcome::Completed;
    let _ = kernel.tick_rt(&running, now, &mut hal);
    let ka2 = hal.transport().last_gimbal().unwrap();
    assert_eq!(ka2.cmd, GimbalCmdKind::KeepAlive);
    assert_eq!(ka2.header.generation, g0);
    lease
        .authorize_keep_alive(
            ka2.header.generation,
            ka2.header.slot,
            now,
            ka2.header.adopt_by_ns,
            lease_dur_ns,
        )
        .expect("HWI accepts KeepAlive after Home completes");

    let ControlResponse::AuthorityTaken {
        authority_epoch: ep2,
        gimbal_generation: g2,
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
        panic!("expected AuthorityTaken 2");
    };
    assert_eq!(g2, g1 + 1);
    now += CONTROL_PERIOD_NS;
    slot += 1;
    running.slot = slot;
    running.body.sample_ns = now;
    running.gimbal.sample_ns = now;
    let _ = kernel.tick_rt(&running, now, &mut hal);
    let ka3 = hal.transport().last_gimbal().unwrap();
    assert_eq!(ka3.cmd, GimbalCmdKind::KeepAlive);
    assert_eq!(ka3.header.generation, g0);
    lease
        .authorize_keep_alive(
            ka3.header.generation,
            ka3.header.slot,
            now,
            ka3.header.adopt_by_ns,
            lease_dur_ns,
        )
        .expect("HWI must accept KeepAlive renewing g0 in KeepingAlive after TakeAuthority");

    // 4. New controller sends Move at (ep2, g2) -> HAL lease advances monotonically to g2!
    assert_eq!(
        kernel.handle_control_request(
            ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: kernel.boot_id(),
                expected_gimbal_generation: g2,
                sequence: 1,
                cmd: GimbalCommandKind::Move,
                target_rad: [0.2, 0.0, 0.0],
            })
            .fenced(ep2),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g2,
        }
    );
    now += CONTROL_PERIOD_NS;
    slot += 1;
    running.slot = slot;
    running.body.sample_ns = now;
    running.gimbal.sample_ns = now;
    let _ = kernel.tick_rt(&running, now, &mut hal);
    let mv_frame = hal.transport().last_gimbal().unwrap();
    assert_eq!(mv_frame.cmd, GimbalCmdKind::Move);
    assert_eq!(mv_frame.header.generation, g2);
    lease
        .validate_and_commit_actuation(
            mv_frame.header.generation,
            mv_frame.header.slot,
            now,
            mv_frame.header.adopt_by_ns,
            lease_dur_ns,
        )
        .expect("HWI advances active lease monotonically to g2 on new Move");

    // 5. Orderly Stop after Move succeeds cleanly against HWI lease.
    assert_eq!(
        kernel.handle_control_request(
            ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: 0,
                expected_gimbal_generation: g2,
                sequence: 0,
                cmd: GimbalCommandKind::Stop,
                target_rad: [0.0; 3],
            }),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g2 + 1,
        }
    );
    now += CONTROL_PERIOD_NS;
    slot += 1;
    running.slot = slot;
    running.body.sample_ns = now;
    running.gimbal.sample_ns = now;
    let _ = kernel.tick_rt(&running, now, &mut hal);
    let stop_frame = hal.transport().last_gimbal().unwrap();
    assert_eq!(stop_frame.cmd, GimbalCmdKind::Stop);
    lease
        .apply_orderly_stop(stop_frame.header.generation, stop_frame.header.slot)
        .expect("HWI accepts orderly Stop");
    let _ = ep1;
}

#[test]
fn manual_and_playback_enforce_body_freshness_encoder_wrap_anti_jump_and_safe_stop() {
    let r1 = rel(1, 0x98, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let budget = DEFAULT_ADOPT_BUDGET_NS;
    let ep = kernel.authority_epoch();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let ControlResponse::PlaybackPrepared {
        handle_id,
        trajectory_digest,
        ..
    } = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: Some(1.0),
            kd_scale: Some(0.1),
            waypoints: vec![
                PlaybackWaypoint {
                    elapsed_ms: 0,
                    joint_mask: 0x03,
                    positions_rad: [0.0; MAX_BODY_JOINTS],
                },
                PlaybackWaypoint {
                    elapsed_ms: 200,
                    joint_mask: 0x03,
                    positions_rad: [0.4; MAX_BODY_JOINTS],
                },
            ],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected PlaybackPrepared");
    };

    // (a) Stale body feedback and encoder wrap on requested axis reject StartManual & StartPlayback.
    let mut stale_dev = device_state(2, now, 0, 0.0);
    stale_dev.body.sample_ns = now - budget;
    let mut wrap_dev = device_state(3, now, 0, 0.0);
    wrap_dev.body.position_invalid_mask = 1u32 << 1;
    wrap_dev.body.valid_mask &= !(1u32 << 1);
    for bad_dev in [stale_dev, wrap_dev] {
        kernel.observe_device_state_rt(&bad_dev);
        let m_rej = kernel.handle_control_request(
            ControlRequest::StartManual {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.2; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        );
        assert!(matches!(
            m_rej,
            ControlResponse::Rejected {
                code: ControlErrorCode::SafetyInhibited,
                ..
            }
        ));
        let pb_rej = kernel.handle_control_request(
            ControlRequest::StartPlayback {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                handle_id,
                expected_trajectory_digest: trajectory_digest.clone(),
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        );
        assert!(matches!(
            pb_rej,
            ControlResponse::Rejected {
                code: ControlErrorCode::SafetyInhibited,
                ..
            }
        ));
    }

    // (b) Stale feedback outage during active Playback revokes immediately (no waypoint jump!).
    let _ = kernel.tick_rt(&device_state(4, now, 0, 0.0), now, &mut hal);
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartPlayback {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                handle_id,
                expected_trajectory_digest: trajectory_digest.clone(),
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&device_state(5, now, 0x03, 0.0), now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Playback);

    now += 200_000_000;
    let mut outage_dev = device_state(6, now, 0x03, 0.0);
    outage_dev.body.sample_ns = now - budget;
    let _ = kernel.tick_rt(&outage_dev, now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
    assert_eq!(
        hal.transport().last_actuation().unwrap().mode,
        ActuationMode::TorqueOff
    );

    // (c) Manual Stop when feedback is stale or an active axis is invalid fails closed (TorqueOff)
    //     instead of preserving the old moving target.
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&device_state(7, now, 0, 0.0), now, &mut hal);
    let ControlResponse::Accepted { generation: m_gen } = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.3; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("expected StartManual Accepted");
    };
    // Advance clock past adopt_budget without a fresh HAL frame -> Stop MUST fail closed!
    let stop_stale = kernel.handle_control_request(
        ControlRequest::Stop {
            expected_generation: Some(m_gen),
        }
        .fenced(ep),
        &table,
        now + budget,
        &mut hal,
    );
    assert!(matches!(stop_stale, ControlResponse::Accepted { .. }));
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.phase(), MotionPhase::Idle);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
}

#[test]
fn mismatched_device_epoch_revokes_motion_and_never_corrupts_snapshot() {
    let r1 = rel(1, 0x99, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);
    let ep = kernel.authority_epoch();
    let bound_snap = kernel.build_motion_snapshot();

    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartManual {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.15; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));

    // Spoofed hal_boot_id on tick_rt revokes motion and never corrupts snapshot epoch or slot.
    now += CONTROL_PERIOD_NS;
    let mut bad_boot = device_state(99, now, 0x03, 0.0);
    bad_boot.epoch.hal_boot_id ^= 0xFF;
    let out = kernel.tick_rt(&bad_boot, now, &mut hal);
    assert!(!out.body_frame_sent);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
    let post = kernel.build_motion_snapshot();
    assert_eq!(post.hal_boot_id, bound_snap.hal_boot_id);
    assert_eq!(post.connection_epoch, bound_snap.connection_epoch);
    assert_eq!(post.slot, 1);

    // Spoofed connection_epoch on observe_safety_only_rt & handle_clear_estop_rt also fails closed.
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&device_state(2, now, 0, 0.0), now, &mut hal);
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartManual {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.15; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    let mut bad_conn = device_state(100, now, 0x03, 0.0);
    bad_conn.epoch.connection_epoch = bound_snap.connection_epoch + 1;
    kernel.observe_safety_only_rt(&bad_conn, now);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
    // P2: revoke_all_on_fault_rt immediately refreshes rt_snapshot so no pre-revoke state leaks!
    let refreshed_rt = kernel.rt_snapshot();
    assert_eq!(refreshed_rt.mode, MotionMode::Standby);
    assert_eq!(refreshed_rt.phase, MotionPhase::Idle);
    assert_eq!(
        refreshed_rt.termination_reason,
        TerminationReason::SafetyFault
    );

    hal.transport_mut()
        .rx_queue
        .push_back(HalRtFrame::DeviceState(bad_conn));
    let clear_rej = kernel.handle_control_request(
        ControlRequest::ClearEStop {
            expected_estop_epoch: 1,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        clear_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));
}

#[test]
fn backlog_drain_transient_invalid_frame_revokes_playback_and_duplicate_slot_resets_settling() {
    let r1 = rel(1, 0x9A, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let budget = DEFAULT_ADOPT_BUDGET_NS;
    let ep = kernel.authority_epoch();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let ControlResponse::PlaybackPrepared {
        handle_id,
        trajectory_digest,
        ..
    } = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: Some(1.0),
            kd_scale: Some(0.1),
            waypoints: vec![
                PlaybackWaypoint {
                    elapsed_ms: 0,
                    joint_mask: 0x03,
                    positions_rad: [0.0; MAX_BODY_JOINTS],
                },
                PlaybackWaypoint {
                    elapsed_ms: 200,
                    joint_mask: 0x03,
                    positions_rad: [0.4; MAX_BODY_JOINTS],
                },
            ],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    )
    else {
        panic!("expected PlaybackPrepared");
    };

    // P1-15: Multi-frame backlog drain where intermediate frame has transient encoder wrap OR
    // stale timestamp while final frame recovers MUST revoke active Playback fail-closed!
    let mut slot = 2u64;
    for transient_stale in [false, true] {
        now += CONTROL_PERIOD_NS;
        let _ = kernel.tick_rt(&device_state(slot, now, 0, 0.0), now, &mut hal);
        slot += 1;
        assert!(matches!(
            kernel.handle_control_request(
                ControlRequest::StartPlayback {
                    intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                    handle_id,
                    expected_trajectory_digest: trajectory_digest.clone(),
                }
                .fenced(ep),
                &table,
                now,
                &mut hal,
            ),
            ControlResponse::Accepted { .. }
        ));
        now += CONTROL_PERIOD_NS;
        let _ = kernel.tick_rt(&device_state(slot, now, 0x03, 0.0), now, &mut hal);
        slot += 1;
        assert_eq!(kernel.mode(), MotionMode::Playback);

        // Simulate 2 queued frames drained at `now + 120ms`: intermediate frame lost validity,
        // final frame recovered -> intermediate observe_safety_only_rt MUST revoke Playback!
        now += 120_000_000;
        let mut mid = device_state(slot, now, 0x03, 0.0);
        slot += 1;
        if transient_stale {
            mid.body.sample_ns = now - budget;
        } else {
            mid.body.valid_mask &= !(1u32 << 1);
            mid.body.position_invalid_mask = 1u32 << 1;
        }
        let recovered = device_state(slot, now, 0x03, 0.0);
        slot += 1;

        kernel.observe_safety_only_rt(&mid, now);
        assert_eq!(kernel.mode(), MotionMode::Standby);
        assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);

        let _ = kernel.tick_rt(&recovered, now, &mut hal);
        assert_eq!(kernel.mode(), MotionMode::Standby);
        assert_eq!(
            hal.transport().last_actuation().unwrap().mode,
            ActuationMode::TorqueOff
        );
    }

    // P1-15 (Manual): Intermediate backlog frame that is BOTH stale AND encoder-invalid MUST
    // revoke active Manual fail-closed even when the final frame recovers!
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&device_state(slot, now, 0, 0.0), now, &mut hal);
    slot += 1;
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::StartManual {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.2; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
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
    let _ = kernel.tick_rt(&device_state(slot, now, 0x03, 0.0), now, &mut hal);
    slot += 1;
    assert_eq!(kernel.mode(), MotionMode::Manual);

    now += CONTROL_PERIOD_NS;
    let mut stale_wrapped_mid = device_state(slot, now, 0x03, 0.0);
    slot += 1;
    stale_wrapped_mid.body.sample_ns = now - budget;
    stale_wrapped_mid.body.valid_mask &= !(1u32 << 1);
    stale_wrapped_mid.body.position_invalid_mask = 1u32 << 1;
    let recovered_manual = device_state(slot, now, 0x03, 0.0);
    slot += 1;

    kernel.observe_safety_only_rt(&stale_wrapped_mid, now);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);
    let _ = kernel.tick_rt(&recovered_manual, now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(
        hal.transport().last_actuation().unwrap().mode,
        ActuationMode::TorqueOff
    );

    // P1-14: Duplicate/regressed HAL slot routed through `observe_duplicate_or_regressed_slot_rt`
    // MUST reset consecutive physical settling streak (never settling early!).
    // `make_kernel` configures `settle_consecutive_slots = 2`.
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&device_state(slot, now, 0, 0.0), now, &mut hal);
    slot += 1;
    let ControlResponse::Accepted { generation: m_gen } = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.1; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("expected StartManual Accepted");
    };
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::Stop {
                expected_generation: Some(m_gen),
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));
    assert_eq!(kernel.phase(), MotionPhase::Stopping);

    // Emit stop frame on `slot`, then adopt and count 1 settled slot (`streak = 1 < 2`).
    now += CONTROL_PERIOD_NS;
    let _ = kernel.tick_rt(&device_state(slot, now, 0x03, 0.0), now, &mut hal);
    slot += 1;
    now += CONTROL_PERIOD_NS;
    let mut d1 = device_state(slot, now, 0x03, 0.0);
    d1.output.output_generation = m_gen;
    let _ = kernel.tick_rt(&d1, now, &mut hal);
    slot += 1;
    assert_eq!(kernel.phase(), MotionPhase::Stopping);

    // Inject duplicate slot (`slot - 1`) via production duplicate-slot handler -> resets streak to 0!
    let mut dup = device_state(slot - 1, now, 0x03, 0.0);
    dup.output.output_generation = m_gen;
    kernel.observe_duplicate_or_regressed_slot_rt(&dup, now);
    assert_eq!(kernel.phase(), MotionPhase::Stopping);

    // 1st consecutive settled slot AFTER the duplicate MUST stay Stopping (`streak = 1 < 2`),
    // proving the duplicate reset the prior streak!
    now += CONTROL_PERIOD_NS;
    let mut d2 = device_state(slot, now, 0x03, 0.0);
    d2.output.output_generation = m_gen;
    let _ = kernel.tick_rt(&d2, now, &mut hal);
    slot += 1;
    assert_eq!(kernel.phase(), MotionPhase::Stopping);

    // 2nd consecutive fresh settled slot AFTER the duplicate completes settling cleanly!
    now += CONTROL_PERIOD_NS;
    let mut final_d = device_state(slot, now, 0x03, 0.0);
    final_d.output.output_generation = m_gen;
    let _ = kernel.tick_rt(&final_d, now, &mut hal);
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
}
