// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Authority CAS, `MotionPhase` write gating, physical settling, E-Stop / `ClearEStop`,
//! mask-shrink readback, and 3-state gimbal invariants.

use crate::harness::{device_state, make_intent, make_kernel, rel};
use onboard_hardware_sdk::hal_rt::{
    ActuationMode, GimbalCmdKind, GimbalCmdOutcome, GimbalRunState, HalRtFrame, MAX_BODY_JOINTS,
    VALID_BODY_JOINT_MASK,
};
use onboard_robot_control_sdk::{
    ControlErrorCode, ControlRequest, ControlResponse, GimbalCommandKind, GimbalControlSpec,
    ManualTarget, MotionMode, MotionPhase, PolicyLaunchSpec, SkillChannelValue, SkillInput,
    TerminationReason, monotonic_ns,
};

#[test]
fn once_authorized_runs_indefinitely_without_heartbeats_and_cas_fences_stale_intents() {
    let r1 = rel(1, 0xA1, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let d0 = device_state(1, now, 0, 0.0);
    let _ = kernel.tick_rt(&d0, now, &mut hal);

    let ep = kernel.authority_epoch();
    let g0 = kernel.generation();
    let stale_intent = make_intent(kernel.boot_id(), g0, r1);
    let resp = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: stale_intent,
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
    let ControlResponse::Accepted { generation: g1 } = resp else {
        panic!("expected Accepted, got {resp:?}");
    };
    assert_eq!(g1, g0 + 1);

    // Sustain 200 ticks (4 seconds) with ZERO heartbeats or renewals.
    for slot in 2..=201u64 {
        now += 20_000_000;
        let d = device_state(slot, now, 0x03, 0.0);
        let out = kernel.tick_rt(&d, now, &mut hal);
        assert!(out.body_frame_sent);
        assert_eq!(kernel.mode(), MotionMode::Manual);
        assert_eq!(kernel.phase(), MotionPhase::Active);
    }
    let last = hal.transport().last_actuation().unwrap();
    assert_eq!(last.mode, ActuationMode::HoldPosition);
    assert_eq!(last.header.generation, g1);

    // Replaying the exact same StartIntent MUST fail CAS (`expected_generation == g0 != g1`).
    let replay = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: stale_intent,
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.0; MAX_BODY_JOINTS],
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
        replay,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));

    // Idle E-Stop must bump generation to fence any StartIntent frozen beforehand.
    let _ = kernel.handle_control_request(
        ControlRequest::Release {
            expected_generation: Some(g1),
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    let g_idle = kernel.generation();
    let frozen_before_estop = make_intent(kernel.boot_id(), g_idle, r1);
    now += 20_000_000;
    let mut estop_dev = device_state(202, now, 0, 0.0);
    estop_dev.safety.estop_latched = true;
    estop_dev.safety.estop_epoch = 2;
    let _ = kernel.tick_rt(&estop_dev, now, &mut hal);
    now += 20_000_000;
    let mut cleared_dev = device_state(203, now, 0, 0.0);
    cleared_dev.safety.estop_epoch = 2;
    let _ = kernel.tick_rt(&cleared_dev, now, &mut hal);
    assert!(kernel.generation() > g_idle);

    let after_estop = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: frozen_before_estop,
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.0; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(kernel.authority_epoch()),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        after_estop,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));
}

#[test]
fn motion_phase_write_gating_sequence_watermark_and_physical_settling() {
    let r1 = rel(1, 0xB2, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let ep = kernel.authority_epoch();
    let ControlResponse::Accepted { generation: g1 } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
                initial_input: Some(SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 20,
                    }],
                }),
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartPolicy failed");
    };

    // Strict monotonic sequence watermark: seq 0 rejected, seq 2 accepted, seq 2 & seq 1 rejected.
    for (seq, expect_ok) in [(0, false), (2, true), (2, false), (1, false), (3, true)] {
        let r = kernel.handle_control_request(
            ControlRequest::UpdatePolicyInput {
                expected_boot_id: kernel.boot_id(),
                generation: g1,
                sequence: seq,
                input: SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 20,
                    }],
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        );
        if expect_ok {
            assert!(matches!(r, ControlResponse::Accepted { .. }));
        } else {
            assert!(matches!(
                r,
                ControlResponse::Rejected {
                    code: ControlErrorCode::SequenceViolation,
                    ..
                }
            ));
        }
    }

    // Stop transitions to Stopping & bumps generation; ALL external writes are immediately closed
    // even if retried with the bumped generation and a higher sequence.
    let ControlResponse::Accepted { generation: g_stop } = kernel.handle_control_request(
        ControlRequest::Stop {
            expected_generation: Some(g1),
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("Stop failed");
    };
    assert_eq!(g_stop, g1 + 1);
    assert_eq!(kernel.phase(), MotionPhase::Stopping);

    for try_gen in [g1, g_stop] {
        let r = kernel.handle_control_request(
            ControlRequest::UpdatePolicyInput {
                expected_boot_id: kernel.boot_id(),
                generation: try_gen,
                sequence: 99,
                input: SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 0,
                    }],
                },
            }
            .fenced(ep),
            &table,
            now,
            &mut hal,
        );
        assert!(matches!(
            r,
            ControlResponse::Rejected {
                code: ControlErrorCode::HoldSettledRevival,
                ..
            }
        ));
    }

    // Ramp vx (20 ticks -> 10 -> 0 in 2 ticks at 500 ticks/s^2 = 10 ticks/tick), send zero frame,
    // adopt on next slot, then settle across 2 consecutive low-velocity fresh slots -> HoldSettled.
    for slot in 2..=8u64 {
        now += 20_000_000;
        let mut d = device_state(slot, now, VALID_BODY_JOINT_MASK, 0.01);
        d.output.output_generation = g1;
        let _ = kernel.tick_rt(&d, now, &mut hal);
    }
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
}

#[test]
fn cancel_only_policy_rejects_stop_without_mutating_generation() {
    let r1 = rel(1, 0xC3, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let ep = kernel.authority_epoch();
    let ControlResponse::Accepted { generation: g1 } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "timed_transition".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartPolicy timed_transition failed");
    };

    let stop_rej = kernel.handle_control_request(
        ControlRequest::Stop {
            expected_generation: Some(g1),
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        stop_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::StopNotAuthorized,
            current_generation,
            ..
        } if current_generation == g1
    ));
    assert_eq!(kernel.generation(), g1);
    assert_eq!(kernel.phase(), MotionPhase::Active);

    // Release immediately revokes to Standby/Released.
    let rel_ok = kernel.handle_control_request(
        ControlRequest::Release {
            expected_generation: Some(g1),
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(rel_ok, ControlResponse::Accepted { .. }));
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::Released);
}

#[test]
fn three_state_gimbal_is_independent_of_body_and_stop_bypasses_safety_gates() {
    let r1 = rel(1, 0xD4, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    // Start body manual motion first.
    let ep = kernel.authority_epoch();
    let ControlResponse::Accepted {
        generation: body_gen,
    } = kernel.handle_control_request(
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
    )
    else {
        panic!("StartManual failed");
    };
    let g_gen0 = kernel.gimbal_generation();

    // Premature Move while Stopped is rejected without bumping body generation.
    let premature = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen0,
            sequence: 1,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.1, 0.0, 0.0],
        })
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        premature,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));
    assert_eq!(kernel.generation(), body_gen);

    // Home -> emitted once on slot 2 -> KeepAlive while Homing -> Running -> Move streams at 50 Hz.
    let home = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen0,
            sequence: 1,
            cmd: GimbalCommandKind::Home,
            target_rad: [0.0; 3],
        })
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        home,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0
        }
    );

    now += 20_000_000;
    let _ = kernel.tick_rt(&device_state(2, now, 0x03, 0.0), now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Home
    );

    // While Home is still Pending/Homing, next tick sends KeepAlive and blocks concurrent Move.
    now += 20_000_000;
    let mut homing_dev = device_state(3, now, 0x03, 0.0);
    homing_dev.gimbal.run_state = GimbalRunState::Homing;
    homing_dev.gimbal.stop_confirmed = false;
    homing_dev.gimbal.cmd_slot = 2;
    homing_dev.gimbal.cmd_outcome = GimbalCmdOutcome::Pending;
    let _ = kernel.tick_rt(&homing_dev, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::KeepAlive
    );

    // HAL finishes Home + internal body binding -> reports Running + Completed for cmd_slot = 2.
    now += 20_000_000;
    let mut running_dev = device_state(4, now, 0x03, 0.0);
    running_dev.gimbal.run_state = GimbalRunState::Running;
    running_dev.gimbal.stop_confirmed = false;
    running_dev.gimbal.cmd_slot = 2;
    running_dev.gimbal.cmd_outcome = GimbalCmdOutcome::Completed;
    let _ = kernel.tick_rt(&running_dev, now, &mut hal);

    let mv = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen0,
            sequence: 2,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.25, -0.1, 0.0],
        })
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        mv,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0
        }
    );
    now += 20_000_000;
    running_dev.slot = 5;
    running_dev.body.sample_ns = now;
    running_dev.gimbal.sample_ns = now;
    let _ = kernel.tick_rt(&running_dev, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Move
    );

    // Gimbal Stop MUST be admitted above safety/boot_id gates, latch 1-tick emission, and NEVER
    // disturb body actuation!
    let stop_g = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: 0,
            expected_gimbal_generation: g_gen0,
            sequence: 3,
            cmd: GimbalCommandKind::Stop,
            target_rad: [0.0; 3],
        }),
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        stop_g,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0 + 1
        }
    );
    assert_eq!(kernel.mode(), MotionMode::Manual);
    assert_eq!(kernel.generation(), body_gen);

    // Ordinary command blocked until StopLatched actually transmits on an RT tick.
    let blocked_by_latch = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen0 + 1,
            sequence: 1,
            cmd: GimbalCommandKind::Home,
            target_rad: [0.0; 3],
        })
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        blocked_by_latch,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    now += 20_000_000;
    running_dev.slot = 6;
    running_dev.body.sample_ns = now;
    running_dev.gimbal.sample_ns = now;
    let _ = kernel.tick_rt(&running_dev, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Stop
    );
    assert_eq!(kernel.mode(), MotionMode::Manual);
}

#[test]
fn mask_shrink_readback_fault_and_emergency_stop_wouldblock_retry_and_clear_estop() {
    let r1 = rel(1, 0xE5, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    let ep = kernel.authority_epoch();
    let ControlResponse::Accepted { generation: g1 } = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: 0x07,
                target_rad: [0.0; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartManual failed");
    };
    now += 20_000_000;
    let _ = kernel.tick_rt(&device_state(2, now, 0x07, 0.0), now, &mut hal);

    // Shrink active mask 0x07 -> 0x03; if HAL later reports verified output for 0x03 while bit 2
    // remains energized (`torque_on_mask == 0x07`), kernel MUST fault fail-closed.
    let _ = kernel.handle_control_request(
        ControlRequest::UpdateManual {
            expected_boot_id: kernel.boot_id(),
            generation: g1,
            sequence: 1,
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.0; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    now += 20_000_000;
    let _ = kernel.tick_rt(&device_state(3, now, 0x07, 0.0), now, &mut hal);
    now += 20_000_000;
    let mut bad_readback = device_state(4, now, 0x07, 0.0);
    bad_readback.output.slot = 4;
    bad_readback.output.output_generation = g1;
    let _ = kernel.tick_rt(&bad_readback, now, &mut hal);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.termination_reason(), TerminationReason::SafetyFault);

    // EmergencyStop hitting WouldBlock MUST latch and retry on next RT tick, blocking ClearEStop
    // until HAL confirms latch.
    hal.transport_mut().fail_send_would_block = true;
    let estop_resp = kernel.handle_control_request(
        ControlRequest::EmergencyStop {
            trip_id: 501,
            reason_code: 1,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(estop_resp, ControlResponse::Accepted { .. }));
    let clear_while_pending = kernel.handle_control_request(
        ControlRequest::ClearEStop {
            expected_estop_epoch: 1,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        clear_while_pending,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    hal.transport_mut().fail_send_would_block = false;
    now += 20_000_000;
    let _ = kernel.tick_rt(&device_state(5, now, 0, 0.0), now, &mut hal);
    assert!(hal.transport().sent.iter().any(|f| matches!(
        f,
        HalRtFrame::EmergencyTrip(t) if t.trip_id == 501
    )));

    // Queue HAL confirmation of E-Stop latch on rx_queue; ClearEStop drains pre-clear frames,
    // validates epoch, and forwards ClearEStop cleanly.
    now += 20_000_000;
    let mut latched = device_state(6, now, 0, 0.0);
    latched.safety.estop_latched = true;
    latched.safety.estop_epoch = 2;
    latched.safety.last_estop_trip_id = 501;
    hal.transport_mut()
        .rx_queue
        .push_back(HalRtFrame::DeviceState(latched));
    let clear_ok = kernel.handle_control_request(
        ControlRequest::ClearEStop {
            expected_estop_epoch: 2,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(clear_ok, ControlResponse::Accepted { .. }));
    assert!(hal.transport().sent.iter().any(|f| matches!(
        f,
        HalRtFrame::ClearEStop(c) if c.expected_estop_epoch == 2
    )));
}

#[test]
fn take_authority_bumps_epoch_and_fences_stale_ordinary_writes_while_gimbal_stop_bypasses() {
    let r1 = rel(1, 0xF1, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let d0 = device_state(1, now, 0, 0.0);
    let _ = kernel.tick_rt(&d0, now, &mut hal);

    let snap0 = kernel.build_motion_snapshot();
    let ep0 = snap0.authority_epoch;
    assert_eq!(ep0, 1);

    // Even at initial authority_epoch == 1, bare unfenced ordinary writes MUST fail closed!
    let bare_epoch1 = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.1; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        bare_epoch1,
        ControlResponse::Rejected {
            code: ControlErrorCode::AuthorityEpochMismatch,
            ..
        }
    ));

    // Controller A starts Manual motion fenced with ep0 and updates target cleanly before takeover.
    let ControlResponse::Accepted { generation: g_a } = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.1; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        }
        .fenced(ep0),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("expected Controller A StartManual Accepted");
    };
    let g_gimbal_before = kernel.gimbal_generation();
    assert!(matches!(
        kernel.handle_control_request(
            ControlRequest::UpdateManual {
                expected_boot_id: kernel.boot_id(),
                generation: g_a,
                sequence: 1,
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.2; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }
            .fenced(ep0),
            &table,
            now,
            &mut hal,
        ),
        ControlResponse::Accepted { .. }
    ));

    // Controller B TakeAuthority bumps authority_epoch, motion generation, AND gimbal_generation.
    let take_resp = kernel.handle_control_request(
        ControlRequest::TakeAuthority {
            expected_boot_id: kernel.boot_id(),
        },
        &table,
        now,
        &mut hal,
    );
    let ControlResponse::AuthorityTaken {
        authority_epoch: ep1,
        generation: g_after_take,
        gimbal_generation: g_gimbal_after_take,
    } = take_resp
    else {
        panic!("expected AuthorityTaken, got {take_resp:?}");
    };
    assert_eq!(ep1, ep0 + 1);
    assert_eq!(g_after_take, g_a + 1);
    assert_eq!(g_gimbal_after_take, g_gimbal_before + 1);
    assert_eq!(kernel.build_motion_snapshot().authority_epoch, ep1);

    // P0-01 Counterexample 1: Unwrapped stale UpdateManual from Controller A MUST be rejected!
    let unwrapped_update = kernel.handle_control_request(
        ControlRequest::UpdateManual {
            expected_boot_id: kernel.boot_id(),
            generation: g_a,
            sequence: 2,
            target: ManualTarget {
                joint_mask: 0x03,
                target_rad: [0.5; MAX_BODY_JOINTS],
                kp_scale: [1.0; MAX_BODY_JOINTS],
                kd_scale: [1.0; MAX_BODY_JOINTS],
            },
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        unwrapped_update,
        ControlResponse::Rejected {
            code: ControlErrorCode::AuthorityEpochMismatch,
            ..
        }
    ));

    // P0-01 Counterexample 2: Even Fenced with ep1, Controller A's old generation g_a MUST fail!
    let fenced_old_gen = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep1,
            request: Box::new(ControlRequest::UpdateManual {
                expected_boot_id: kernel.boot_id(),
                generation: g_a,
                sequence: 2,
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.5; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        fenced_old_gen,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));

    // P0-01 Counterexample 3: Unwrapped Release(None) and Stop(None) MUST be rejected after TakeAuthority!
    for req in [
        ControlRequest::Release {
            expected_generation: None,
        },
        ControlRequest::Stop {
            expected_generation: None,
        },
    ] {
        let rej = kernel.handle_control_request(req, &table, now, &mut hal);
        assert!(matches!(
            rej,
            ControlResponse::Rejected {
                code: ControlErrorCode::AuthorityEpochMismatch,
                ..
            }
        ));
    }
    assert_eq!(kernel.mode(), MotionMode::Manual);
    assert_eq!(kernel.phase(), MotionPhase::Active);

    // P0-01 Counterexample 4: Stale gimbal generation MUST also be rejected after TakeAuthority!
    let stale_gimbal_home = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep1,
            request: Box::new(ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: kernel.boot_id(),
                expected_gimbal_generation: g_gimbal_before,
                sequence: 1,
                cmd: GimbalCommandKind::Home,
                target_rad: [0.0; 3],
            })),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        stale_gimbal_home,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));

    // Stale Fenced StartManual carrying ep0 MUST fail at RT adoption with AuthorityEpochMismatch.
    let stale_start = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep0,
            request: Box::new(ControlRequest::StartManual {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.1; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        stale_start,
        ControlResponse::Rejected {
            code: ControlErrorCode::AuthorityEpochMismatch,
            ..
        }
    ));

    // Fresh Fenced StartManual carrying ep1 and new generation succeeds.
    let fresh_start = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep1,
            request: Box::new(ControlRequest::StartManual {
                intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
                target: ManualTarget {
                    joint_mask: 0x03,
                    target_rad: [0.1; MAX_BODY_JOINTS],
                    kp_scale: [1.0; MAX_BODY_JOINTS],
                    kd_scale: [1.0; MAX_BODY_JOINTS],
                },
            }),
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(fresh_start, ControlResponse::Accepted { .. }));

    // Gimbal Stop MUST bypass stale authority_epoch fencing AND work unwrapped (safety invariant).
    let g_gen0 = kernel.gimbal_generation();
    let stop_bypass = kernel.handle_control_request(
        ControlRequest::Fenced {
            expected_authority_epoch: ep0,
            request: Box::new(ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: 0,
                expected_gimbal_generation: g_gen0,
                sequence: 1,
                cmd: GimbalCommandKind::Stop,
                target_rad: [0.0; 3],
            })),
        },
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        stop_bypass,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0 + 1
        }
    );
    let unwrapped_gimbal_stop = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: 0,
            expected_gimbal_generation: g_gen0 + 1,
            sequence: 1,
            cmd: GimbalCommandKind::Stop,
            target_rad: [0.0; 3],
        }),
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        unwrapped_gimbal_stop,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0 + 2
        }
    );
}

#[test]
fn continuous_policy_deadman_ttl_transitions_to_hold_settled_and_cancel_only_never_faults() {
    let r1 = rel(1, 0xF2, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    // 1. Continuous rate-stoppable policy armed with deadman_ttl_ms = 60ms.
    let ep = kernel.authority_epoch();
    let ControlResponse::Accepted { generation: g1 } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
                initial_input: Some(SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 20,
                    }],
                }),
                deadman_ttl_ms: Some(60),
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartPolicy bipedal_walk failed");
    };

    // Keep renewing with UpdatePolicyInput at +40ms -> stays Active!
    now += 40_000_000;
    let _ = kernel.tick_rt(
        &device_state(2, now, VALID_BODY_JOINT_MASK, 0.05),
        now,
        &mut hal,
    );
    assert_eq!(kernel.phase(), MotionPhase::Active);
    let renew = kernel.handle_control_request(
        ControlRequest::UpdatePolicyInput {
            expected_boot_id: kernel.boot_id(),
            generation: g1,
            sequence: 1,
            input: SkillInput {
                channels: vec![SkillChannelValue {
                    channel_id: "vx".into(),
                    value_ticks: 20,
                }],
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(renew, ControlResponse::Accepted { .. }));

    // Stop renewing -> exceed 60ms TTL -> MUST transition to Stopping -> HoldSettled (NOT Standby!).
    for slot in 3..=14u64 {
        now += 20_000_000;
        let mut d = device_state(slot, now, VALID_BODY_JOINT_MASK, 0.01);
        d.output.output_generation = g1;
        let _ = kernel.tick_rt(&d, now, &mut hal);
    }
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
    assert_ne!(kernel.termination_reason(), TerminationReason::SafetyFault);

    // Release back to Standby before testing finite CancelOnly policy.
    let _ = kernel.handle_control_request(
        ControlRequest::Release {
            expected_generation: None,
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );

    // 2. Finite CancelOnly policy with deadman_ttl_ms set MUST ignore deadman (never Stopping/SafetyFault).
    let ControlResponse::Accepted { .. } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "timed_transition".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: Some(40),
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartPolicy timed_transition failed");
    };
    for slot in 15..=20u64 {
        now += 20_000_000;
        let _ = kernel.tick_rt(
            &device_state(slot, now, VALID_BODY_JOINT_MASK, 0.01),
            now,
            &mut hal,
        );
    }
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::Active);
    assert_ne!(kernel.termination_reason(), TerminationReason::SafetyFault);
}

#[test]
fn deadman_rejects_zero_ttl_and_late_input_cannot_resurrect_expired_deadman() {
    let r1 = rel(1, 0xF3, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    // P1-01: deadman_ttl_ms == Some(0) MUST fail closed with InvalidRequest.
    let ep = kernel.authority_epoch();
    let zero_ttl = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: Some(0),
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        zero_ttl,
        ControlResponse::Rejected {
            code: ControlErrorCode::InvalidRequest,
            ..
        }
    ));

    // P1-01 Counterexample: Start with deadman_ttl_ms = 30ms at t = 0ms.
    let ControlResponse::Accepted { generation: g1 } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0x55; 32],
                initial_input: Some(SkillInput {
                    channels: vec![SkillChannelValue {
                        channel_id: "vx".into(),
                        value_ticks: 20,
                    }],
                }),
                deadman_ttl_ms: Some(30),
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartPolicy bipedal_walk failed");
    };

    // t = 20ms: tick runs before 30ms deadline -> still Active.
    now += 20_000_000;
    let _ = kernel.tick_rt(
        &device_state(2, now, VALID_BODY_JOINT_MASK, 0.05),
        now,
        &mut hal,
    );
    assert_eq!(kernel.phase(), MotionPhase::Active);

    // t = 35ms (> 30ms deadline), BEFORE next 40ms tick: late UpdatePolicyInput arrives!
    // MUST immediately trip deadman into Stopping and reject with StaleGeneration (NO resurrection!).
    now += 15_000_000;
    let late = kernel.handle_control_request(
        ControlRequest::UpdatePolicyInput {
            expected_boot_id: kernel.boot_id(),
            generation: g1,
            sequence: 1,
            input: SkillInput {
                channels: vec![SkillChannelValue {
                    channel_id: "vx".into(),
                    value_ticks: 20,
                }],
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        late,
        ControlResponse::Rejected {
            code: ControlErrorCode::StaleGeneration,
            ..
        }
    ));
    assert_eq!(kernel.phase(), MotionPhase::Stopping);
    assert_eq!(kernel.generation(), g1 + 1);

    // Subsequent ticks at t = 40ms+ MUST converge to HoldSettled (never Active).
    for slot in 3..=12u64 {
        now += 20_000_000;
        let mut d = device_state(slot, now, VALID_BODY_JOINT_MASK, 0.01);
        d.output.output_generation = g1;
        let _ = kernel.tick_rt(&d, now, &mut hal);
    }
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::HoldSettled);
}

#[test]
fn rt_completion_previous_output_reuse_and_missing_state_rejection() {
    use crate::harness::MockHalTransport;
    use onboard_hardware_sdk::hal_rt::{HAL_CAP_BODY_JOINTS, HAL_CAP_IMU, HalRtChannel};
    use onboard_robot_control_core::{
        KernelIdentity, KernelPolicyCatalog, KernelTimingConfig, PolicyPrepEntry, PolicyPrepTable,
        PolicySlotId, RegisteredPolicy, RegisteredPolicyKind, RobotKernel, StopPlan,
        pack_body_limits_f32, topology_body_mask,
    };
    use onboard_robot_control_policy::{EvaluationFailureKind, PreloadedPolicySlot};
    use onboard_robot_control_sdk::{
        MotionStage, PolicyObservation, PolicyState, PolicyStepError, ValidatedSkillChannels,
    };
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    struct RecordedObs {
        prev_action: Option<Vec<f64>>,
        prev_targets: Vec<f64>,
    }

    struct RecordingTimedState {
        next_stage: Arc<AtomicBool>,
        recorded: Arc<Mutex<Vec<RecordedObs>>>,
    }

    impl PolicyState for RecordingTimedState {
        fn advance(
            &mut self,
            obs: PolicyObservation<'_>,
            snapshot: &mut [f64],
        ) -> Result<MotionStage, PolicyStepError> {
            self.recorded.lock().unwrap().push(RecordedObs {
                prev_action: obs.previous_action.map(|s| s.to_vec()),
                prev_targets: obs.previous_targets_rad.to_vec(),
            });
            snapshot.fill(0.0);
            if self.next_stage.load(Ordering::Acquire) {
                Ok(MotionStage::HoldingEndpoint)
            } else {
                Ok(MotionStage::Actor)
            }
        }
    }

    struct ControlledTimedSlot {
        fail_next: Arc<AtomicBool>,
        pos_val: f64,
        raw_val: f64,
    }

    impl PreloadedPolicySlot for ControlledTimedSlot {
        fn snapshot_words(&self) -> usize {
            MAX_BODY_JOINTS
        }
        fn action_words(&self) -> usize {
            MAX_BODY_JOINTS
        }
        fn evaluate_slot(
            &self,
            _snapshot: &[f64],
            _cutoff_ns: u64,
            out_positions: &mut [f64],
            out_raw_action: &mut [f64],
        ) -> Result<(), EvaluationFailureKind> {
            if self.fail_next.swap(false, Ordering::AcqRel) {
                return Err(EvaluationFailureKind::RuntimeError);
            }
            out_positions.fill(self.pos_val);
            out_raw_action.fill(self.raw_val);
            Ok(())
        }
    }

    let r1 = rel(1, 0xD1, 1);
    let joints: Vec<String> = (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect();
    let limits = vec![[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS];
    let packed_limits = pack_body_limits_f32(&limits, joints.len()).unwrap();
    let timing = KernelTimingConfig::default();

    let next_stage = Arc::new(AtomicBool::new(false));
    let fail_next = Arc::new(AtomicBool::new(false));
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let ns_clone = Arc::clone(&next_stage);
    let rec_clone = Arc::clone(&recorded);

    let timed_reg = RegisteredPolicy {
        policy_id: "timed_skill".into(),
        slot_id: PolicySlotId(0),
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
    };
    let missing_state_reg = RegisteredPolicy {
        policy_id: "missing_state_skill".into(),
        slot_id: PolicySlotId(1),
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
    };

    let table = PolicyPrepTable::new(
        vec![
            PolicyPrepEntry {
                policy_id: "timed_skill".into(),
                policy_idx: 0,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(move || {
                    Box::new(RecordingTimedState {
                        next_stage: Arc::clone(&ns_clone),
                        recorded: Arc::clone(&rec_clone),
                    })
                })),
            },
            PolicyPrepEntry {
                policy_id: "missing_state_skill".into(),
                policy_idx: 1,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: None,
            },
        ],
        timing.period_ns,
        topology_body_mask(joints.len()),
        packed_limits,
    );
    let slot0: Arc<dyn PreloadedPolicySlot> = Arc::new(ControlledTimedSlot {
        fail_next: Arc::clone(&fail_next),
        pos_val: 0.42,
        raw_val: -0.17,
    });
    let slot1 = Arc::clone(&slot0);

    let mut kernel = RobotKernel::new(
        KernelIdentity {
            boot_id: 0xDEAD_BEEF,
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
            registered: vec![timed_reg, missing_state_reg],
            worker_slots: vec![slot0, slot1],
            safety_reflex: None,
        },
        timing,
    )
    .unwrap();
    let mut hal = HalRtChannel::new(MockHalTransport::new());
    let mut now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    // 1. Ordinary policy with state_factory == None MUST fail closed without mutating generation.
    let ep = kernel.authority_epoch();
    let g_before = kernel.generation();
    let missing_resp = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), g_before, r1),
            spec: PolicyLaunchSpec {
                policy_id: "missing_state_skill".into(),
                entry_digest: [0x55; 32],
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
        missing_resp,
        ControlResponse::Rejected {
            code: ControlErrorCode::InternalError,
            ..
        }
    ));
    assert_eq!(kernel.generation(), g_before);

    // 2. Start timed_skill: tick 0 observes prev_action=None & zero prev_targets; tick 1 borrows
    //    tick 0's outputs directly without redundant prev_* buffers; HoldingEndpoint + timely OK
    //    transitions directly to MotionPhase::Completed on the RT thread.
    let ControlResponse::Accepted { .. } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "timed_skill".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("StartPolicy timed_skill failed");
    };

    // Tick 0: Actor -> stays Active.
    now += 20_000_000;
    let _ = kernel.tick_rt(
        &device_state(2, now, VALID_BODY_JOINT_MASK, 0.0),
        now,
        &mut hal,
    );
    assert_eq!(kernel.phase(), MotionPhase::Active);

    // Tick 1: HoldingEndpoint + timely inference success -> MotionPhase::Completed!
    next_stage.store(true, Ordering::Release);
    now += 20_000_000;
    let _ = kernel.tick_rt(
        &device_state(3, now, VALID_BODY_JOINT_MASK, 0.0),
        now,
        &mut hal,
    );
    assert_eq!(kernel.mode(), MotionMode::Policy);
    assert_eq!(kernel.phase(), MotionPhase::Completed);
    assert_eq!(kernel.termination_reason(), TerminationReason::Completed);

    {
        let obs = recorded.lock().unwrap();
        assert_eq!(obs.len(), 2);
        assert!(obs[0].prev_action.is_none());
        assert!(obs[0].prev_targets.iter().all(|&v| v == 0.0));
        assert_eq!(
            obs[1].prev_action.as_deref(),
            Some([(-0.17); MAX_BODY_JOINTS].as_slice())
        );
        assert_eq!(obs[1].prev_targets.as_slice(), &[0.42; MAX_BODY_JOINTS]);
    }

    // 3. Restart timed_skill: buffers MUST reset cleanly to zero / None on tick 0, and if
    //    inference fails while HoldingEndpoint is reported, kernel MUST revoke with InferenceMissed
    //    (NEVER transition to Completed).
    let ControlResponse::Accepted { .. } = kernel.handle_control_request(
        ControlRequest::Release {
            expected_generation: Some(kernel.generation()),
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("Release failed");
    };
    let ControlResponse::Accepted { .. } = kernel.handle_control_request(
        ControlRequest::StartPolicy {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            spec: PolicyLaunchSpec {
                policy_id: "timed_skill".into(),
                entry_digest: [0x55; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    ) else {
        panic!("Restart timed_skill failed");
    };
    fail_next.store(true, Ordering::Release);
    now += 20_000_000;
    let out = kernel.tick_rt(
        &device_state(4, now, VALID_BODY_JOINT_MASK, 0.0),
        now,
        &mut hal,
    );
    assert!(out.inference_missed);
    assert_eq!(kernel.mode(), MotionMode::Standby);
    assert_eq!(kernel.phase(), MotionPhase::Idle);
    assert_eq!(
        kernel.termination_reason(),
        TerminationReason::InferenceMissed
    );

    let obs = recorded.lock().unwrap();
    assert_eq!(obs.len(), 3);
    assert!(obs[2].prev_action.is_none());
    assert!(obs[2].prev_targets.iter().all(|&v| v == 0.0));
}

#[test]
fn rc1_recovery_calibrate_survives_pending_fault_ticks_and_aborts_on_rejected_or_locked() {
    use onboard_hardware_sdk::hal_rt::GIMBAL_FAULT_INITIALIZATION_LOCKED;

    let r1 = rel(1, 0x91, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();

    // Seed gimbal with a recoverable hardware fault (fault_code != 32).
    let mut fault_dev = device_state(1, now, 0, 0.0);
    fault_dev.gimbal.run_state = GimbalRunState::Fault;
    fault_dev.gimbal.fault_code = 7;
    fault_dev.gimbal.stop_confirmed = true;
    let _ = kernel.tick_rt(&fault_dev, now, &mut hal);

    let g_gen0 = kernel.gimbal_generation();
    let cal_resp = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen0,
            sequence: 1,
            cmd: GimbalCommandKind::Calibrate,
            target_rad: [0.0; 3],
        })
        .fenced(kernel.authority_epoch()),
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        cal_resp,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0
        }
    );

    // Slot 2: Calibrate is transmitted while recoverable fault is still reported.
    now += 20_000_000;
    fault_dev.slot = 2;
    fault_dev.body.sample_ns = now;
    fault_dev.gimbal.sample_ns = now;
    let _ = kernel.tick_rt(&fault_dev, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Calibrate
    );

    // Slots 3..=4: HAL echoes cmd_slot=2 + GimbalCmdOutcome::Pending while MCU still reports
    // recoverable fault_code=7 during calibration bringup. RC-1 MUST NOT abort on Pending!
    for slot in [3u64, 4u64] {
        now += 20_000_000;
        let mut pending_dev = device_state(slot, now, 0, 0.0);
        pending_dev.gimbal.run_state = GimbalRunState::Calibrating;
        pending_dev.gimbal.fault_code = 7;
        pending_dev.gimbal.stop_confirmed = false;
        pending_dev.gimbal.cmd_slot = 2;
        pending_dev.gimbal.cmd_outcome = GimbalCmdOutcome::Pending;
        let _ = kernel.tick_rt(&pending_dev, now, &mut hal);
        assert_eq!(
            hal.transport().last_gimbal().unwrap().cmd,
            GimbalCmdKind::KeepAlive,
            "recovery Calibrate must stream KeepAlive across Pending ticks (slot={slot})"
        );
        assert_eq!(kernel.gimbal_generation(), g_gen0);
    }

    // Slot 5: Firmware clears fault and completes calibration -> transitions cleanly to KeepingAlive.
    now += 20_000_000;
    let mut done_dev = device_state(5, now, 0, 0.0);
    done_dev.gimbal.run_state = GimbalRunState::Running;
    done_dev.gimbal.fault_code = 0;
    done_dev.gimbal.stop_confirmed = false;
    done_dev.gimbal.cmd_slot = 2;
    done_dev.gimbal.cmd_outcome = GimbalCmdOutcome::Completed;
    let _ = kernel.tick_rt(&done_dev, now, &mut hal);
    assert_eq!(
        hal.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::KeepAlive
    );
    assert_eq!(kernel.gimbal_generation(), g_gen0);

    // Follow-up Move succeeds without bumping gimbal generation.
    let mv_resp = kernel.handle_control_request(
        ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: kernel.boot_id(),
            expected_gimbal_generation: g_gen0,
            sequence: 2,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.15, 0.0, 0.0],
        })
        .fenced(kernel.authority_epoch()),
        &table,
        now,
        &mut hal,
    );
    assert_eq!(
        mv_resp,
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_gen0
        }
    );

    // Fail-closed edge A: if GIMBAL_FAULT_INITIALIZATION_LOCKED (32) appears while Pending,
    // recovery Calibrate MUST abort immediately with GimbalCmdKind::Stop.
    let (mut k_locked, table_locked, mut hal_locked) = make_kernel(r1);
    let mut now2 = monotonic_ns();
    let mut f2 = device_state(1, now2, 0, 0.0);
    f2.gimbal.run_state = GimbalRunState::Fault;
    f2.gimbal.fault_code = 7;
    let _ = k_locked.tick_rt(&f2, now2, &mut hal_locked);
    let g_l0 = k_locked.gimbal_generation();
    assert_eq!(
        k_locked.handle_control_request(
            ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: k_locked.boot_id(),
                expected_gimbal_generation: g_l0,
                sequence: 1,
                cmd: GimbalCommandKind::Calibrate,
                target_rad: [0.0; 3],
            })
            .fenced(k_locked.authority_epoch()),
            &table_locked,
            now2,
            &mut hal_locked,
        ),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_l0
        }
    );
    now2 += 20_000_000;
    f2.slot = 2;
    f2.body.sample_ns = now2;
    f2.gimbal.sample_ns = now2;
    let _ = k_locked.tick_rt(&f2, now2, &mut hal_locked);
    assert_eq!(
        hal_locked.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Calibrate
    );
    now2 += 20_000_000;
    let mut locked_dev = device_state(3, now2, 0, 0.0);
    locked_dev.gimbal.run_state = GimbalRunState::Fault;
    locked_dev.gimbal.fault_code = GIMBAL_FAULT_INITIALIZATION_LOCKED;
    locked_dev.gimbal.cmd_slot = 2;
    locked_dev.gimbal.cmd_outcome = GimbalCmdOutcome::Pending;
    let _ = k_locked.tick_rt(&locked_dev, now2, &mut hal_locked);
    assert_eq!(
        hal_locked.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Stop
    );
    assert!(k_locked.gimbal_generation() > g_l0);

    // Fail-closed edge B: Rejected outcome on recovery Calibrate aborts immediately with Stop.
    let (mut k_rej, table_rej, mut hal_rej) = make_kernel(r1);
    let mut now3 = monotonic_ns();
    let mut f3 = device_state(1, now3, 0, 0.0);
    f3.gimbal.run_state = GimbalRunState::Fault;
    f3.gimbal.fault_code = 7;
    let _ = k_rej.tick_rt(&f3, now3, &mut hal_rej);
    let g_r0 = k_rej.gimbal_generation();
    assert_eq!(
        k_rej.handle_control_request(
            ControlRequest::GimbalControl(GimbalControlSpec {
                expected_boot_id: k_rej.boot_id(),
                expected_gimbal_generation: g_r0,
                sequence: 1,
                cmd: GimbalCommandKind::Calibrate,
                target_rad: [0.0; 3],
            })
            .fenced(k_rej.authority_epoch()),
            &table_rej,
            now3,
            &mut hal_rej,
        ),
        ControlResponse::GimbalAccepted {
            gimbal_generation: g_r0
        }
    );
    now3 += 20_000_000;
    f3.slot = 2;
    f3.body.sample_ns = now3;
    f3.gimbal.sample_ns = now3;
    let _ = k_rej.tick_rt(&f3, now3, &mut hal_rej);
    now3 += 20_000_000;
    let mut rej_dev = device_state(3, now3, 0, 0.0);
    rej_dev.gimbal.run_state = GimbalRunState::Fault;
    rej_dev.gimbal.fault_code = 7;
    rej_dev.gimbal.cmd_slot = 2;
    rej_dev.gimbal.cmd_outcome = GimbalCmdOutcome::Rejected;
    let _ = k_rej.tick_rt(&rej_dev, now3, &mut hal_rej);
    assert_eq!(
        hal_rej.transport().last_gimbal().unwrap().cmd,
        GimbalCmdKind::Stop
    );
    assert!(k_rej.gimbal_generation() > g_r0);
}

#[test]
fn a6_clear_estop_forwards_when_unconfirmed_axes_present_while_blocking_active_faults() {
    let r1 = rel(1, 0x96, 1);
    let (mut kernel, table, mut hal) = make_kernel(r1);
    let mut now = monotonic_ns();

    // Boot-inhibited or E-Stop-latched state WITH unconfirmed_mask != 0 (no active hardware fault):
    // A6 requires ClearEStop to forward to HAL so HAL's ClearVerify hardware probe can run.
    let mut unconfirmed_dev = device_state(1, now, 0, 0.0);
    unconfirmed_dev.safety.estop_latched = true;
    unconfirmed_dev.safety.output_inhibited = true;
    unconfirmed_dev.safety.estop_epoch = 4;
    unconfirmed_dev.safety.unconfirmed_mask = 0x05;
    unconfirmed_dev.safety.fault_mask = 0;
    let _ = kernel.tick_rt(&unconfirmed_dev, now, &mut hal);

    let snap = kernel.build_motion_snapshot();
    assert_eq!(snap.safety.unconfirmed_mask, 0x05);
    assert!(
        snap.clear_allowed(),
        "clear_allowed() must permit ClearEStop forwarding when only unconfirmed axes remain"
    );

    let clear_resp = kernel.handle_control_request(
        ControlRequest::ClearEStop {
            expected_estop_epoch: 4,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(clear_resp, ControlResponse::Accepted { .. }),
        "expected ClearEStop forwarded to HAL, got {clear_resp:?}"
    );
    assert!(hal.transport().sent.iter().any(|f| matches!(
        f,
        HalRtFrame::ClearEStop(c) if c.expected_estop_epoch == 4
    )));

    // Active live hardware fault (`body.fault_mask != 0`) MUST still block ClearEStop locally.
    now += 20_000_000;
    let mut faulted_dev = device_state(2, now, 0, 0.0);
    faulted_dev.safety.estop_latched = true;
    faulted_dev.safety.output_inhibited = true;
    faulted_dev.safety.estop_epoch = 5;
    faulted_dev.safety.unconfirmed_mask = 0x05;
    faulted_dev.safety.fault_mask = 0x02;
    faulted_dev.body.fault_mask = 0x02;
    let _ = kernel.tick_rt(&faulted_dev, now, &mut hal);
    assert!(!kernel.build_motion_snapshot().clear_allowed());

    let clear_fault_rej = kernel.handle_control_request(
        ControlRequest::ClearEStop {
            expected_estop_epoch: 5,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        clear_fault_rej,
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // Once the live hardware fault clears (`body.fault_mask == 0`) while `safety.fault_mask`
    // remains latched, energization stays blocked (`motion_allowed() == false`, `ready_off == false`),
    // while `clear_allowed()` turns true and `ClearEStop` forwards to HAL without deadlock.
    now += 20_000_000;
    let mut recovered_dev = faulted_dev;
    recovered_dev.slot = 3;
    recovered_dev.body.sample_ns = now;
    recovered_dev.body.fault_mask = 0;
    recovered_dev.safety.unconfirmed_mask = 0;
    let _ = kernel.tick_rt(&recovered_dev, now, &mut hal);
    let rec_snap = kernel.build_motion_snapshot();
    assert_eq!(rec_snap.joint_fault_mask, 0);
    assert_eq!(rec_snap.safety.fault_mask, 0x02);
    assert!(!rec_snap.motion_allowed());
    assert!(!rec_snap.ready_off);
    assert!(
        rec_snap.clear_allowed(),
        "recovered transient fault (body.fault_mask == 0, safety.fault_mask != 0) must allow ClearEStop"
    );

    let clear_rec_resp = kernel.handle_control_request(
        ControlRequest::ClearEStop {
            expected_estop_epoch: 5,
        },
        &table,
        now,
        &mut hal,
    );
    assert!(
        matches!(clear_rec_resp, ControlResponse::Accepted { .. }),
        "expected ClearEStop forwarded to HAL for recovered transient fault, got {clear_rec_resp:?}"
    );
    assert!(hal.transport().sent.iter().any(|f| matches!(
        f,
        HalRtFrame::ClearEStop(c) if c.expected_estop_epoch == 5
    )));
}

#[test]
fn p0_2_connect_hal_verified_with_retry_handles_delayed_bind_mismatch_and_timeout() {
    use crate::harness::temp_path;
    use onboard_hardware_sdk::transport::{SeqPacketListener, SeqPacketStream};
    use onboard_robot_control_core::connect_hal_verified_with_retry;
    use std::{
        fs, io, thread,
        time::{Duration, Instant},
    };

    let sock_path = temp_path("hal-retry").with_extension("sock");
    let dir = sock_path.parent().unwrap().to_path_buf();

    // Probe current effective UID via a throwaway self-bound seqpacket socket (100% safe Rust).
    let probe_path = dir.join("probe.sock");
    let probe_listener = SeqPacketListener::bind(&probe_path, 0o600).unwrap();
    let probe_client = SeqPacketStream::connect(&probe_path).unwrap();
    let my_uid = probe_client.peer_credentials().unwrap().uid;
    drop(probe_client);
    drop(probe_listener);

    // 1. Cold startup race: socket does not exist yet, listener binds after 80 ms -> succeeds!
    let sock_for_thread = sock_path.clone();
    let binder = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        let listener = SeqPacketListener::bind(&sock_for_thread, 0o600).unwrap();
        let _server = listener.accept().unwrap();
        thread::sleep(Duration::from_millis(50));
    });
    let stream = connect_hal_verified_with_retry(
        &sock_path,
        my_uid,
        Duration::from_secs(2),
        Duration::from_millis(20),
        || false,
    )
    .expect("delayed bind must succeed within retry window");
    drop(stream);
    binder.join().unwrap();

    // 2. Peer UID mismatch MUST fail immediately with PermissionDenied (no full retry wait).
    let mismatch_path = dir.join("mismatch.sock");
    let mismatch_listener = SeqPacketListener::bind(&mismatch_path, 0o600).unwrap();
    let wrong_uid = if my_uid == 1 { 2 } else { 1 };
    let started = Instant::now();
    let mismatch_err = connect_hal_verified_with_retry(
        &mismatch_path,
        wrong_uid,
        Duration::from_secs(2),
        Duration::from_millis(20),
        || false,
    )
    .err()
    .expect("wrong HAL peer UID must fail closed");
    assert_eq!(mismatch_err.kind(), io::ErrorKind::PermissionDenied);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "SO_PEERCRED mismatch must abort immediately without sleeping full timeout"
    );
    drop(mismatch_listener);

    // 3. Permanently missing socket times out cleanly with NotFound.
    let missing_path = dir.join("never-created.sock");
    let timeout_err = connect_hal_verified_with_retry(
        &missing_path,
        my_uid,
        Duration::from_millis(75),
        Duration::from_millis(15),
        || false,
    )
    .err()
    .expect("missing socket must time out with NotFound");
    assert_eq!(timeout_err.kind(), io::ErrorKind::NotFound);

    let _ = fs::remove_dir_all(dir);
}
