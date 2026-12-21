// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Named live verification stages executed sequentially against one `robot-core` daemon lifecycle.

use crate::{
    fixtures::DaemonFixtureContext,
    mock_hal::{MOCK_HAL_BOOT_ID, SharedHalState},
};
use onboard_hardware_sdk::hal_rt::{
    GimbalCmdKind, GimbalRunState, HAL_CAP_BODY_JOINTS, HAL_CAP_GIMBAL, HAL_CAP_IMU,
    HAL_CAP_SIMULATION, VALID_BODY_JOINT_MASK,
};
use onboard_robot_control_sdk::{
    ControlClient, ControlErrorCode, ControlRequest, ControlResponse, GimbalCommandKind,
    GimbalControlSpec, MotionMode, MotionSnapshot, PolicyLaunchSpec, ResourceMask, StartIntent,
    TerminationReason, connect_verified_stream,
};
use std::{
    fs,
    io::{Read as _, Write as _},
    os::unix::net::UnixStream,
    path::Path,
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

fn call_core(sock: &Path, req: &ControlRequest) -> ControlResponse {
    let mut client = ControlClient::connect(sock).expect("connect control.sock");
    client.call(req).expect("call control.sock")
}

/// Stage 1: Offline `--check-config` must validate all configured policies without a live HAL.
pub fn stage_offline_check_config(ctx: &DaemonFixtureContext) {
    let check_out = Command::new(ctx.bin)
        .args(["--config", ctx.cfg_path.to_str().unwrap(), "--check-config"])
        .output()
        .expect("run robot-core --check-config");
    assert!(
        check_out.status.success(),
        "--check-config failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&check_out.stdout).unwrap();
    assert_eq!(report["ok"], true);
    if ctx.has_live_onnx {
        assert_eq!(report["validated_policies"].as_array().unwrap().len(), 6);
    }
}

/// Stage 2: Spawn `robot-core` and wait (bounded) for `control.sock` readiness.
pub fn stage_spawn_and_wait_ready(ctx: &DaemonFixtureContext) -> Child {
    let mut cmd = Command::new(ctx.bin);
    cmd.args(["--config", ctx.cfg_path.to_str().unwrap()])
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn robot-core daemon");

    let wait_end = Instant::now() + Duration::from_secs(10);
    while !ctx.control_sock.exists() {
        assert!(
            Instant::now() < wait_end,
            "robot-core did not bind control.sock in time"
        );
        if let Some(status) = child.try_wait().unwrap() {
            let mut err_buf = String::new();
            if let Some(mut se) = child.stderr.take() {
                let _ = se.read_to_string(&mut err_buf);
            }
            panic!("robot-core exited prematurely ({status}): {err_buf}");
        }
        thread::sleep(Duration::from_millis(10));
    }
    child
}

/// Stage 3: Verify live `GetSnapshot` and `GetPlatformInfo` mirror single-frame HAL `DeviceState`.
pub fn stage_verify_initial_snapshot(ctx: &DaemonFixtureContext) -> MotionSnapshot {
    let ControlResponse::Snapshot(snap) =
        call_core(&ctx.control_sock, &ControlRequest::GetSnapshot)
    else {
        panic!("expected Snapshot from robot-core");
    };
    assert_eq!(snap.hal_boot_id, MOCK_HAL_BOOT_ID);
    assert!(!snap.safety.boot_inhibited);
    assert!(snap.ready_off);
    assert_eq!(snap.mode, MotionMode::Standby);
    assert_eq!(snap.gimbal_run_state, GimbalRunState::Stopped);
    assert!(snap.gimbal_stopped());
    assert!(snap.gimbal_stop_confirmed);
    assert!(snap.motion_allowed());
    assert!(!snap.clear_required());
    assert!(!snap.clear_allowed());
    assert_ne!(snap.boot_id, 0);
    if let Ok(raw_boot) = fs::read_to_string("/proc/sys/kernel/random/boot_id") {
        let compact: String = raw_boot.trim().chars().filter(|&c| c != '-').collect();
        if let Ok(os_boot_id) = u128::from_str_radix(&compact, 16) {
            assert_ne!(
                snap.boot_id, os_boot_id,
                "robot-core boot_id must be a fresh per-process CSPRNG instance ID, not OS boot_id"
            );
        }
    }

    let ControlResponse::PlatformInfo(pinfo) =
        call_core(&ctx.control_sock, &ControlRequest::GetPlatformInfo)
    else {
        panic!("expected PlatformInfo from robot-core");
    };
    assert_eq!(pinfo.boot_id, snap.boot_id);
    assert_eq!(pinfo.hal_boot_id, MOCK_HAL_BOOT_ID);
    assert_eq!(
        pinfo.hal_capabilities,
        HAL_CAP_BODY_JOINTS | HAL_CAP_IMU | HAL_CAP_GIMBAL | HAL_CAP_SIMULATION
    );
    assert_eq!(pinfo.active_release, ctx.release);
    assert_eq!(pinfo.topology_sha256, ctx.topology_sha256);
    assert_eq!(pinfo.body_joints.len(), 23);
    *snap
}

/// Stage 3b: Verify persistent multi-RPC reuse over ONE `UnixStream` against real `robot-core`,
/// fair concurrent servicing of a second client, and clean EOF/broken-frame isolation.
pub fn stage_persistent_multi_rpc_and_concurrent_clients(
    ctx: &DaemonFixtureContext,
    initial_snap: &MotionSnapshot,
) {
    let my_uid = rustix::process::getuid().as_raw();
    let timeout = Duration::from_millis(500);

    let stream_a = connect_verified_stream(&ctx.control_sock, Some(my_uid), timeout)
        .expect("connect persistent client A");
    let mut client_a = ControlClient::from_stream(stream_a);
    let mut prev_slot = 0u64;
    for _ in 0..6 {
        let ControlResponse::Snapshot(s) = client_a
            .call(&ControlRequest::GetSnapshot)
            .expect("persistent RPC on client A")
        else {
            panic!("expected Snapshot on persistent client A");
        };
        assert_eq!(s.boot_id, initial_snap.boot_id);
        assert!(s.slot >= prev_slot);
        prev_slot = s.slot;
    }

    let stream_b = connect_verified_stream(&ctx.control_sock, Some(my_uid), timeout)
        .expect("connect persistent client B");
    let mut client_b = ControlClient::from_stream(stream_b);
    for _ in 0..5 {
        let ControlResponse::Snapshot(s) = client_b
            .call(&ControlRequest::GetSnapshot)
            .expect("concurrent RPC on client B while A is idle")
        else {
            panic!("expected Snapshot on client B");
        };
        assert_eq!(s.boot_id, initial_snap.boot_id);
    }

    let boot_id = initial_snap.boot_id;
    let thread_b = thread::spawn(move || {
        for _ in 0..6 {
            let ControlResponse::Snapshot(s) = client_b
                .call(&ControlRequest::GetSnapshot)
                .expect("parallel persistent RPC on client B")
            else {
                panic!("expected Snapshot on parallel client B");
            };
            assert_eq!(s.boot_id, boot_id);
        }
        client_b
    });
    for _ in 0..6 {
        let ControlResponse::Snapshot(s) = client_a
            .call(&ControlRequest::GetSnapshot)
            .expect("parallel persistent RPC on client A")
        else {
            panic!("expected Snapshot on parallel client A");
        };
        assert_eq!(s.boot_id, boot_id);
    }
    let mut client_b = thread_b.join().expect("join parallel client B");

    let mut bad_client = UnixStream::connect(&ctx.control_sock).expect("connect bad client");
    bad_client.write_all(b"RC\x01").expect("write partial hdr");
    drop(bad_client);

    let ControlResponse::Snapshot(sb) = client_b
        .call(&ControlRequest::GetSnapshot)
        .expect("client B survives broken sibling")
    else {
        panic!("expected Snapshot on client B");
    };
    assert_eq!(sb.boot_id, boot_id);
    drop(client_b);

    let ControlResponse::Snapshot(sa) = client_a
        .call(&ControlRequest::GetSnapshot)
        .expect("client A survives broken sibling and client B EOF")
    else {
        panic!("expected Snapshot on client A");
    };
    assert_eq!(sa.boot_id, boot_id);
}

/// Stage 4: Sustain live `bipedal_walk` >360 ms with RTT <10 ms, verify admission-time `EntryGate`
/// rejection leaves active torque undisturbed, then release cleanly to zero torque.
pub fn stage_sustain_policy_and_verify_entry_gate(
    ctx: &DaemonFixtureContext,
    hal_state: &Mutex<SharedHalState>,
    snap: &MotionSnapshot,
) {
    let intent = StartIntent {
        expected_boot_id: snap.boot_id,
        expected_generation: snap.generation,
        scope: ResourceMask::BODY,
        platform_digest: ctx.release.platform_digest,
        approval_digest: ctx.release.approval_digest,
        catalog_generation: ctx.release.catalog_generation,
    };
    let start_resp = call_core(
        &ctx.control_sock,
        &ControlRequest::StartPolicy {
            intent,
            spec: PolicyLaunchSpec {
                policy_id: "bipedal_walk".into(),
                entry_digest: [0xAA; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(snap.authority_epoch),
    );
    let ControlResponse::Accepted {
        generation: pol_gen,
    } = start_resp
    else {
        panic!("StartPolicy failed: {start_resp:?}");
    };
    assert_eq!(pol_gen, snap.generation + 1);

    let sustain_start = Instant::now();
    let mut max_rtt = Duration::ZERO;
    while sustain_start.elapsed() < Duration::from_millis(360) {
        let t_req = Instant::now();
        let ControlResponse::Snapshot(s) =
            call_core(&ctx.control_sock, &ControlRequest::GetSnapshot)
        else {
            panic!("expected Snapshot");
        };
        let rtt = t_req.elapsed();
        if rtt > max_rtt {
            max_rtt = rtt;
        }
        assert_eq!(s.mode, MotionMode::Policy);
        assert_eq!(s.generation, pol_gen);
        assert_eq!(s.active_policy_id.as_deref(), Some("bipedal_walk"));
        assert!(!s.ready_off);
        thread::sleep(Duration::from_millis(25));
    }

    assert!(
        max_rtt < Duration::from_millis(10),
        "expected Core GetSnapshot RTT < 10ms, got {max_rtt:?}"
    );
    let (hold_count, last_act) = {
        let g = hal_state.lock().unwrap();
        (g.hold_frames_received, g.last_hold_frame)
    };
    assert!(
        hold_count >= 14,
        "expected >= 14 live ONNX HoldPosition ActuationFrames over >360ms, got {hold_count}"
    );
    let act = last_act.expect("last_hold_frame");
    assert_eq!(act.active_mask, VALID_BODY_JOINT_MASK);
    assert!(act.target_rad.iter().all(|v| v.is_finite()));
    assert!(
        act.target_rad.iter().any(|&v| v.abs() > 1e-4),
        "expected non-trivial ONNX joint targets"
    );

    // Admission-time EntryGate check: mismatched-posture switch must reject before revoking active skill.
    let bad_switch = call_core(
        &ctx.control_sock,
        &ControlRequest::StartPolicy {
            intent: StartIntent {
                expected_boot_id: snap.boot_id,
                expected_generation: pol_gen,
                scope: ResourceMask::BODY,
                platform_digest: ctx.release.platform_digest,
                approval_digest: ctx.release.approval_digest,
                catalog_generation: ctx.release.catalog_generation,
            },
            spec: PolicyLaunchSpec {
                policy_id: "quadrupedal_walk".into(),
                entry_digest: [0xAA; 32],
                initial_input: None,
                deadman_ttl_ms: None,
                arm_safety_reflex: false,
            },
        }
        .fenced(snap.authority_epoch),
    );
    assert!(
        matches!(
            bad_switch,
            ControlResponse::Rejected {
                code: ControlErrorCode::SafetyInhibited,
                ..
            }
        ),
        "mismatched-posture switch must reject at admission, got {bad_switch:?}"
    );
    let ControlResponse::Snapshot(still_active) =
        call_core(&ctx.control_sock, &ControlRequest::GetSnapshot)
    else {
        panic!("expected Snapshot after rejected switch");
    };
    assert_eq!(still_active.mode, MotionMode::Policy);
    assert_eq!(still_active.generation, pol_gen);
    assert_eq!(
        still_active.active_policy_id.as_deref(),
        Some("bipedal_walk"),
        "rejected switch must leave bipedal_walk safely holding"
    );

    let release_resp = call_core(
        &ctx.control_sock,
        &ControlRequest::Release {
            expected_generation: Some(pol_gen),
        }
        .fenced(still_active.authority_epoch),
    );
    assert!(matches!(release_resp, ControlResponse::Accepted { .. }));
    let ControlResponse::Snapshot(post_release) =
        call_core(&ctx.control_sock, &ControlRequest::GetSnapshot)
    else {
        panic!("expected Snapshot after Release");
    };
    assert_eq!(post_release.mode, MotionMode::Standby);
    assert_eq!(post_release.termination_reason, TerminationReason::Released);

    let wait_off = Instant::now() + Duration::from_secs(1);
    while Instant::now() < wait_off && hal_state.lock().unwrap().torque_on_mask != 0 {
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(hal_state.lock().unwrap().torque_on_mask, 0);
}

/// Stage 5: Latch E-Stop directly in HAL, dispatch `ClearEStop`, and verify `DeviceGuardSnapshot`
/// reflects HAL's clear confirmation via `GetSnapshot`.
pub fn stage_latch_and_clear_estop(
    ctx: &DaemonFixtureContext,
    hal_state: &Mutex<SharedHalState>,
) -> MotionSnapshot {
    {
        let mut g = hal_state.lock().unwrap();
        g.estop_latched = true;
        g.estop_epoch += 1;
        g.output_inhibited = true;
    }
    let wait_estop = Instant::now() + Duration::from_secs(1);
    let estop_epoch = loop {
        let ControlResponse::Snapshot(s) =
            call_core(&ctx.control_sock, &ControlRequest::GetSnapshot)
        else {
            panic!("expected Snapshot");
        };
        if s.safety.estop_latched {
            break s.safety.estop_epoch;
        }
        assert!(
            Instant::now() < wait_estop,
            "robot-core did not mirror E-Stop"
        );
        thread::sleep(Duration::from_millis(10));
    };
    let clear_resp = call_core(
        &ctx.control_sock,
        &ControlRequest::ClearEStop {
            expected_estop_epoch: estop_epoch,
        },
    );
    let ControlResponse::Snapshot(post_clear) = clear_resp else {
        panic!("expected authoritative Snapshot from ClearEStop, got {clear_resp:?}");
    };
    assert!(
        !post_clear.safety.estop_latched
            && !post_clear.safety.output_inhibited
            && post_clear.safety.clear_accepted(),
        "ClearEStop Snapshot must confirm cleared safety guard, got {:?}",
        post_clear.safety
    );
    assert_eq!(hal_state.lock().unwrap().clear_estop_received, 1);
    *post_clear
}

/// Stage 6: Verify 3-state gimbal lifecycle (`Move` blocked until `Home` completes -> `Running`),
/// independent generation, `connection_epoch`, and `last_client_boot_id`.
pub fn stage_live_gimbal_control(
    ctx: &DaemonFixtureContext,
    hal_state: &Mutex<SharedHalState>,
    post_clear: &MotionSnapshot,
) {
    assert_eq!(
        hal_state.lock().unwrap().last_client_boot_id,
        post_clear.boot_id,
        "HAL HelloReq.client_boot_id must match robot-core's fresh core_instance_id"
    );

    let premature_move = call_core(
        &ctx.control_sock,
        &ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: post_clear.boot_id,
            expected_gimbal_generation: post_clear.gimbal_generation,
            sequence: 1,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.15, -0.1, 0.0],
        })
        .fenced(post_clear.authority_epoch),
    );
    assert!(
        matches!(
            premature_move,
            ControlResponse::Rejected {
                code: ControlErrorCode::SafetyInhibited,
                ..
            }
        ),
        "premature Move on stopped gimbal must reject: {premature_move:?}"
    );

    // 1. Home to transition gimbal to Running (body binding happens internally inside HAL).
    let home_resp = call_core(
        &ctx.control_sock,
        &ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: post_clear.boot_id,
            expected_gimbal_generation: post_clear.gimbal_generation,
            sequence: 1,
            cmd: GimbalCommandKind::Home,
            target_rad: [0.0; 3],
        })
        .fenced(post_clear.authority_epoch),
    );
    assert_eq!(
        home_resp,
        ControlResponse::GimbalAccepted {
            gimbal_generation: post_clear.gimbal_generation,
        }
    );
    let wait_running = Instant::now() + Duration::from_secs(2);
    let mut running_slot = None;
    while Instant::now() < wait_running {
        if let ControlResponse::Snapshot(s) =
            call_core(&ctx.control_sock, &ControlRequest::GetSnapshot)
            && s.gimbal_run_state == GimbalRunState::Running
        {
            match running_slot {
                None => running_slot = Some(s.slot),
                Some(first_slot) if s.slot > first_slot => break,
                _ => {}
            }
        }
        thread::sleep(Duration::from_millis(15));
    }

    // 2. Move directly once Running.
    let gimbal_resp = call_core(
        &ctx.control_sock,
        &ControlRequest::GimbalControl(GimbalControlSpec {
            expected_boot_id: post_clear.boot_id,
            expected_gimbal_generation: post_clear.gimbal_generation,
            sequence: 2,
            cmd: GimbalCommandKind::Move,
            target_rad: [0.15, -0.1, 0.0],
        })
        .fenced(post_clear.authority_epoch),
    );
    assert_eq!(
        gimbal_resp,
        ControlResponse::GimbalAccepted {
            gimbal_generation: post_clear.gimbal_generation,
        }
    );
    let wait_gimbal = Instant::now() + Duration::from_secs(2);
    let received_gimbal = loop {
        if let Some(gf) = hal_state.lock().unwrap().last_gimbal_frame
            && gf.cmd == GimbalCmdKind::Move
        {
            break gf;
        }
        assert!(
            Instant::now() < wait_gimbal,
            "HAL did not receive GimbalFrame::Move"
        );
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(received_gimbal.cmd, GimbalCmdKind::Move);
    assert_eq!(
        received_gimbal.header.generation,
        post_clear.gimbal_generation
    );
    assert_eq!(
        received_gimbal.header.connection_epoch,
        hal_state.lock().unwrap().connection_epoch
    );
    assert!(hal_state.lock().unwrap().gimbal_frames_received >= 2);
}

/// Stage 7: Send `SIGTERM` and verify exit status `0` plus `control.sock` cleanup.
pub fn stage_sigterm_and_verify_cleanup(mut child: Child, ctx: &DaemonFixtureContext) {
    let pid = rustix::process::Pid::from_raw(child.id() as i32).expect("valid pid");
    rustix::process::kill_process(pid, rustix::process::Signal::TERM).unwrap();
    let status = child.wait().expect("wait robot-core exit");
    assert!(
        status.success(),
        "robot-core MUST exit 0 on SIGTERM, got {status:?}"
    );
    assert!(
        !ctx.control_sock.exists(),
        "control.sock should be cleaned up on exit"
    );
}
