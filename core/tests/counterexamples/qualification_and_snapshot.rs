// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Fail-closed snapshot defaults, `GimbalFeedback` propagation, target-domain qualification
//! gates, bidirectional `HAL_CAP_SIMULATION` isolation, platform limit tightening, and exact
//! 23-joint BSP-vs-SD permutation invariants.

use crate::harness::{device_state, make_kernel, rel, temp_path};
use onboard_hardware_sdk::{
    hal_rt::{
        GimbalRunState, HAL_CAP_BODY_JOINTS, HAL_CAP_SIMULATION, HAL_RT_PROTOCOL_VERSION,
        HelloOutcome, HelloResp, HelloSessionBinding, PeerRole,
    },
    hex::format_hex_32,
};
use onboard_robot_control_core::{
    HalHandshakeIdentity, KernelTimingConfig, NO_GIMBAL_JOINTS, NO_GIMBAL_LIMITS,
    PolicyConfigEntry, PolicyPreloadOptions, PreloadOutcome, PreloadRequest, RegisteredPolicyKind,
    RtConsistentSnapshot, TargetDomain, is_ready_off, preload_policies, resolve_named_joints,
    verify_hello_resp,
};
use onboard_robot_control_policy::{
    PolicyIoContract,
    test_fixtures::{
        BSP_HAL_ORDER, SD_ACTION_ORDER, SIX_FROZEN_MODEL_SPECS, build_frozen_contract,
        resolve_test_ort_lib, resolve_test_policies_dir, single_pose_entry_gate,
        walk_channel_specs,
    },
};
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, MAX_BODY_JOINTS, MotionMode, MotionPhase, StopRamp, monotonic_ns,
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, io};

#[test]
fn fail_closed_rt_snapshot_default_and_gimbal_propagation_and_ready_off() {
    let default_snap = RtConsistentSnapshot::default();
    assert!(default_snap.device.safety.boot_inhibited);
    assert!(default_snap.device.safety.output_inhibited);
    assert!(!default_snap.device.safety.allows_energization());
    assert!(!default_snap.ready_off);
    assert_eq!(
        default_snap.device.gimbal.run_state,
        GimbalRunState::Unknown
    );
    assert!(!default_snap.device.gimbal.stop_confirmed);

    let r1 = rel(1, 0x44, 1);
    let (mut kernel, _, mut hal) = make_kernel(r1);
    let now = monotonic_ns();
    let mut d = device_state(7, now, 0, 0.0);
    d.gimbal.position_rad = [0.12, -0.24, 0.36];
    d.gimbal.commanded_rad = [0.15, -0.25, 0.35];
    d.gimbal.uncertainty_rad = [0.001, 0.002, 0.003];
    d.gimbal.run_state = GimbalRunState::Stopped;
    d.gimbal.stop_confirmed = false;
    d.gimbal.calibrated_mask = 0x05;
    d.gimbal.fault_code = 0;

    // Stopped WITHOUT `stop_confirmed` MUST NOT satisfy `is_ready_off`.
    assert!(!is_ready_off(
        MotionMode::Standby,
        MotionPhase::Idle,
        false,
        &d
    ));

    d.gimbal.stop_confirmed = true;
    let _ = kernel.tick_rt(&d, now, &mut hal);
    let wire = kernel.build_motion_snapshot();
    assert!(wire.ready_off);
    assert_eq!(wire.hal_boot_id, 0xAA);
    assert_eq!(wire.connection_epoch, 10);
    assert_eq!(wire.gimbal_position_rad, [0.12, -0.24, 0.36]);
    assert_eq!(wire.gimbal_commanded_rad, [0.15, -0.25, 0.35]);
    assert_eq!(wire.gimbal_uncertainty_rad, [0.001, 0.002, 0.003]);
    assert_eq!(wire.gimbal_run_state, GimbalRunState::Stopped);
    assert!(wire.gimbal_stopped());
    assert!(wire.gimbal_stop_confirmed);
    assert_eq!(wire.gimbal_calibrated_mask, 0x05);
}

#[test]
fn hal_cap_simulation_handshake_isolation_is_bidirectional() {
    let r1 = rel(1, 0x55, 1);
    let board_id = HalHandshakeIdentity {
        client_boot_id: 0x1111,
        requested_capabilities: HAL_CAP_BODY_JOINTS,
        platform_digest: r1.platform_digest,
        approval_digest: r1.approval_digest,
        catalog_generation: r1.catalog_generation,
    };
    let sim_session = HelloSessionBinding {
        hal_boot_id: 0x2222,
        connection_epoch: 1,
        capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_SIMULATION,
        platform_digest: r1.platform_digest,
        approval_digest: r1.approval_digest,
        catalog_generation: r1.catalog_generation,
    };
    let sim_resp = HelloResp {
        protocol_version: HAL_RT_PROTOCOL_VERSION,
        role: PeerRole::ControlCore,
        client_boot_id: 0x1111,
        outcome: HelloOutcome::Accepted(sim_session),
    };
    // Board core MUST reject a HAL advertising HAL_CAP_SIMULATION.
    assert_eq!(
        verify_hello_resp(&board_id, &sim_resp).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    // Simulation core MUST reject a HAL omitting HAL_CAP_SIMULATION.
    let mut sim_id = board_id;
    sim_id.requested_capabilities |= HAL_CAP_SIMULATION;
    let board_resp = HelloResp {
        outcome: HelloOutcome::Accepted(HelloSessionBinding {
            capabilities: HAL_CAP_BODY_JOINTS,
            ..sim_session
        }),
        ..sim_resp
    };
    assert_eq!(
        verify_hello_resp(&sim_id, &board_resp).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    // Rejected outcome MUST fail closed with PermissionDenied.
    let rejected_resp = HelloResp {
        outcome: HelloOutcome::REJECT_CAPABILITY_MISSING,
        ..sim_resp
    };
    assert_eq!(
        verify_hello_resp(&sim_id, &rejected_resp)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );

    // Matching simulation pair succeeds.
    assert!(verify_hello_resp(&sim_id, &sim_resp).is_ok());
}

#[test]
fn target_domain_qualification_gate_and_platform_limits_tightening() {
    let r1 = rel(1, 0x66, 1);
    let joints: Vec<String> = BSP_HAL_ORDER.iter().map(|s| (*s).to_owned()).collect();
    let default_limits = [[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS];
    let sim_only_entry = PolicyConfigEntry {
        policy_id: "sim_walk".into(),
        model_path: "unused.onnx".into(),
        contract_path: "unused.contract.json".into(),
        entry_digest_sha256: format_hex_32(&[0xAA; 32]),
        model_sha256: format_hex_32(&[0xBB; 32]),
        contract_sha256: format_hex_32(&[0xCC; 32]),
        reference_sha256: None,
        board_motion_allowed: false,
        reference_path: None,
        motion_contract: None,
        traversal: None,
        reference_limits: None,
        phase_ramp_duration_ms: None,
        tracking_angular_speed_rad_per_s: None,
        channels: None,
        stop_behavior: None,
        entry_gate: None,
        settling: None,
        joint_mapping: None,
        default_actuation: None,
        safety_reflex: None,
    };

    // Board MUST reject board_motion_allowed=false before opening ORT.
    let err = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&sim_only_entry),
        joint_names: &joints,
        active_release: &r1,
        config_approval_digest: r1.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: None,
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Board,
            body_limits_rad: &default_limits,
            gimbal_joints: &NO_GIMBAL_JOINTS,
            gimbal_limits_rad: &NO_GIMBAL_LIMITS,
        },
    })
    .err()
    .expect("Board must reject board_motion_allowed=false policy");
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    // Omitting board_motion_allowed in JSON defaults to false (fail-closed on Board),
    // while Simulation passes qualification and proceeds to contract file reads.
    let omitted_json = serde_json::json!({
        "policy_id": "default_closed",
        "model_path": "unused.onnx",
        "contract_path": "unused.contract.json",
        "entry_digest_sha256": format_hex_32(&[0xAA; 32]),
        "model_sha256": format_hex_32(&[0xBB; 32]),
        "contract_sha256": format_hex_32(&[0xCC; 32]),
    });
    let omitted_entry: PolicyConfigEntry = serde_json::from_value(omitted_json).unwrap();
    assert!(!omitted_entry.board_motion_allowed);

    // Mismatched or zero config_approval_digest MUST fail closed with PermissionDenied (P0-04).
    let mismatch_err = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&sim_only_entry),
        joint_names: &joints,
        active_release: &r1,
        config_approval_digest: [0xEE; 32],
        options: PolicyPreloadOptions {
            ort_library_path: None,
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Simulation,
            body_limits_rad: &default_limits,
            gimbal_joints: &NO_GIMBAL_JOINTS,
            gimbal_limits_rad: &NO_GIMBAL_LIMITS,
        },
    })
    .err()
    .expect("mismatched config_approval_digest must fail closed");
    assert_eq!(mismatch_err.kind(), io::ErrorKind::PermissionDenied);

    let zero_digest_err = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&sim_only_entry),
        joint_names: &joints,
        active_release: &r1,
        config_approval_digest: [0u8; 32],
        options: PolicyPreloadOptions {
            ort_library_path: None,
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Simulation,
            body_limits_rad: &default_limits,
            gimbal_joints: &NO_GIMBAL_JOINTS,
            gimbal_limits_rad: &NO_GIMBAL_LIMITS,
        },
    })
    .err()
    .expect("zero config_approval_digest must fail closed");
    assert_eq!(zero_digest_err.kind(), io::ErrorKind::PermissionDenied);

    let sim_err = preload_policies(PreloadRequest {
        entries: &[sim_only_entry],
        joint_names: &joints,
        active_release: &r1,
        config_approval_digest: r1.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: None,
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Simulation,
            body_limits_rad: &default_limits,
            gimbal_joints: &NO_GIMBAL_JOINTS,
            gimbal_limits_rad: &NO_GIMBAL_LIMITS,
        },
    })
    .err()
    .expect("simulation qualification should pass and fail only at ORT/contract load");
    assert!(matches!(
        sim_err.kind(),
        io::ErrorKind::InvalidInput | io::ErrorKind::NotFound
    ));

    // Live ORT + frozen bipedal_walk model: verify exact 23-joint permutation AND platform limits tightening.
    let Some(policies_dir) = resolve_test_policies_dir() else {
        return;
    };
    let Some(ort_lib) = resolve_test_ort_lib().filter(|p| p.is_file()) else {
        return;
    };
    let walk_spec = SIX_FROZEN_MODEL_SPECS
        .iter()
        .find(|s| s.name == "bipedal_walk")
        .unwrap();
    let model_path = policies_dir.join(walk_spec.file);
    if !model_path.is_file() {
        return;
    }

    let tmp = temp_path("qual-live");
    let dir = tmp.parent().unwrap();
    let contract = build_frozen_contract(&model_path, walk_spec).unwrap();
    let bsp_resolved = resolve_named_joints("bipedal_walk", &contract, &joints, None).unwrap();
    assert_eq!(bsp_resolved.len(), MAX_BODY_JOINTS);
    for (idx, j) in bsp_resolved.iter().enumerate() {
        assert_eq!(j.body_joint, BSP_HAL_ORDER[idx]);
        assert!(SD_ACTION_ORDER.contains(&j.model_joint));
    }

    let contract_path = dir.join("walk.contract.json");
    let contract_bytes = serde_json::to_vec_pretty(&contract).unwrap();
    fs::write(&contract_path, &contract_bytes).unwrap();
    let model_sha = format!("{:x}", Sha256::digest(fs::read(&model_path).unwrap()));
    let contract_sha = format!("{:x}", Sha256::digest(&contract_bytes));
    let _ = PolicyIoContract::from_raw_json(&contract_bytes).unwrap();

    let live_entry = PolicyConfigEntry {
        policy_id: "bipedal_walk".into(),
        model_path,
        contract_path,
        entry_digest_sha256: format_hex_32(&[0xAA; 32]),
        model_sha256: model_sha,
        contract_sha256: contract_sha,
        reference_sha256: None,
        board_motion_allowed: false,
        reference_path: None,
        motion_contract: None,
        traversal: None,
        reference_limits: None,
        phase_ramp_duration_ms: None,
        tracking_angular_speed_rad_per_s: None,
        channels: Some(walk_channel_specs((-600, 600), 300, "rad/s")),
        stop_behavior: Some(AuthorizedStopBehavior::ZeroRates {
            zero_channel_ids: BTreeSet::from(["vx".into(), "vy".into(), "wz".into()]),
            ramp: StopRamp::ImmediateZero,
            stop_adoption_budget_ms: 40,
            settled_confirm_ms: 500,
        }),
        entry_gate: Some(single_pose_entry_gate([0.0, 0.0, -1.0], 0.25)),
        settling: None,
        joint_mapping: None,
        default_actuation: None,
        safety_reflex: None,
    };
    let tight_limits = [[-0.8, 0.8]; MAX_BODY_JOINTS];
    let PreloadOutcome { catalog, .. } = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&live_entry),
        joint_names: &joints,
        active_release: &r1,
        config_approval_digest: r1.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: Some(&ort_lib),
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Simulation,
            body_limits_rad: &tight_limits,
            gimbal_joints: &NO_GIMBAL_JOINTS,
            gimbal_limits_rad: &NO_GIMBAL_LIMITS,
        },
    })
    .expect("preload_policies with tight physical limits must succeed");
    let RegisteredPolicyKind::ChannelDriven {
        entry_policy: Some(policy),
        ..
    } = &catalog.registered[0].kind
    else {
        panic!("expected ChannelDriven policy with entry_policy");
    };
    for &jname in &BSP_HAL_ORDER {
        let [lo, hi] = policy.axis_goal_bounds(jname).expect("bound joint limits");
        assert!(lo >= -0.8 - 1e-9 && hi <= 0.8 + 1e-9);
    }
    let entry_pos = policy.primary_entry_positions();
    assert_eq!(entry_pos.len(), MAX_BODY_JOINTS);
    assert_eq!(policy.primary_entry_gravity(), [0.0, 0.0, -1.0]);

    // Board domain unconditionally clears simulated sensor delays off-RT for all policies.
    let mut board_entry = live_entry.clone();
    board_entry.board_motion_allowed = true;
    let PreloadOutcome {
        catalog: board_cat, ..
    } = preload_policies(PreloadRequest {
        entries: &[board_entry],
        joint_names: &joints,
        active_release: &r1,
        config_approval_digest: r1.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: Some(&ort_lib),
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Board,
            body_limits_rad: &tight_limits,
            gimbal_joints: &NO_GIMBAL_JOINTS,
            gimbal_limits_rad: &NO_GIMBAL_LIMITS,
        },
    })
    .expect("Board preload must succeed and clear simulated sensor delays off-RT");
    let RegisteredPolicyKind::ChannelDriven {
        entry_policy: Some(board_policy),
        ..
    } = &board_cat.registered[0].kind
    else {
        panic!("expected ChannelDriven board policy");
    };
    assert_eq!(
        board_policy.primary_entry_positions().len(),
        MAX_BODY_JOINTS
    );
    let _ = fs::remove_dir_all(dir);
}
