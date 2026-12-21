// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Regression and contract tests for canonical `onboard-robot-control-sdk` schemas:
//! - `sdk::topology`: single-SSOT `topology.json` + `limits.json` loader/validator for both
//!   board and simulation layouts.
//! - `sdk::config`: typed `CoreConfig` / `PolicyConfigEntry` schema, `KernelTimingConfig`,
//!   `topology_body_mask`, and fail-closed `app_uid`/`app_user` + `hal_uid`/`hal_user` XOR resolution.
//! - Open-loop PWM command-only gimbal helpers, `ClearVerify`-aware `MotionSnapshot::clear_allowed()`,
//!   and HWI `RejectCode` re-exports.

#![cfg(feature = "config-schema")]

use onboard_robot_control_sdk::{
    ActiveRelease, AuthorizedStopBehavior, CONTROL_PERIOD_NS, ChannelDynamics, CoreConfig,
    DefaultActuationConfig, DeviceGuardSnapshot, EntryGate, EntryPoseSpec, GimbalAxis,
    GimbalFeedback, GimbalRunState, KernelTimingConfig, MAX_BODY_JOINTS, MotionMode, MotionPhase,
    MotionSnapshot, PlatformInfo, PlatformJointInfo, PolicyConfigEntry, ReferenceProgramLimits,
    ReferenceTraversal, RejectCode, ResolvedPlatformTopology, SkillChannelSpec, StopRamp,
    TargetDomain, TerminationReason, TopologyLoadOptions, VALID_BODY_JOINT_MASK,
    deg_limit_to_inward_rad_f32, gimbal_axis_is_command_only, gimbal_axis_known_angle_rad,
    load_verified_topology_and_limits, parse_topology_bytes, reject_code_label,
    resolve_os_user_uid, resolve_os_user_uid_from_passwd_str, resolve_peer_uid, topology_body_mask,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::PathBuf,
};

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[test]
fn topology_parser_enforces_strict_provenance_and_supports_board_and_sim_layouts() {
    let dir = std::env::temp_dir().join(format!("rc-sdk-topo-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. Board layout: topology.json (no inline limits) + limits.json (body_joints + gimbal *_deg).
    let board_topo = json!({
        "schema_version": "approved-robot-topology-v1",
        "body_joints_count": 2,
        "joints": [
            {"assembly_index": 0, "name": "left_hip_pitch_joint", "domain": "body"},
            {"assembly_index": 1, "name": "right_hip_pitch_joint", "domain": "body"},
            {"assembly_index": 2, "name": "head_yaw_joint", "domain": "gimbal", "role": "gimbal_yaw"},
            {"assembly_index": 3, "name": "head_pitch_joint", "domain": "gimbal", "role": "gimbal_pitch"},
            {"assembly_index": 4, "name": "head_roll_joint", "domain": "gimbal", "role": "gimbal_roll"}
        ]
    });
    let board_limits = json!({
        "schema_version": "hardware-limits-v1",
        "body_joints": [
            {"assembly_index": 0, "joint": "left_hip_pitch_joint", "min_rad": -1.5, "max_rad": 0.4},
            {"assembly_index": 1, "joint": "right_hip_pitch_joint", "min_rad": -0.4, "max_rad": 1.5}
        ],
        "gimbal": {
            "yaw_deg": [-30.0, 30.0],
            "pitch_deg": [-15.0, 20.0],
            "roll_deg": [-15.0, 15.0]
        }
    });
    let board_topo_path = dir.join("board-topology.json");
    let board_limits_path = dir.join("board-limits.json");
    let board_topo_bytes = serde_json::to_vec(&board_topo).unwrap();
    let board_limits_bytes = serde_json::to_vec(&board_limits).unwrap();
    fs::write(&board_topo_path, &board_topo_bytes).unwrap();
    fs::write(&board_limits_path, &board_limits_bytes).unwrap();
    let board_topo_sha = sha256(&board_topo_bytes);
    let board_limits_sha = sha256(&board_limits_bytes);
    let expected_joints = vec![
        "left_hip_pitch_joint".to_owned(),
        "right_hip_pitch_joint".to_owned(),
    ];

    let resolved: ResolvedPlatformTopology = load_verified_topology_and_limits(
        &board_topo_path,
        Some(&board_limits_path),
        TopologyLoadOptions {
            expected_topology_sha256: Some(&board_topo_sha),
            expected_limits_sha256: Some(&board_limits_sha),
            expected_body_joints: Some(&expected_joints),
            require_body_limits: true,
            require_gimbal_limits: true,
        },
    )
    .expect("board topology + limits must load cleanly");
    assert_eq!(resolved.control_hz, 50);
    assert_eq!(resolved.body_joint_names(), expected_joints);
    assert_eq!(
        resolved.body_limits_rad(),
        Some(vec![[-1.5, 0.4], [-0.4, 1.5]])
    );
    assert_eq!(resolved.gimbal.axis_count(), 3);
    assert!(resolved.gimbal.limits_complete());
    assert_eq!(
        resolved.gimbal.limits_rad_by_slot()[GimbalAxis::Pitch.slot()].unwrap(),
        [
            f64::from(deg_limit_to_inward_rad_f32(-15.0, false)),
            f64::from(deg_limit_to_inward_rad_f32(20.0, true)),
        ]
    );
    assert_eq!(resolved.topology_sha256, board_topo_sha);
    assert_eq!(resolved.limits_sha256, Some(board_limits_sha));

    // Omitting limits.json when require_body_limits=true fails closed with InvalidInput.
    assert_eq!(
        load_verified_topology_and_limits(
            &board_topo_path,
            None,
            TopologyLoadOptions {
                require_body_limits: true,
                ..TopologyLoadOptions::default()
            }
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidInput
    );

    // SHA-256 mismatch fails closed with PermissionDenied.
    let wrong_sha = [0xAA; 32];
    assert_eq!(
        load_verified_topology_and_limits(
            &board_topo_path,
            Some(&board_limits_path),
            TopologyLoadOptions {
                expected_topology_sha256: Some(&wrong_sha),
                ..TopologyLoadOptions::default()
            }
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::PermissionDenied
    );

    // 2. Simulation layout: inline limits in resolved-topology.json intersected with resolved-limits.json.
    let sim_topo = json!({
        "control_hz": 50,
        "joints": [
            {"assembly_index": 0, "name": "j0", "domain": "body", "min_rad": -1.2, "max_rad": 0.8},
            {"assembly_index": 1, "name": "head_pitch", "domain": "gimbal", "role": "pitch", "min_deg": -45.0, "max_deg": 45.0}
        ]
    });
    let sim_limits = json!({
        "body_joints": [
            {"joint": "j0", "min_rad": -0.9, "max_rad": 1.1}
        ],
        "gimbal": {
            "pitch_deg": [-30.0, 60.0]
        }
    });
    let sim_topo_path = dir.join("resolved-topology.json");
    let sim_limits_path = dir.join("resolved-limits.json");
    fs::write(&sim_topo_path, serde_json::to_vec(&sim_topo).unwrap()).unwrap();
    fs::write(&sim_limits_path, serde_json::to_vec(&sim_limits).unwrap()).unwrap();
    let merged = load_verified_topology_and_limits(
        &sim_topo_path,
        Some(&sim_limits_path),
        TopologyLoadOptions {
            require_body_limits: true,
            require_gimbal_limits: true,
            ..TopologyLoadOptions::default()
        },
    )
    .expect("sim topology + limits intersection must succeed");
    assert_eq!(merged.body_joint_limit(0), Some([-0.9, 0.8]));
    assert_eq!(
        merged.gimbal.axis(GimbalAxis::Pitch).unwrap().limits_f32(),
        Some([
            deg_limit_to_inward_rad_f32(-30.0, false),
            deg_limit_to_inward_rad_f32(45.0, true),
        ])
    );

    // 3. Reject malformed topology and limits inputs fail-closed.
    for bad_topo in [
        json!({"joints": [{"assembly_index": 1, "name": "j1", "domain": "body"}, {"assembly_index": 0, "name": "j0", "domain": "body"}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "arm"}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body"}, {"assembly_index": 1, "name": "j0", "domain": "gimbal", "role": "yaw"}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body", "min_rad": -1.0, "max_rad": 1.0}, {"assembly_index": 1, "name": "j1", "domain": "body"}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body", "min_rad": 1.0, "max_rad": 1.0}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body", "min_deg": -10.0, "min_rad": -0.2, "max_rad": 0.2}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body"}, {"assembly_index": 1, "name": "g", "domain": "gimbal"}]}),
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body"}, {"assembly_index": 1, "name": "g", "domain": "gimbal", "role": 1}]}),
        json!({"body_joints": ["j0"]}),
    ] {
        let bytes = serde_json::to_vec(&bad_topo).unwrap();
        assert_eq!(
            parse_topology_bytes(&bytes, None).unwrap_err().kind(),
            io::ErrorKind::InvalidData,
            "bad topology must fail closed: {bad_topo}"
        );
    }

    for bad_limits in [
        json!({"joints": [{"assembly_index": 0, "name": "j0", "domain": "body", "min_rad": -0.5, "max_rad": 0.5}]}),
        json!({"body_joints": [{"assembly_index": 0, "name": "j0", "min_rad": -0.5, "max_rad": 0.5}]}),
        json!({"body_joints": [{"joint": "j0", "min_rad": 0.9, "max_rad": 1.5}]}),
        json!({"body_joints": [{"joint": "j0", "min_rad": -0.5, "max_rad": 0.5}], "gimbal": {"pitch_deg": [-15.0, 15.0], "pitch_rad": [-0.2, 0.2]}}),
    ] {
        let p = dir.join("bad-limits.json");
        fs::write(&p, serde_json::to_vec(&bad_limits).unwrap()).unwrap();
        assert_eq!(
            load_verified_topology_and_limits(
                &sim_topo_path,
                Some(&p),
                TopologyLoadOptions::default()
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData,
            "bad limits must fail closed: {bad_limits}"
        );
    }

    // 4. PlatformInfo cross-check detects digest and limit drift cleanly.
    let snap = MotionSnapshot {
        boot_id: 77,
        hal_boot_id: 88,
        connection_epoch: 1,
        authority_epoch: 1,
        generation: 1,
        gimbal_generation: 1,
        mode: MotionMode::Standby,
        phase: MotionPhase::Idle,
        termination_reason: TerminationReason::None,
        reflex_armed: false,
        reflex_active: false,
        reflex_trigger_seq: 0,
        slot: 1,
        sampled_at_ns: 1,
        active_policy_id: None,
        safety: DeviceGuardSnapshot::fail_closed(),
        joint_valid_mask: 0,
        joint_position_invalid_mask: 0,
        joint_torque_on_mask: 0,
        joint_fault_mask: 0,
        joint_position_rad: [0.0; MAX_BODY_JOINTS],
        joint_velocity_rad_per_s: [0.0; MAX_BODY_JOINTS],
        joint_raw_position_word: [0; MAX_BODY_JOINTS],
        gimbal_position_rad: [0.0; 3],
        gimbal_commanded_rad: [0.0; 3],
        gimbal_uncertainty_rad: [0.0; 3],
        gimbal_run_state: GimbalRunState::Stopped,
        gimbal_stop_confirmed: true,
        gimbal_sample_ns: 1,
        gimbal_valid_mask: 0,
        gimbal_fault_code: 0,
        gimbal_calibrated_mask: 0,
        imu_valid: false,
        imu_projected_gravity: [0.0; 3],
        imu_angular_velocity_rad_per_s: [0.0; 3],
        imu_orientation_wxyz: None,
        pressure: None,
        touch: None,
        rt_timing: None,
        body_electrical: None,
        joint_bus_voltage_mv: Vec::new(),
        joint_temperature_c: Vec::new(),
        joint_current_ma: Vec::new(),
        ready_off: false,
    };
    let mut info = PlatformInfo {
        boot_id: 77,
        hal_boot_id: 88,
        hal_capabilities: 0,
        active_release: ActiveRelease {
            revision: 1,
            platform_digest: [0x11; 32],
            catalog_digest: [0x22; 32],
            approval_digest: [0x33; 32],
            catalog_generation: 1,
        },
        topology_sha256: merged.topology_sha256,
        calibration_sha256: [0x44; 32],
        resolved_limits_sha256: merged.limits_sha256.unwrap(),
        control_period_ns: CONTROL_PERIOD_NS,
        body_joints: vec![PlatformJointInfo {
            assembly_index: 0,
            name: "j0".into(),
            min_rad: Some(-0.9),
            max_rad: Some(0.8),
        }],
        policies: Vec::new(),
    };
    assert!(merged.verify_platform_info(&snap, &info).is_ok());
    info.body_joints[0].max_rad = Some(0.5);
    assert!(merged.verify_platform_info(&snap, &info).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn core_config_peer_uid_and_username_xor_resolution_and_json_roundtrip() {
    // Timing validation & topology_body_mask ceiling.
    assert!(KernelTimingConfig::default().validate().is_ok());
    let equal_budget = KernelTimingConfig {
        period_ns: CONTROL_PERIOD_NS,
        inference_budget_ns: 15_000_000,
        adopt_budget_ns: 15_000_000,
        ..KernelTimingConfig::default()
    };
    assert_eq!(
        equal_budget.validate().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(topology_body_mask(0), 0);
    assert_eq!(topology_body_mask(12), 0x0FFF);
    assert_eq!(topology_body_mask(23), VALID_BODY_JOINT_MASK);
    assert_eq!(topology_body_mask(32), VALID_BODY_JOINT_MASK);

    // Safe /etc/passwd parser tests for dynamic systemd-sysusers accounts.
    let sample_passwd = "\
# comment line
root:x:0:0:root:/root:/bin/bash
hal-daemon:x:993:993:HAL daemon:/nonexistent:/usr/sbin/nologin
onboard-app:x:994:994:Onboard App:/nonexistent:/usr/sbin/nologin
sentinel:x:4294967295:65534:bad:/nonexistent:/usr/sbin/nologin
";
    assert_eq!(
        resolve_os_user_uid_from_passwd_str(sample_passwd, "root").unwrap(),
        0
    );
    assert_eq!(
        resolve_os_user_uid_from_passwd_str(sample_passwd, "hal-daemon").unwrap(),
        993
    );
    assert_eq!(
        resolve_os_user_uid_from_passwd_str(sample_passwd, "onboard-app").unwrap(),
        994
    );
    assert_eq!(
        resolve_os_user_uid_from_passwd_str(sample_passwd, "missing-user")
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(
        resolve_os_user_uid_from_passwd_str(sample_passwd, "sentinel")
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    for bad_name in ["", " root", "bad:user", "bad user", "bad\0user"] {
        assert_eq!(
            resolve_os_user_uid_from_passwd_str(sample_passwd, bad_name)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }
    // Live lookup of root on Linux.
    assert_eq!(resolve_os_user_uid("root").unwrap(), 0);

    // XOR resolution rules (`uid` vs `user`).
    assert_eq!(
        resolve_peer_uid(Some(1001), None, "app_uid", "app_user").unwrap(),
        1001
    );
    assert_eq!(
        resolve_peer_uid(None, Some("root"), "app_uid", "app_user").unwrap(),
        0
    );
    assert_eq!(
        resolve_peer_uid(Some(1001), Some("root"), "app_uid", "app_user")
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        resolve_peer_uid(None, None, "app_uid", "app_user")
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        resolve_peer_uid(Some(u32::MAX), None, "app_uid", "app_user")
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );

    // Full typed CoreConfig + PolicyConfigEntry JSON round-trip with deny_unknown_fields.
    let mut cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: PathBuf::from("/run/onboard-hal/hal-rt.sock"),
        control_socket: PathBuf::from("/run/robot-core/control.sock"),
        active_release_path: PathBuf::from("/var/lib/onboard/active-release.bin"),
        app_uid: None,
        app_user: Some("root".to_owned()),
        hal_uid: Some(1000),
        hal_user: None,
        target_domain: TargetDomain::Board,
        enable_gimbal: true,
        require_rt_scheduling: true,
        timing: KernelTimingConfig::default(),
        ort_library_path: None,
        topology_path: PathBuf::from("/etc/onboard/robot-sim/topology.json"),
        resolved_limits_path: Some(PathBuf::from("/etc/onboard/robot-sim/limits.json")),
        joint_names: vec!["j0".to_owned()],
        topology_sha256: "11".repeat(32),
        calibration_sha256: "22".repeat(32),
        resolved_limits_sha256: "33".repeat(32),
        approval_digest_sha256: "77".repeat(32),
        trial_override: false,
        policies: vec![PolicyConfigEntry {
            policy_id: "walk".to_owned(),
            model_path: PathBuf::from("walk.onnx"),
            contract_path: PathBuf::from("contract.json"),
            entry_digest_sha256: "44".repeat(32),
            model_sha256: "55".repeat(32),
            contract_sha256: "66".repeat(32),
            reference_sha256: None,
            board_motion_allowed: true,
            reference_path: None,
            motion_contract: Some("walk_v1".to_owned()),
            traversal: Some(ReferenceTraversal::ForwardTrajectory),
            reference_limits: Some(ReferenceProgramLimits {
                entry_joint_error_rad: 0.2,
                entry_gravity_error_rad: 0.2,
                entry_angular_speed_rad_per_s: 0.5,
                tracking_gravity_error_rad: 0.4,
                tracking_angular_speed_rad_per_s: 1.5,
            }),
            phase_ramp_duration_ms: Some(1000),
            tracking_angular_speed_rad_per_s: Some(1.5),
            channels: Some(vec![SkillChannelSpec {
                id: "vx".to_owned(),
                scale_exp: -3,
                min_ticks: -500,
                max_ticks: 500,
                origin_ticks: 0,
                step_ticks: 50,
                default_ticks: 0,
                dynamics: ChannelDynamics::Rate,
                unit: "m/s".to_owned(),
                reference_frame: "body".to_owned(),
            }]),
            stop_behavior: Some(AuthorizedStopBehavior::ZeroRates {
                zero_channel_ids: BTreeSet::from(["vx".to_owned()]),
                ramp: StopRamp::ImmediateZero,
                stop_adoption_budget_ms: 40,
                settled_confirm_ms: 500,
            }),
            entry_gate: Some(EntryGate {
                poses: vec![EntryPoseSpec {
                    seed: Some(1),
                    projected_gravity: [0.0, 0.0, -1.0],
                    joint_positions_rad: Some(BTreeMap::from([("j0".to_owned(), 0.0)])),
                    reset_joint_targets_rad: None,
                }],
                handoff_poses: Vec::new(),
                first_pose_only: false,
                max_joint_error_rad: 0.2,
                joint_rmse_rad: None,
                gravity_error_rad: 0.2,
                angular_speed_rad_per_s: Some(0.5),
            }),
            settling: None,
            joint_mapping: None,
            default_actuation: Some(DefaultActuationConfig {
                active_mask: Some(1),
                kp_scale: Some(1.0),
                kd_scale: Some(1.0),
            }),
            safety_reflex: None,
        }],
    };
    assert_eq!(cfg.resolve_peer_uids().unwrap(), (0, 1000));
    let json_text = serde_json::to_string(&cfg).unwrap();
    let decoded: CoreConfig = serde_json::from_str(&json_text).unwrap();
    assert_eq!(decoded, cfg);

    // Unknown field in PolicyConfigEntry is rejected fail-closed.
    let mut bad_val: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    bad_val["policies"][0]["rogue_field"] = json!(true);
    assert!(serde_json::from_value::<CoreConfig>(bad_val).is_err());

    // Omitting mandatory `trial_override` MUST fail closed (no serde(default) shim).
    let mut missing_trial: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    missing_trial
        .as_object_mut()
        .unwrap()
        .remove("trial_override");
    assert!(serde_json::from_value::<CoreConfig>(missing_trial).is_err());

    // `compute_approval_digest_v1`: deterministic, order-invariant, path-relocation-invariant,
    // domain-separated on `trial_override`, rejects duplicate policy_id, and sensitive to ANY
    // timing/stopping or policy field!
    let timing = cfg.timing;
    let d_verified = onboard_robot_control_sdk::compute_approval_digest_v1(
        &[0x11; 32],
        &[0x22; 32],
        &timing,
        &cfg.policies,
        false,
    )
    .unwrap();
    let d_trial = onboard_robot_control_sdk::compute_approval_digest_v1(
        &[0x11; 32],
        &[0x22; 32],
        &timing,
        &cfg.policies,
        true,
    )
    .unwrap();
    assert_ne!(d_verified, d_trial);
    let mut timing_vel = timing;
    timing_vel.settle_velocity_threshold_rad_per_s += 0.05;
    assert_ne!(
        d_verified,
        onboard_robot_control_sdk::compute_approval_digest_v1(
            &[0x11; 32],
            &[0x22; 32],
            &timing_vel,
            &cfg.policies,
            false,
        )
        .unwrap()
    );
    let mut timing_timeout = timing;
    timing_timeout.settle_timeout_ms += 100;
    assert_ne!(
        d_verified,
        onboard_robot_control_sdk::compute_approval_digest_v1(
            &[0x11; 32],
            &[0x22; 32],
            &timing_timeout,
            &cfg.policies,
            false,
        )
        .unwrap()
    );
    let mut relocated = cfg.policies.clone();
    relocated[0].model_path = PathBuf::from("/alt/dir/walk.onnx");
    assert_eq!(
        onboard_robot_control_sdk::compute_approval_digest_v1(
            &[0x11; 32],
            &[0x22; 32],
            &timing,
            &relocated,
            false
        )
        .unwrap(),
        d_verified
    );
    let mut p2 = cfg.policies[0].clone();
    p2.policy_id = "stand".to_owned();
    let ab = onboard_robot_control_sdk::compute_approval_digest_v1(
        &[0x11; 32],
        &[0x22; 32],
        &timing,
        &[cfg.policies[0].clone(), p2.clone()],
        false,
    )
    .unwrap();
    let ba = onboard_robot_control_sdk::compute_approval_digest_v1(
        &[0x11; 32],
        &[0x22; 32],
        &timing,
        &[p2, cfg.policies[0].clone()],
        false,
    )
    .unwrap();
    assert_eq!(ab, ba);
    assert!(
        onboard_robot_control_sdk::compute_approval_digest_v1(
            &[0x11; 32],
            &[0x22; 32],
            &timing,
            &[cfg.policies[0].clone(), cfg.policies[0].clone()],
            false,
        )
        .is_err()
    );
    cfg.policies[0].board_motion_allowed = false;
    let d_mut = onboard_robot_control_sdk::compute_approval_digest_v1(
        &[0x11; 32],
        &[0x22; 32],
        &timing,
        &cfg.policies,
        false,
    )
    .unwrap();
    assert_ne!(d_verified, d_mut);
}

#[test]
fn gimbal_command_only_clear_verify_and_reject_code_ssot_helpers() {
    // Open-loop command-only pitch: valid_mask = 0x05, uncertainty_rad[1] > 0.0, finite commanded_rad[1].
    let fb = GimbalFeedback {
        sample_ns: 100,
        valid_mask: 0x05,
        position_rad: [0.10, 0.0, -0.05],
        commanded_rad: [0.10, -0.22, -0.05],
        uncertainty_rad: [0.0, 0.087_266_46, 0.0],
        run_state: GimbalRunState::Running,
        calibrated_mask: 0x07,
        ..GimbalFeedback::default()
    };
    assert!(!gimbal_axis_is_command_only(&fb, 0));
    assert!(gimbal_axis_is_command_only(&fb, 1));
    assert!(!gimbal_axis_is_command_only(&fb, 2));
    assert_eq!(gimbal_axis_known_angle_rad(&fb, 0), Some(0.10));
    assert_eq!(gimbal_axis_known_angle_rad(&fb, 1), Some(-0.22));
    assert_eq!(gimbal_axis_known_angle_rad(&fb, 2), Some(-0.05));

    // Non-command-only invalid axis (`uncertainty_rad[1] == 0.0`) returns None.
    let mut fb_unknown = fb;
    fb_unknown.uncertainty_rad[1] = 0.0;
    assert!(!gimbal_axis_is_command_only(&fb_unknown, 1));
    assert_eq!(gimbal_axis_known_angle_rad(&fb_unknown, 1), None);

    // HWI RejectCode re-export parity.
    assert_eq!(RejectCode::UnconfirmedAxesRemain.code(), 13);
    assert_eq!(reject_code_label(13), "unconfirmed_axes_remain");

    // A6: MotionSnapshot::clear_allowed() allows ClearEStop even with unconfirmed axes so HAL ClearVerify can run!
    let mut snap = MotionSnapshot {
        boot_id: 1,
        hal_boot_id: 2,
        connection_epoch: 1,
        authority_epoch: 1,
        generation: 1,
        gimbal_generation: 1,
        mode: MotionMode::Standby,
        phase: MotionPhase::Idle,
        termination_reason: TerminationReason::None,
        reflex_armed: false,
        reflex_active: false,
        reflex_trigger_seq: 0,
        slot: 1,
        sampled_at_ns: 1,
        active_policy_id: None,
        safety: DeviceGuardSnapshot {
            valid_until_ns: 1000,
            estop_epoch: 1,
            last_estop_trip_id: 0,
            clear_ack_seq: 0,
            clear_reject_code: 0,
            estop_latched: false,
            output_inhibited: true,
            boot_inhibited: true,
            fault_mask: 0,
            unconfirmed_mask: 0x0007,
        },
        joint_valid_mask: 0,
        joint_position_invalid_mask: 0,
        joint_torque_on_mask: 0,
        joint_fault_mask: 0,
        joint_position_rad: [0.0; MAX_BODY_JOINTS],
        joint_velocity_rad_per_s: [0.0; MAX_BODY_JOINTS],
        joint_raw_position_word: [0; MAX_BODY_JOINTS],
        gimbal_position_rad: [0.0; 3],
        gimbal_commanded_rad: [0.0; 3],
        gimbal_uncertainty_rad: [0.0; 3],
        gimbal_run_state: GimbalRunState::Stopped,
        gimbal_stop_confirmed: true,
        gimbal_sample_ns: 1,
        gimbal_valid_mask: 0,
        gimbal_fault_code: 0,
        gimbal_calibrated_mask: 0,
        imu_valid: false,
        imu_projected_gravity: [0.0; 3],
        imu_angular_velocity_rad_per_s: [0.0; 3],
        imu_orientation_wxyz: None,
        pressure: None,
        touch: None,
        rt_timing: None,
        body_electrical: None,
        joint_bus_voltage_mv: Vec::new(),
        joint_temperature_c: Vec::new(),
        joint_current_ma: Vec::new(),
        ready_off: false,
    };
    assert!(snap.clear_required());
    assert!(snap.clear_allowed());
    assert!(!snap.motion_allowed());
    // Recovered latched fault (safety.fault_mask != 0, live joint_fault_mask == 0) still blocks
    // motion_allowed() but permits clear_allowed() so ClearEStop can clear the latch on HAL.
    snap.safety.fault_mask = 1;
    assert!(!snap.motion_allowed());
    assert!(snap.clear_allowed());
    // Active live hardware fault still blocks clear_allowed().
    snap.joint_fault_mask = 1;
    assert!(!snap.clear_allowed());
}
