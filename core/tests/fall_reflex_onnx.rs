// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Real fall-reflex ONNX cold verification, platform `limits.json` gimbal intersection (`P1-09`),
//! strict `SafetyReflexIoContract` v2 validation (`P1-10`), and board-domain safety-gate check.

use onboard_hardware_sdk::{
    hex::format_hex_32,
    release::{ActiveRelease, encode_platform_digest_preimage, persist_active_release},
};
use onboard_robot_control_core::{
    CoreConfig, KernelTimingConfig, PolicyConfigEntry, PolicyPreloadOptions, PreloadOutcome,
    PreloadRequest, StopPlan, TargetDomain, cold_check_config, compute_approval_digest_v1,
    load_and_validate_base_config, preload_policies,
};
use onboard_robot_control_policy::{
    ReflexArmingSpec, ReflexAxisTarget, ReflexPolicy, ReflexSettleSpec, ReflexSpec,
    ReflexTimingSpec, ReflexTriggerSpec, SafetyReflexIoContract, qualify_inline,
};
use onboard_robot_control_sdk::{AuthorizedStopBehavior, StopRamp};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    path::PathBuf,
};

fn env_path(var: &str) -> Option<PathBuf> {
    env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn fall_reflex_spec(protocol: &str) -> ReflexSpec {
    let mut stand_ref = BTreeMap::new();
    for joint in fall_reflex_action_joints().into_iter().take(23) {
        stand_ref.insert(joint, 0.0);
    }
    ReflexSpec {
        protocol: protocol.to_owned(),
        release_id: "reflex-test-v1".to_owned(),
        timing: ReflexTimingSpec {
            sample_valid_ns: 40_000_000,
            max_slots: 45,
            unmeasured_velocity_joints: vec!["head_pitch_joint".to_owned()],
        },
        arming: ReflexArmingSpec {
            gravity_target: [0.0, 0.0, -1.0],
            max_tilt_rad: 0.2618,
            max_gyro_rad_s: 1.5,
            stable_ticks: 10,
        },
        trigger: ReflexTriggerSpec {
            hard_tilt_rad: 0.418879,
            min_tilt_rad: 0.122173,
            lead_s: 0.12,
            pred_tilt_rad: 0.401426,
            confirm_ticks: 1,
        },
        settle: ReflexSettleSpec {
            window_start_slot: 20,
            window_end_slot: 22,
            consecutive_ticks: 3,
            max_tilt_rad: 0.349066,
            max_gyro_rad_s: 0.4,
            max_joint_err_rad: 0.35,
            stand_reference_rad: stand_ref,
        },
    }
}

fn fall_reflex_action_joints() -> Vec<String> {
    [
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_pitch_joint",
        "right_wrist_yaw_joint",
        "right_wrist_roll_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_pitch_joint",
        "left_wrist_yaw_joint",
        "left_wrist_roll_joint",
        "waist_pitch_joint",
        "right_hip_pitch_joint",
        "right_hip_yaw_joint",
        "right_knee_pitch_joint",
        "right_ankle_roll_joint",
        "right_ankle_pitch_joint",
        "left_hip_pitch_joint",
        "left_hip_yaw_joint",
        "left_knee_pitch_joint",
        "left_ankle_roll_joint",
        "left_ankle_pitch_joint",
        "head_pitch_joint",
        "head_yaw_joint",
        "head_roll_joint",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn fall_reflex_contract_bytes(model_sha: &str, protocol: &str) -> Vec<u8> {
    let action_joints = fall_reflex_action_joints();
    let contract_doc = serde_json::json!({
        "contract_version": 2,
        "model_version": "fall_protection",
        "sha256": model_sha,
        "protocol": protocol,
        "input": {"name": "obs_history", "dtype": "float32", "shape": [1, 16, 253]},
        "output": {"name": "joint_target_rad", "dtype": "float32", "shape": [1, 26]},
        "history_layout": {"kind": "step_major", "steps": 16},
        "command_semantics": "safety_reflex",
        "position_joints": action_joints,
        "velocity_joints": action_joints,
        "action_joints": action_joints,
        "action_history_reset": "entry_position",
    });
    serde_json::to_vec_pretty(&contract_doc).unwrap()
}

#[test]
fn real_fall_reflex_onnx_cold_check_intersects_platform_gimbal_limits_and_fails_closed_when_missing()
 {
    let (Some(policies_dir), Some(bsp_topo_path), Some(bsp_limits_path)) = (
        env_path("ONBOARD_TEST_POLICIES_DIR"),
        env_path("ONBOARD_TEST_TOPOLOGY_PATH"),
        env_path("ONBOARD_TEST_LIMITS_PATH"),
    ) else {
        return;
    };
    let onnx_path = policies_dir.join("fall_protection.onnx");
    if !onnx_path.is_file() || !bsp_topo_path.is_file() || !bsp_limits_path.is_file() {
        return;
    }

    let tmp = std::env::temp_dir().join(format!("rc-fall-reflex-cold-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp);
    let model_bytes = fs::read(&onnx_path).unwrap();
    let protocol = qualify_inline(&model_bytes)
        .unwrap()
        .get("protocol")
        .unwrap()
        .to_owned();
    let model_sha = format!("{:x}", Sha256::digest(&model_bytes));
    let contract_bytes = fall_reflex_contract_bytes(&model_sha, &protocol);
    let contract_path = tmp.join("policy_io_contract.json");
    fs::write(&contract_path, &contract_bytes).unwrap();
    let (contract, contract_sha) = SafetyReflexIoContract::from_raw_json(&contract_bytes).unwrap();

    // Parse real BSP topology.json + limits.json via load_and_validate_base_config (P1-09).
    let topo_bytes = fs::read(&bsp_topo_path).unwrap();
    let topo_sha: [u8; 32] = Sha256::digest(&topo_bytes).into();
    let limits_bytes = fs::read(&bsp_limits_path).unwrap();
    let limits_sha: [u8; 32] = Sha256::digest(&limits_bytes).into();
    let topo_json: serde_json::Value = serde_json::from_slice(&topo_bytes).unwrap();
    let bsp_body_joints: Vec<String> = topo_json["joints"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|j| j["domain"] == "body")
        .map(|j| j["name"].as_str().unwrap().to_owned())
        .collect();
    let cal_sha = [0x55; 32];
    let timing = KernelTimingConfig::default();
    let platform_digest: [u8; 32] = Sha256::digest(encode_platform_digest_preimage(
        &topo_sha,
        &cal_sha,
        &limits_sha,
        timing.period_ns,
    ))
    .into();
    let rel_path = tmp.join("active-release.bin");
    let spec = fall_reflex_spec(&protocol);
    let policies = vec![PolicyConfigEntry {
        policy_id: "fall_protection".to_owned(),
        model_path: onnx_path.clone(),
        contract_path,
        entry_digest_sha256: format_hex_32(&[0x77; 32]),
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
        channels: None,
        stop_behavior: None,
        entry_gate: None,
        settling: None,
        joint_mapping: None,
        default_actuation: None,
        safety_reflex: Some(spec.clone()),
    }];
    let catalog_digest = [0x22; 32];
    let seal_reflex = |cfg: &mut CoreConfig| {
        let approval_digest = compute_approval_digest_v1(
            &platform_digest,
            &catalog_digest,
            &cfg.timing,
            &cfg.policies,
            cfg.trial_override,
        )
        .unwrap();
        cfg.approval_digest_sha256 = format_hex_32(&approval_digest);
        persist_active_release(
            &rel_path,
            &ActiveRelease {
                revision: 1,
                platform_digest,
                catalog_digest,
                approval_digest,
                catalog_generation: 1,
            },
        )
        .unwrap();
    };
    let mut cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: tmp.join("hal-rt.sock"),
        control_socket: tmp.join("control.sock"),
        active_release_path: rel_path.clone(),
        app_uid: Some(1000),
        app_user: None,
        hal_uid: Some(1000),
        hal_user: None,
        target_domain: TargetDomain::Simulation,
        enable_gimbal: true,
        require_rt_scheduling: false,
        timing,
        ort_library_path: None,
        topology_path: bsp_topo_path,
        resolved_limits_path: Some(bsp_limits_path),
        joint_names: bsp_body_joints,
        topology_sha256: format_hex_32(&topo_sha),
        calibration_sha256: format_hex_32(&cal_sha),
        resolved_limits_sha256: format_hex_32(&limits_sha),
        approval_digest_sha256: format_hex_32(&[0x33; 32]),
        trial_override: false,
        policies,
    };
    seal_reflex(&mut cfg);
    let cfg_path = tmp.join("core.json");
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    // Full cold_check_config passes with real platform limits.json + real fall-reflex ONNX!
    let (_, _, report) = cold_check_config(&cfg_path).unwrap();
    assert!(report.ok);
    assert_eq!(report.validated_policies[0].axis_count, 26);

    // P0-04: Mutating a reflex parameter without re-sealing ActiveRelease MUST fail closed!
    let mut tampered_reflex = cfg.clone();
    tampered_reflex.policies[0]
        .safety_reflex
        .as_mut()
        .unwrap()
        .trigger
        .hard_tilt_rad = 1.25;
    let tampered_reflex_path = tmp.join("core-tampered-reflex.json");
    fs::write(
        &tampered_reflex_path,
        serde_json::to_vec_pretty(&tampered_reflex).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&tampered_reflex_path).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    // SafetyReflex accepts HoldCurrentTargets and CancelOnly, and rejects ZeroRates fail-closed.
    for valid_stop in [
        AuthorizedStopBehavior::HoldCurrentTargets {
            stop_adoption_budget_ms: 200,
            settled_confirm_ms: 300,
        },
        AuthorizedStopBehavior::CancelOnly,
    ] {
        let mut stop_cfg = cfg.clone();
        stop_cfg.policies[0].stop_behavior = Some(valid_stop);
        seal_reflex(&mut stop_cfg);
        let stop_cfg_path = tmp.join("core-stop-valid.json");
        fs::write(
            &stop_cfg_path,
            serde_json::to_vec_pretty(&stop_cfg).unwrap(),
        )
        .unwrap();
        assert!(cold_check_config(&stop_cfg_path).unwrap().2.ok);
    }
    let mut bad_stop_cfg = cfg.clone();
    bad_stop_cfg.policies[0].stop_behavior = Some(AuthorizedStopBehavior::ZeroRates {
        zero_channel_ids: BTreeSet::from(["vx".to_owned()]),
        ramp: StopRamp::ImmediateZero,
        stop_adoption_budget_ms: 200,
        settled_confirm_ms: 300,
    });
    seal_reflex(&mut bad_stop_cfg);
    let bad_stop_path = tmp.join("core-stop-zerorates.json");
    fs::write(
        &bad_stop_path,
        serde_json::to_vec_pretty(&bad_stop_cfg).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&bad_stop_path).unwrap_err().kind(),
        io::ErrorKind::InvalidData,
        "safety_reflex must reject ZeroRates stop_behavior fail-closed"
    );

    // R3-01: Omitting even one active body joint from stand_reference_rad MUST fail closed!
    let mut incomplete_spec = spec.clone();
    incomplete_spec
        .settle
        .stand_reference_rad
        .remove("left_hip_pitch_joint");
    let mut incomplete_cfg = cfg.clone();
    incomplete_cfg.policies[0].safety_reflex = Some(incomplete_spec);
    seal_reflex(&mut incomplete_cfg);
    let incomplete_cfg_path = tmp.join("core-missing-stand-ref.json");
    fs::write(
        &incomplete_cfg_path,
        serde_json::to_vec_pretty(&incomplete_cfg).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&incomplete_cfg_path).unwrap_err().kind(),
        io::ErrorKind::InvalidData,
        "missing active body stand_reference_rad must fail closed instead of defaulting to 0.0"
    );

    seal_reflex(&mut cfg);
    let base = load_and_validate_base_config(&cfg_path).unwrap();
    let verified = ReflexPolicy::verify_onnx_file(&onnx_path, &contract, &spec).unwrap();
    let axes = verified
        .bind_axes(
            &spec,
            &base.config.joint_names,
            &base.body_limits_rad,
            &base.gimbal_joints,
            &base.gimbal_limits_rad,
            None,
        )
        .unwrap();
    // P1-09: BSP limits.json hard limits (-30..30 deg Yaw, -15..15 deg Roll) MUST tighten ONNX range!
    let yaw_axis = axes
        .as_slice()
        .iter()
        .find(|a| a.target == ReflexAxisTarget::Gimbal(0))
        .unwrap();
    let roll_axis = axes
        .as_slice()
        .iter()
        .find(|a| a.target == ReflexAxisTarget::Gimbal(2))
        .unwrap();
    assert!((yaw_axis.target_lo + 30.0_f32.to_radians()).abs() < 1e-4);
    assert!((yaw_axis.target_hi - 30.0_f32.to_radians()).abs() < 1e-4);
    assert!((roll_axis.target_lo + 15.0_f32.to_radians()).abs() < 1e-4);
    assert!((roll_axis.target_hi - 15.0_f32.to_radians()).abs() < 1e-4);

    // R3-06: Non-empty joint_mapping rebinds renamed platform body & gimbal joints cleanly.
    let renamed_body: Vec<String> = base
        .config
        .joint_names
        .iter()
        .map(|n| format!("plat_{n}"))
        .collect();
    let renamed_gimbal: [Option<String>; 3] = base
        .gimbal_joints
        .clone()
        .map(|opt| opt.map(|n| format!("plat_{n}")));
    let mut mapping = BTreeMap::new();
    for j in fall_reflex_action_joints() {
        mapping.insert(j.clone(), format!("plat_{j}"));
    }
    let mapped_axes = verified
        .bind_axes(
            &spec,
            &renamed_body,
            &base.body_limits_rad,
            &renamed_gimbal,
            &base.gimbal_limits_rad,
            Some(&mapping),
        )
        .unwrap();
    assert_eq!(mapped_axes.len(), 26);
    assert_eq!(mapped_axes.body_mask(), axes.body_mask());
    assert_eq!(mapped_axes.gimbal_mask(), axes.gimbal_mask());

    // P1-09: Missing platform gimbal limits MUST fail closed!
    let missing_gimbal_err = verified
        .bind_axes(
            &spec,
            &base.config.joint_names,
            &base.body_limits_rad,
            &base.gimbal_joints,
            &[None, None, None],
            None,
        )
        .unwrap_err();
    assert_eq!(missing_gimbal_err.kind(), io::ErrorKind::InvalidData);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn real_fall_reflex_onnx_loads_binds_and_enforces_board_motion_gate() {
    let Some(ort_lib) = env_path("ONBOARD_TEST_ORT_LIB") else {
        return;
    };
    let Some(policies_dir) = env_path("ONBOARD_TEST_POLICIES_DIR") else {
        return;
    };
    let onnx_path = policies_dir.join("fall_protection.onnx");
    if !onnx_path.is_file() {
        return;
    }

    let tmp = std::env::temp_dir().join(format!("rc-fall-reflex-test-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp);
    let all_joints = fall_reflex_action_joints();
    let body_joints: Vec<String> = all_joints[..23].to_vec();
    let model_bytes = fs::read(&onnx_path).unwrap();
    let protocol = qualify_inline(&model_bytes)
        .unwrap()
        .get("protocol")
        .unwrap()
        .to_owned();
    let spec = fall_reflex_spec(&protocol);
    let model_sha = format!("{:x}", Sha256::digest(&model_bytes));
    let contract_bytes = fall_reflex_contract_bytes(&model_sha, &protocol);
    let contract_path = tmp.join("policy_io_contract.json");
    fs::write(&contract_path, &contract_bytes).unwrap();
    let contract_sha =
        onboard_robot_control_policy::PolicyIoContract::digest_raw_hex(&contract_bytes);
    let body_limits = vec![[-3.15, 3.15]; body_joints.len()];
    let gimbal_joints = [
        Some("head_yaw_joint".to_owned()),
        Some("head_pitch_joint".to_owned()),
        Some("head_roll_joint".to_owned()),
    ];
    let gimbal_limits = [
        Some([-std::f64::consts::FRAC_PI_6, std::f64::consts::FRAC_PI_6]),
        Some([-0.2618, 0.3491]),
        Some([-0.2618, 0.2618]),
    ];
    let release = ActiveRelease {
        revision: 1,
        platform_digest: [0x11; 32],
        approval_digest: [0x22; 32],
        catalog_digest: [0x66; 32],
        catalog_generation: 1,
    };
    let entry = PolicyConfigEntry {
        policy_id: "fall_protection".to_owned(),
        model_path: onnx_path,
        contract_path,
        entry_digest_sha256: format_hex_32(&[0x77; 32]),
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
        channels: None,
        stop_behavior: None,
        entry_gate: None,
        settling: None,
        joint_mapping: None,
        default_actuation: None,
        safety_reflex: Some(spec),
    };

    let board_err = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&entry),
        joint_names: &body_joints,
        active_release: &release,
        config_approval_digest: release.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: Some(&ort_lib),
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Board,
            body_limits_rad: &body_limits,
            gimbal_joints: &gimbal_joints,
            gimbal_limits_rad: &gimbal_limits,
        },
    })
    .err()
    .expect("Board domain must reject board_motion_allowed=false");
    assert_eq!(board_err.kind(), io::ErrorKind::PermissionDenied);

    let PreloadOutcome { catalog, .. } = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&entry),
        joint_names: &body_joints,
        active_release: &release,
        config_approval_digest: release.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: Some(&ort_lib),
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Simulation,
            body_limits_rad: &body_limits,
            gimbal_joints: &gimbal_joints,
            gimbal_limits_rad: &gimbal_limits,
        },
    })
    .unwrap();
    assert_eq!(catalog.registered.len(), 1);
    assert!(catalog.registered[0].is_safety_reflex());
    assert_eq!(catalog.registered[0].stop_plan(), StopPlan::CancelOnly);
    assert!(!catalog.registered[0].permits_stop());

    let mut hold_entry = entry.clone();
    hold_entry.stop_behavior = Some(AuthorizedStopBehavior::HoldCurrentTargets {
        stop_adoption_budget_ms: 200,
        settled_confirm_ms: 300,
    });
    let PreloadOutcome {
        catalog: hold_catalog,
        ..
    } = preload_policies(PreloadRequest {
        entries: std::slice::from_ref(&hold_entry),
        joint_names: &body_joints,
        active_release: &release,
        config_approval_digest: release.approval_digest,
        options: PolicyPreloadOptions {
            ort_library_path: Some(&ort_lib),
            timing: KernelTimingConfig::default(),
            base_dir: None,
            target_domain: TargetDomain::Simulation,
            body_limits_rad: &body_limits,
            gimbal_joints: &gimbal_joints,
            gimbal_limits_rad: &gimbal_limits,
        },
    })
    .unwrap();
    let StopPlan::HoldCurrentTargets(settle) = hold_catalog.registered[0].stop_plan() else {
        panic!("expected StopPlan::HoldCurrentTargets");
    };
    assert!(hold_catalog.registered[0].permits_stop());
    assert_eq!(settle.adoption_budget_ns, Some(200_000_000));
    assert_eq!(settle.settle_timeout_ns, 500_000_000);
    let preloaded = catalog.safety_reflex.as_ref().unwrap();
    let slot = &catalog.worker_slots[0];
    assert_eq!(preloaded.layout.history_len, 16);
    assert_eq!(preloaded.layout.frame_dim, 253);
    assert_eq!(preloaded.layout.axis_count, 26);
    assert_eq!(slot.snapshot_words(), 16 * 253);
    assert_eq!(slot.action_words(), 26);
    let bound = preloaded.bound_axes.as_slice();
    assert_eq!(bound[23].target, ReflexAxisTarget::Gimbal(1));
    assert_eq!(bound[24].target, ReflexAxisTarget::Gimbal(0));
    assert_eq!(bound[25].target, ReflexAxisTarget::Gimbal(2));
    assert!((bound[24].target_hi - std::f32::consts::FRAC_PI_6).abs() < 1e-4);
    assert!((bound[25].target_hi - 0.2618).abs() < 1e-4);

    let _ = fs::remove_dir_all(&tmp);
}
