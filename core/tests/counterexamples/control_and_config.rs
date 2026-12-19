// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! `SO_PEERCRED` peer role policy, offline `--check-config` provenance/digest/timing validation,
//! `PreparePlayback` release binding, and physical `OutOfLimits` enforcement invariants.

use crate::harness::{
    device_state, make_intent, make_kernel_with_limits, minimal_inline_onnx_bytes,
    platform_digest_v2, rel, rel_with_platform, temp_path, write_bsp_topology_json,
    write_hardware_limits_json,
};
use onboard_hardware_sdk::{
    hex::format_hex_32,
    release::{ActiveRelease, persist_active_release},
};
use onboard_robot_control_core::{
    CONTROL_PERIOD_NS, ControlPeerPolicy, CoreConfig, DefaultActuationConfig, KernelTimingConfig,
    PolicyConfigEntry, TargetDomain, cold_check_config, compute_approval_digest_v1,
    load_and_validate_base_config,
};
use onboard_robot_control_policy::test_fixtures::{single_pose_entry_gate, walk_channel_specs};
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, ControlErrorCode, ControlRequest, ControlResponse, MAX_BODY_JOINTS,
    ManualTarget, PeerIdentity, PlaybackWaypoint, StopRamp, monotonic_ns,
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, io, path::Path};

#[test]
fn peer_policy_authorizes_only_app_uid_and_rejects_invalid_uids() {
    let policy = ControlPeerPolicy { app_uid: 1001 };
    assert!(policy.is_authorized(PeerIdentity {
        pid: 1,
        uid: 1001,
        gid: 1001,
    }));
    assert!(!policy.is_authorized(PeerIdentity {
        pid: 2,
        uid: 1002,
        gid: 1002,
    }));
    assert!(!policy.is_authorized(PeerIdentity {
        pid: 3,
        uid: 0,
        gid: 0,
    }));

    let sentinel = ControlPeerPolicy { app_uid: u32::MAX };
    assert!(!sentinel.is_authorized(PeerIdentity {
        pid: 4,
        uid: u32::MAX,
        gid: u32::MAX,
    }));
}

#[test]
fn out_of_limits_manual_and_playback_and_release_mismatch_rejected() {
    let r1 = rel(1, 0x33, 1);
    let limits: Vec<[f64; 2]> = (0..MAX_BODY_JOINTS).map(|_| [-0.5, 0.5]).collect();
    let (mut kernel, table, mut hal) = make_kernel_with_limits(r1, limits);
    let now = monotonic_ns();
    let _ = kernel.tick_rt(&device_state(1, now, 0, 0.0), now, &mut hal);

    assert!(matches!(
        kernel.handle_control_request(ControlRequest::GetSnapshot, &table, now, &mut hal),
        ControlResponse::Snapshot(_)
    ));
    assert!(matches!(
        kernel.handle_control_request(ControlRequest::GetPlatformInfo, &table, now, &mut hal),
        ControlResponse::PlatformInfo(_)
    ));

    // Out-of-limits Manual target rejected off-RT with OutOfLimits.
    let ep = kernel.authority_epoch();
    let mut bad_target = [0.0f32; MAX_BODY_JOINTS];
    bad_target[0] = 0.75;
    let manual_oob = kernel.handle_control_request(
        ControlRequest::StartManual {
            intent: make_intent(kernel.boot_id(), kernel.generation(), r1),
            target: ManualTarget {
                joint_mask: 0x01,
                target_rad: bad_target,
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
        manual_oob,
        ControlResponse::Rejected {
            code: ControlErrorCode::OutOfLimits,
            ..
        }
    ));

    // Out-of-limits PreparePlayback waypoint rejected off-RT with OutOfLimits.
    let pb_oob = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: None,
            kd_scale: None,
            waypoints: vec![PlaybackWaypoint {
                elapsed_ms: 0,
                joint_mask: 0x01,
                positions_rad: bad_target,
            }],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        pb_oob,
        ControlResponse::Rejected {
            code: ControlErrorCode::OutOfLimits,
            ..
        }
    ));

    // Mismatched platform_digest on PreparePlayback rejected with ReleaseMismatch.
    let pb_bad_rel = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: [0x99; 32],
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: None,
            kd_scale: None,
            waypoints: vec![PlaybackWaypoint {
                elapsed_ms: 0,
                joint_mask: 0x01,
                positions_rad: [0.0; MAX_BODY_JOINTS],
            }],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        pb_bad_rel,
        ControlResponse::Rejected {
            code: ControlErrorCode::ReleaseMismatch,
            ..
        }
    ));

    // Negative PreparePlayback gain scale is rejected fail-closed off-RT.
    let pb_bad_gain = kernel.handle_control_request(
        ControlRequest::PreparePlayback {
            platform_digest: r1.platform_digest,
            approval_digest: r1.approval_digest,
            catalog_generation: r1.catalog_generation,
            kp_scale: Some(-0.1),
            kd_scale: Some(0.0),
            waypoints: vec![PlaybackWaypoint {
                elapsed_ms: 0,
                joint_mask: 0x01,
                positions_rad: [0.0; MAX_BODY_JOINTS],
            }],
        }
        .fenced(ep),
        &table,
        now,
        &mut hal,
    );
    assert!(matches!(
        pb_bad_gain,
        ControlResponse::Rejected {
            code: ControlErrorCode::InvalidRequest,
            ..
        }
    ));
}

fn write_test_policy_files(dir: &Path, joints: &[&str]) -> (String, String, PolicyConfigEntry) {
    let model_bytes = minimal_inline_onnx_bytes("velocity_command");
    let model_sha = format!("{:x}", Sha256::digest(&model_bytes));
    let model_path = dir.join("walk.onnx");
    fs::write(&model_path, &model_bytes).unwrap();

    let contract_doc = serde_json::json!({
        "contract_version": 2,
        "model_version": "test-v1",
        "sha256": model_sha,
        "command_semantics": "velocity_command",
        "action_history_reset": "zero_action",
        "history_layout": { "kind": "single_step" },
        "input": { "name": "obs", "dtype": "float32", "shape": [1, 3 + joints.len()] },
        "output": { "name": "act", "dtype": "float32", "shape": [1, joints.len()] },
        "observation_terms": [
            { "kind": "command", "width": 3, "channel_ids": ["vx", "vy", "wz"] },
            { "kind": "joint_positions", "delay_ticks": 0 }
        ],
        "action_joints": joints,
        "position_joints": joints,
        "velocity_joints": joints
    });
    let contract_bytes = serde_json::to_vec_pretty(&contract_doc).unwrap();
    let contract_sha = format!("{:x}", Sha256::digest(&contract_bytes));
    let contract_path = dir.join("walk.contract.json");
    fs::write(&contract_path, &contract_bytes).unwrap();

    let entry = PolicyConfigEntry {
        policy_id: "walk".into(),
        model_path,
        contract_path,
        entry_digest_sha256: format_hex_32(&[0xAA; 32]),
        model_sha256: model_sha.clone(),
        contract_sha256: contract_sha.clone(),
        reference_sha256: None,
        board_motion_allowed: true,
        reference_path: None,
        motion_contract: None,
        traversal: None,
        reference_limits: None,
        phase_ramp_duration_ms: None,
        tracking_angular_speed_rad_per_s: None,
        channels: Some(walk_channel_specs((-300, 300), 300, "rad/s")),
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
    (model_sha, contract_sha, entry)
}

#[test]
fn cold_check_config_enforces_paths_provenance_digests_timing_and_deferred_base_reads() {
    let rel_path = temp_path("cold-check");
    let dir = rel_path.parent().unwrap();
    let joints = ["j0", "j1", "j2", "j3"];
    let topo_path = dir.join("topology.json");
    let topo_hex = write_bsp_topology_json(&topo_path, &joints);
    let limits_path = dir.join("limits.json");
    let limits_hex = write_hardware_limits_json(&limits_path, &joints, &[[-1.0, 1.0]; 4]);
    let cal_hex = format_hex_32(&[0x22; 32]);
    let p_digest = platform_digest_v2(&topo_hex, &cal_hex, &limits_hex, CONTROL_PERIOD_NS);
    let (_m_sha, _c_sha, entry) = write_test_policy_files(dir, &joints);
    let policies = vec![entry.clone()];
    let mut active: ActiveRelease = rel_with_platform(1, 0x77, 1, p_digest);
    active.approval_digest = compute_approval_digest_v1(
        &active.platform_digest,
        &active.catalog_digest,
        &KernelTimingConfig::default(),
        &policies,
        false,
    )
    .unwrap();
    persist_active_release(&rel_path, &active).unwrap();

    let base_cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: dir.join("hal-rt.sock"),
        control_socket: dir.join("control.sock"),
        active_release_path: rel_path.clone(),
        app_uid: Some(1001),
        app_user: None,
        hal_uid: Some(1000),
        hal_user: None,
        target_domain: TargetDomain::Board,
        enable_gimbal: false,
        require_rt_scheduling: false,
        timing: KernelTimingConfig::default(),
        ort_library_path: None,
        topology_path: topo_path.clone(),
        resolved_limits_path: Some(limits_path.clone()),
        joint_names: joints.iter().map(|s| (*s).to_owned()).collect(),
        topology_sha256: topo_hex.clone(),
        calibration_sha256: cal_hex.clone(),
        resolved_limits_sha256: limits_hex.clone(),
        approval_digest_sha256: format_hex_32(&active.approval_digest),
        trial_override: false,
        policies,
    };

    let cfg_path = dir.join("robot-core.json");
    fs::write(&cfg_path, serde_json::to_vec_pretty(&base_cfg).unwrap()).unwrap();
    let (_, _, report) = cold_check_config(&cfg_path).expect("valid config must pass cold check");
    assert!(report.ok);
    assert_eq!(report.validated_policies.len(), 1);

    // Reject post-seal tampering of stopping safety timing parameters.
    let mut bad_timing = base_cfg.clone();
    bad_timing.timing.settle_velocity_threshold_rad_per_s += 0.1;
    let bad_timing_path = dir.join("bad-timing.json");
    fs::write(
        &bad_timing_path,
        serde_json::to_vec_pretty(&bad_timing).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&bad_timing_path).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    // Reject /dev/* path.
    let mut bad_dev = base_cfg.clone();
    bad_dev.hal_rt_socket = "/dev/null".into();
    let bad_dev_path = dir.join("bad-dev.json");
    fs::write(&bad_dev_path, serde_json::to_vec_pretty(&bad_dev).unwrap()).unwrap();
    assert_eq!(
        cold_check_config(&bad_dev_path).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    // Reject SQLite path.
    let mut bad_db = base_cfg.clone();
    bad_db.active_release_path = dir.join("state.sqlite3");
    let bad_db_path = dir.join("bad-db.json");
    fs::write(&bad_db_path, serde_json::to_vec_pretty(&bad_db).unwrap()).unwrap();
    assert_eq!(
        cold_check_config(&bad_db_path).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );

    // Reject missing hal_uid (required explicit field) and u32::MAX sentinel UIDs.
    let mut no_hal_json = serde_json::to_value(&base_cfg).unwrap();
    no_hal_json.as_object_mut().unwrap().remove("hal_uid");
    let no_hal_path = dir.join("no-hal-uid.json");
    fs::write(
        &no_hal_path,
        serde_json::to_vec_pretty(&no_hal_json).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&no_hal_path).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    let mut max_uid_cfg = base_cfg.clone();
    max_uid_cfg.hal_uid = Some(u32::MAX);
    let max_hal_path = dir.join("max-hal-uid.json");
    fs::write(
        &max_hal_path,
        serde_json::to_vec_pretty(&max_uid_cfg).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&max_hal_path).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    let mut max_app_cfg = base_cfg.clone();
    max_app_cfg.app_uid = Some(u32::MAX);
    let max_app_path = dir.join("max-app-uid.json");
    fs::write(
        &max_app_path,
        serde_json::to_vec_pretty(&max_app_cfg).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&max_app_path).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );

    // Reject missing effective body limits (limits-less topology with resolved_limits_path=None)
    // even in Simulation mode — strict provenance is always enforced.
    let mut no_limits_cfg = base_cfg.clone();
    no_limits_cfg.target_domain = TargetDomain::Simulation;
    no_limits_cfg.resolved_limits_path = None;
    let no_limits_path = dir.join("no-limits.json");
    fs::write(
        &no_limits_path,
        serde_json::to_vec_pretty(&no_limits_cfg).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cold_check_config(&no_limits_path).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );

    // Reject mismatched or zero approval_digest_sha256 against ActiveRelease (P0-04).
    let mut bad_approval = base_cfg.clone();
    bad_approval.approval_digest_sha256 = format_hex_32(&[0xEE; 32]);
    let bad_approval_path = dir.join("bad-approval.json");
    fs::write(
        &bad_approval_path,
        serde_json::to_vec_pretty(&bad_approval).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&bad_approval_path)
            .err()
            .expect("mismatched approval_digest_sha256 must fail closed")
            .kind(),
        io::ErrorKind::PermissionDenied
    );
    let mut zero_approval = base_cfg.clone();
    zero_approval.approval_digest_sha256 = format_hex_32(&[0u8; 32]);
    let zero_approval_path = dir.join("zero-approval.json");
    fs::write(
        &zero_approval_path,
        serde_json::to_vec_pretty(&zero_approval).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&zero_approval_path)
            .err()
            .expect("zero approval_digest_sha256 must fail closed")
            .kind(),
        io::ErrorKind::InvalidData
    );

    // P0-04: Mutating ANY single policy behavioral parameter or `trial_override` WITHOUT re-sealing
    // ActiveRelease MUST fail closed with PermissionDenied in both base validation and --check-config!
    type TamperCase = (&'static str, fn(&mut CoreConfig));
    let tamper_cases: [TamperCase; 5] = [
        ("entry-gate", |c| {
            c.policies[0]
                .entry_gate
                .as_mut()
                .unwrap()
                .max_joint_error_rad = 0.99;
        }),
        ("gain", |c| {
            c.policies[0].default_actuation = Some(DefaultActuationConfig {
                active_mask: None,
                kp_scale: Some(1.5),
                kd_scale: None,
            });
        }),
        ("stop-plan", |c| {
            c.policies[0].stop_behavior = Some(AuthorizedStopBehavior::HoldCurrentTargets {
                stop_adoption_budget_ms: 99,
                settled_confirm_ms: 500,
            });
        }),
        ("board-flag", |c| {
            c.policies[0].board_motion_allowed = false;
        }),
        ("trial-override", |c| {
            c.trial_override = true;
        }),
    ];
    for (label, mutate) in tamper_cases {
        let mut tampered = base_cfg.clone();
        mutate(&mut tampered);
        let tampered_path = dir.join(format!("tampered-{label}.json"));
        fs::write(
            &tampered_path,
            serde_json::to_vec_pretty(&tampered).unwrap(),
        )
        .unwrap();
        assert_eq!(
            load_and_validate_base_config(&tampered_path)
                .err()
                .unwrap_or_else(|| panic!("tampered {label} must fail closed in base validation"))
                .kind(),
            io::ErrorKind::PermissionDenied,
            "tampered {label} must fail closed with PermissionDenied"
        );
        assert_eq!(
            cold_check_config(&tampered_path)
                .err()
                .unwrap_or_else(|| panic!("tampered {label} must fail closed in cold_check_config"))
                .kind(),
            io::ErrorKind::PermissionDenied,
            "tampered {label} must fail closed in cold_check_config"
        );
    }

    // Reject tampered ONNX bytes while load_and_validate_base_config defers policy file reads.
    fs::write(&entry.model_path, b"corrupted").unwrap();
    assert!(load_and_validate_base_config(&cfg_path).is_ok());
    assert!(cold_check_config(&cfg_path).is_err());

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn round2_cold_check_rejects_17_channels_non_multiple_phase_ramp_duplicate_reflex_and_nested_dev() {
    use onboard_robot_control_core::{
        PolicySlotId, RateRamp, RegisteredPolicy, RegisteredPolicyKind, SettlePlan, StopPlan,
        bind_control_socket,
    };
    use onboard_robot_control_policy::{
        ReflexArmingSpec, ReflexSettleSpec, ReflexSpec, ReflexTimingSpec, ReflexTriggerSpec,
        SettlingLimits,
    };
    use onboard_robot_control_sdk::{ChannelDynamics, MAX_SKILL_CHANNELS, SkillChannelSpec};
    use std::{collections::BTreeMap, time::Duration};

    // R2-17: Nested /dev/ control socket path rejected consistently across bind_control_socket & config.
    assert_eq!(
        bind_control_socket(Path::new("/tmp/dev/control.sock"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied
    );

    let rel_path = temp_path("r2-cold-check");
    let dir = rel_path.parent().unwrap();
    let joints = ["j0", "j1", "j2", "j3"];
    let topo_path = dir.join("topology.json");
    let topo_hex = write_bsp_topology_json(&topo_path, &joints);
    let limits_path = dir.join("limits.json");
    let limits_hex = write_hardware_limits_json(&limits_path, &joints, &[[-1.0, 1.0]; 4]);
    let cal_hex = format_hex_32(&[0x22; 32]);
    let p_digest = platform_digest_v2(&topo_hex, &cal_hex, &limits_hex, CONTROL_PERIOD_NS);
    let (_m_sha, _c_sha, valid_entry) = write_test_policy_files(dir, &joints);
    let mut active: ActiveRelease = rel_with_platform(1, 0x77, 1, p_digest);
    let seal_cfg = |active: &mut ActiveRelease, rel_path: &Path, cfg: &mut CoreConfig| {
        active.approval_digest = compute_approval_digest_v1(
            &active.platform_digest,
            &active.catalog_digest,
            &cfg.timing,
            &cfg.policies,
            cfg.trial_override,
        )
        .unwrap();
        cfg.approval_digest_sha256 = format_hex_32(&active.approval_digest);
        persist_active_release(rel_path, active).unwrap();
    };
    let mut base_cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: dir.join("hal-rt.sock"),
        control_socket: dir.join("control.sock"),
        active_release_path: rel_path.clone(),
        app_uid: Some(1001),
        app_user: None,
        hal_uid: Some(1000),
        hal_user: None,
        target_domain: TargetDomain::Board,
        enable_gimbal: false,
        require_rt_scheduling: false,
        timing: KernelTimingConfig::default(),
        ort_library_path: None,
        topology_path: topo_path,
        resolved_limits_path: Some(limits_path),
        joint_names: joints.iter().map(|s| (*s).to_owned()).collect(),
        topology_sha256: topo_hex,
        calibration_sha256: cal_hex,
        resolved_limits_sha256: limits_hex,
        approval_digest_sha256: format_hex_32(&active.approval_digest),
        trial_override: false,
        policies: vec![valid_entry.clone()],
    };
    seal_cfg(&mut active, &rel_path, &mut base_cfg);

    // R2-01 [HIGH]: 17-channel config MUST be rejected fail-closed during config loading!
    let mut seventeen_entry = valid_entry.clone();
    let seventeen_channels: Vec<SkillChannelSpec> = (0..=MAX_SKILL_CHANNELS)
        .map(|i| SkillChannelSpec {
            id: format!("c{i:02}"),
            scale_exp: -3,
            min_ticks: -100,
            max_ticks: 100,
            origin_ticks: 0,
            step_ticks: 10,
            default_ticks: if i == MAX_SKILL_CHANNELS { 50 } else { 0 },
            dynamics: ChannelDynamics::Rate,
            unit: "m/s".into(),
            reference_frame: "body".into(),
        })
        .collect();
    let all_ids: BTreeSet<String> = seventeen_channels.iter().map(|c| c.id.clone()).collect();
    seventeen_entry.channels = Some(seventeen_channels);
    seventeen_entry.stop_behavior = Some(AuthorizedStopBehavior::ZeroRates {
        zero_channel_ids: all_ids,
        ramp: StopRamp::ImmediateZero,
        stop_adoption_budget_ms: 40,
        settled_confirm_ms: 500,
    });
    let mut cfg_17 = base_cfg.clone();
    cfg_17.policies = vec![seventeen_entry];
    seal_cfg(&mut active, &rel_path, &mut cfg_17);
    let cfg_17_path = dir.join("cfg-17ch.json");
    fs::write(&cfg_17_path, serde_json::to_vec_pretty(&cfg_17).unwrap()).unwrap();
    assert_eq!(
        cold_check_config(&cfg_17_path).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    // R2-04: Self-contained normalized_phase with 21 ms phase_ramp_duration_ms on 20 ms period
    // MUST be rejected by cold --check-config (not deferred until ORT preload!).
    let sc_model_bytes = minimal_inline_onnx_bytes("normalized_phase");
    let sc_model_sha = format!("{:x}", Sha256::digest(&sc_model_bytes));
    let sc_model_path = dir.join("sc.onnx");
    fs::write(&sc_model_path, &sc_model_bytes).unwrap();
    let sc_contract = serde_json::json!({
        "contract_version": 2,
        "model_version": "sc-v1",
        "sha256": sc_model_sha,
        "command_semantics": "normalized_phase",
        "action_history_reset": "zero_action",
        "history_layout": { "kind": "single_step" },
        "input": { "name": "obs", "dtype": "float32", "shape": [1, 3 + joints.len()] },
        "output": { "name": "act", "dtype": "float32", "shape": [1, joints.len()] },
        "observation_terms": [
            { "kind": "projected_gravity", "delay_ticks": 0 },
            { "kind": "joint_positions", "delay_ticks": 0 }
        ],
        "action_joints": joints,
        "position_joints": joints,
        "velocity_joints": joints
    });
    let sc_contract_bytes = serde_json::to_vec_pretty(&sc_contract).unwrap();
    let sc_contract_sha = format!("{:x}", Sha256::digest(&sc_contract_bytes));
    let sc_contract_path = dir.join("sc.contract.json");
    fs::write(&sc_contract_path, &sc_contract_bytes).unwrap();
    let sc_entry = PolicyConfigEntry {
        policy_id: "supine".into(),
        model_path: sc_model_path,
        contract_path: sc_contract_path,
        entry_digest_sha256: format_hex_32(&[0xBB; 32]),
        model_sha256: sc_model_sha,
        contract_sha256: sc_contract_sha,
        reference_sha256: None,
        board_motion_allowed: true,
        reference_path: None,
        motion_contract: None,
        traversal: None,
        reference_limits: None,
        phase_ramp_duration_ms: Some(21), // NOT an exact multiple of 20 ms!
        tracking_angular_speed_rad_per_s: Some(5.0),
        channels: None,
        stop_behavior: None,
        entry_gate: Some(single_pose_entry_gate([0.0, 0.0, -1.0], 0.25)),
        settling: Some(SettlingLimits {
            stable_for: Duration::from_millis(200),
            readiness_timeout: Duration::from_millis(1000),
            max_sample_gap: Duration::from_millis(100),
            stable_sample_gap: Duration::from_millis(40),
            gravity_error_rad: 0.25,
            angular_speed_rad_per_s: 0.6,
            max_joint_error_rad: None,
            joint_rmse_rad: None,
            max_joint_speed_rad_per_s: None,
            hold_gravity_error_rad: None,
        }),
        joint_mapping: None,
        default_actuation: None,
        safety_reflex: None,
    };
    let mut cfg_sc = base_cfg.clone();
    cfg_sc.policies = vec![sc_entry];
    seal_cfg(&mut active, &rel_path, &mut cfg_sc);
    let cfg_sc_path = dir.join("cfg-bad-sc.json");
    fs::write(&cfg_sc_path, serde_json::to_vec_pretty(&cfg_sc).unwrap()).unwrap();
    assert_eq!(
        cold_check_config(&cfg_sc_path).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );

    // R2-05: Two safety_reflex policies MUST fail closed in load_and_validate_base_config / cold_check_config.
    let dummy_reflex_spec = ReflexSpec {
        protocol: "fp_v1".into(),
        release_id: "r1".into(),
        timing: ReflexTimingSpec {
            sample_valid_ns: 60_000_000,
            max_slots: 10,
            unmeasured_velocity_joints: Vec::new(),
        },
        arming: ReflexArmingSpec {
            gravity_target: [0.0, 0.0, -1.0],
            max_tilt_rad: 0.2,
            max_gyro_rad_s: 1.0,
            stable_ticks: 2,
        },
        trigger: ReflexTriggerSpec {
            hard_tilt_rad: 0.5,
            min_tilt_rad: 0.25,
            lead_s: 0.1,
            pred_tilt_rad: 0.4,
            confirm_ticks: 1,
        },
        settle: ReflexSettleSpec {
            window_start_slot: 1,
            window_end_slot: 9,
            consecutive_ticks: 2,
            max_tilt_rad: 0.2,
            max_gyro_rad_s: 1.0,
            max_joint_err_rad: 0.3,
            stand_reference_rad: BTreeMap::from([("j0".into(), 0.0)]),
        },
    };
    let mut r1_entry = valid_entry.clone();
    r1_entry.policy_id = "reflex_a".into();
    r1_entry.safety_reflex = Some(dummy_reflex_spec.clone());
    let mut r2_entry = valid_entry;
    r2_entry.policy_id = "reflex_b".into();
    r2_entry.safety_reflex = Some(dummy_reflex_spec);
    let mut cfg_dup_reflex = base_cfg;
    cfg_dup_reflex.policies = vec![r1_entry, r2_entry];
    seal_cfg(&mut active, &rel_path, &mut cfg_dup_reflex);
    let cfg_dup_path = dir.join("cfg-dup-reflex.json");
    fs::write(
        &cfg_dup_path,
        serde_json::to_vec_pretty(&cfg_dup_reflex).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&cfg_dup_path)
            .err()
            .expect("duplicate safety_reflex must fail")
            .kind(),
        io::ErrorKind::InvalidData
    );

    // Single-source-of-truth RegisteredPolicy::permits_stop() truth table (purely driven by StopPlan).
    let settle = SettlePlan::fallback_for_timing(&KernelTimingConfig::default());
    let ramp = RateRamp {
        rate_channel_mask: 1,
        decel_budget_ns: Some(1_000_000_000),
        specs: [onboard_robot_control_core::RateDecelChannelSpec::default(); MAX_SKILL_CHANNELS],
    };
    let mut reg = RegisteredPolicy {
        policy_id: "p".into(),
        slot_id: PolicySlotId(0),
        snapshot_words: 1,
        action_words: 1,
        active_mask: 1,
        default_kp_scale: 1.0,
        default_kd_scale: 1.0,
        kind: RegisteredPolicyKind::ChannelDriven {
            stop_plan: StopPlan::ZeroRates {
                ramp,
                settling: settle,
            },
            entry_policy: None,
        },
        approved_approval_digest: [1; 32],
        approved_catalog_generation: 1,
        approved_entry_digest: [2; 32],
    };
    assert!(reg.permits_stop());
    reg.kind = RegisteredPolicyKind::ChannelDriven {
        stop_plan: StopPlan::ZeroRates {
            ramp: RateRamp {
                decel_budget_ns: None,
                ..ramp
            },
            settling: settle,
        },
        entry_policy: None,
    };
    assert!(reg.permits_stop());
    reg.kind = RegisteredPolicyKind::ChannelDriven {
        stop_plan: StopPlan::CancelOnly,
        entry_policy: None,
    };
    assert!(!reg.permits_stop());
    reg.kind = RegisteredPolicyKind::ChannelDriven {
        stop_plan: StopPlan::HoldCurrentTargets(settle),
        entry_policy: None,
    };
    assert!(reg.permits_stop());
    reg.kind = RegisteredPolicyKind::SafetyReflex {
        stop_plan: StopPlan::HoldCurrentTargets(settle),
        stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
        entry_gate: None,
    };
    assert!(reg.permits_stop());
    reg.kind = RegisteredPolicyKind::SafetyReflex {
        stop_plan: StopPlan::CancelOnly,
        stand_hold_targets_rad: [0.0; MAX_BODY_JOINTS],
        entry_gate: None,
    };
    assert!(!reg.permits_stop());
    reg.kind = RegisteredPolicyKind::TimedProgram {
        has_completion: true,
        entry_policy: None,
    };
    assert!(!reg.permits_stop());

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn r3_03_rate_decel_fixed_point_preserves_step_grid_respects_max_rate_and_checks_max_stop_ms() {
    use onboard_robot_control_core::compute_rate_decel_specs;
    use onboard_robot_control_sdk::{
        AuthorizedStopBehavior, ChannelDynamics, SkillChannelSpec, StopRamp,
    };
    use std::{
        collections::{BTreeMap, BTreeSet},
        num::NonZeroU32,
    };

    let period_ns = CONTROL_PERIOD_NS; // 20 ms -> 50 Hz
    let make_case = |rate: u64, step: i64, max_ticks: i64, max_stop_ms: u32| {
        let ch = SkillChannelSpec {
            id: "vx".into(),
            scale_exp: -3,
            min_ticks: -max_ticks,
            max_ticks,
            origin_ticks: 0,
            step_ticks: step,
            default_ticks: 0,
            dynamics: ChannelDynamics::Rate,
            unit: "m/s".into(),
            reference_frame: "body".into(),
        };
        let stop = AuthorizedStopBehavior::ZeroRates {
            zero_channel_ids: BTreeSet::from(["vx".into()]),
            ramp: StopRamp::QualifiedDecel {
                per_channel_max_decel_ticks_per_s2: BTreeMap::from([("vx".into(), rate)]),
                max_stop_ms,
                settled_window_slots: NonZeroU32::new(2).unwrap(),
            },
            stop_adoption_budget_ms: 40,
            settled_confirm_ms: 200,
        };
        compute_rate_decel_specs(&stop, &[ch], period_ns)
    };

    // Verify all three audit counterexamples stay strictly on-grid AND never exceed declared rate!
    // ARCH-RC-04: 50 ticks at 20 ms lands at t=1000 ms, which equals `decel_deadline_ns` and
    // violates RT strict `< deadline`, so `max_stop_ms=1000` is rejected and `1020` succeeds!
    for (rate, step, start_ticks) in [(10u64, 1i64, 10i64), (75, 1, 75), (100, 5, 100)] {
        assert_eq!(
            make_case(rate, step, start_ticks, 1000).unwrap_err().kind(),
            io::ErrorKind::InvalidData,
            "exact-boundary max_stop_ms=1000 must fail closed to match RT strict `< deadline`"
        );
        let specs = make_case(rate, step, start_ticks, 1020).unwrap();
        let spec = specs[0];
        for sign in [1i64, -1i64] {
            let mut val = sign * start_ticks;
            let mut budget = 0u128;
            for tick in 1..=50u128 {
                let prev = val;
                spec.step_rt(&mut val, &mut budget);
                assert_eq!(
                    val % step,
                    0,
                    "rate={rate} step={step} tick={tick}: value {val} violated step_ticks grid"
                );
                assert!(
                    val.abs() <= prev.abs(),
                    "deceleration must be monotonic toward zero"
                );
                // Cumulative decrease over `tick` ticks (t = tick * period_ns / 1e9 s) MUST NOT
                // exceed `rate * t`, i.e., `decreased * 1e9 <= rate * tick * period_ns`.
                let decreased = (start_ticks - val.abs()) as u128;
                let max_allowed_num = u128::from(rate) * tick * u128::from(period_ns);
                assert!(
                    decreased * 1_000_000_000 <= max_allowed_num,
                    "rate={rate} step={step} tick={tick}: decreased={decreased} exceeded declared decel rate"
                );
            }
            assert_eq!(
                val, 0,
                "rate={rate} step={step} sign={sign}: must reach exact 0 within 50 ticks (< 1020ms)"
            );
        }
    }

    // Spot-check exact grid step schedule for (rate=100, step=5) at 20 ms:
    // tick 1: 100 (budget 2e9), tick 2: 100 (4e9), tick 3: 95 (1e9), tick 4: 95 (3e9), tick 5: 90 (0)
    let spec_100_5 = make_case(100, 5, 100, 1020).unwrap()[0];
    let mut v = 100i64;
    let mut b = 0u128;
    let mut trace = Vec::new();
    for _ in 0..5 {
        spec_100_5.step_rt(&mut v, &mut b);
        trace.push(v);
    }
    assert_eq!(trace, vec![100, 100, 95, 95, 90]);

    // Unreachable max_stop_ms MUST fail closed!
    for (rate, step, max_ticks, bad_stop_ms) in [
        (10u64, 1i64, 10i64, 980u32), // needs 50 ticks = 1000 ms
        (75, 1, 75, 980),             // 49 ticks only removes 73 < 75
        (100, 5, 100, 980),           // 49 ticks only removes 95 < 100
        (500, 10, 600, 1000),         // 50 ticks only removes 500 < 600
    ] {
        let err = make_case(rate, step, max_ticks, bad_stop_ms).unwrap_err();
        assert_eq!(
            err.kind(),
            io::ErrorKind::InvalidData,
            "unreachable max_stop_ms={bad_stop_ms} for rate={rate} step={step} max={max_ticks} must fail closed"
        );
    }
}

#[test]
fn a9_core_config_resolves_app_user_and_hal_user_and_rejects_conflicts_fail_closed() {
    let rel_path = temp_path("a9-peer-user");
    let dir = rel_path.parent().unwrap();
    let joints = ["j0", "j1", "j2", "j3"];
    let topo_path = dir.join("topology.json");
    let topo_hex = write_bsp_topology_json(&topo_path, &joints);
    let limits_path = dir.join("limits.json");
    let limits_hex = write_hardware_limits_json(&limits_path, &joints, &[[-1.0, 1.0]; 4]);
    let cal_hex = format_hex_32(&[0x22; 32]);
    let p_digest = platform_digest_v2(&topo_hex, &cal_hex, &limits_hex, CONTROL_PERIOD_NS);
    let (_m_sha, _c_sha, entry) = write_test_policy_files(dir, &joints);
    let policies = vec![entry];
    let mut active: ActiveRelease = rel_with_platform(1, 0x79, 1, p_digest);
    active.approval_digest = compute_approval_digest_v1(
        &active.platform_digest,
        &active.catalog_digest,
        &KernelTimingConfig::default(),
        &policies,
        false,
    )
    .unwrap();
    persist_active_release(&rel_path, &active).unwrap();

    let base_cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: dir.join("hal-rt.sock"),
        control_socket: dir.join("control.sock"),
        active_release_path: rel_path.clone(),
        app_uid: None,
        app_user: Some("root".to_owned()),
        hal_uid: None,
        hal_user: Some("root".to_owned()),
        target_domain: TargetDomain::Board,
        enable_gimbal: false,
        require_rt_scheduling: false,
        timing: KernelTimingConfig::default(),
        ort_library_path: None,
        topology_path: topo_path,
        resolved_limits_path: Some(limits_path),
        joint_names: joints.iter().map(|s| (*s).to_owned()).collect(),
        topology_sha256: topo_hex,
        calibration_sha256: cal_hex,
        resolved_limits_sha256: limits_hex,
        approval_digest_sha256: format_hex_32(&active.approval_digest),
        trial_override: false,
        policies,
    };

    // 1. Symbolic `app_user` / `hal_user` resolve cleanly via `/etc/passwd` in base & cold check.
    let user_cfg_path = dir.join("user-cfg.json");
    fs::write(
        &user_cfg_path,
        serde_json::to_vec_pretty(&base_cfg).unwrap(),
    )
    .unwrap();
    let base = load_and_validate_base_config(&user_cfg_path)
        .expect("app_user/hal_user='root' must resolve to uid 0");
    assert_eq!(base.resolved_app_uid, 0);
    assert_eq!(base.resolved_hal_uid, 0);
    let (_, _, report) = cold_check_config(&user_cfg_path).expect("cold check must succeed");
    assert!(report.ok);

    // 2. Conflict: setting BOTH app_uid and app_user fails closed with InvalidData.
    let mut both_app = base_cfg.clone();
    both_app.app_uid = Some(0);
    let both_app_path = dir.join("both-app.json");
    fs::write(
        &both_app_path,
        serde_json::to_vec_pretty(&both_app).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&both_app_path)
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::InvalidData
    );

    // 3. Conflict: setting BOTH hal_uid and hal_user fails closed with InvalidData.
    let mut both_hal = base_cfg.clone();
    both_hal.hal_uid = Some(0);
    let both_hal_path = dir.join("both-hal.json");
    fs::write(
        &both_hal_path,
        serde_json::to_vec_pretty(&both_hal).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&both_hal_path)
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::InvalidData
    );

    // 4. Missing BOTH app_uid and app_user fails closed with InvalidData.
    let mut missing_app = base_cfg.clone();
    missing_app.app_user = None;
    let missing_app_path = dir.join("missing-app.json");
    fs::write(
        &missing_app_path,
        serde_json::to_vec_pretty(&missing_app).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&missing_app_path)
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::InvalidData
    );

    // 5. Unknown OS username fails closed with NotFound.
    let mut unknown_user = base_cfg;
    unknown_user.hal_user = Some("nonexistent-onboard-hal-user-zzz999".to_owned());
    let unknown_path = dir.join("unknown-user.json");
    fs::write(
        &unknown_path,
        serde_json::to_vec_pretty(&unknown_user).unwrap(),
    )
    .unwrap();
    assert_eq!(
        load_and_validate_base_config(&unknown_path)
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::NotFound
    );

    let _ = fs::remove_dir_all(dir);
}
