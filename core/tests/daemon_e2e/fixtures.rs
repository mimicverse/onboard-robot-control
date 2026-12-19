// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Temporary run-directory and 6-policy `CoreConfig` fixture assembly for `daemon_e2e`.

use onboard_hardware_sdk::{
    hex::format_hex_32,
    release::{ActiveRelease, encode_platform_digest_preimage, persist_active_release},
};
use onboard_robot_control_core::{
    CoreConfig, KernelTimingConfig, PolicyConfigEntry, TargetDomain, compute_approval_digest_v1,
};
use onboard_robot_control_policy::{
    ReferenceTraversal,
    test_fixtures::{
        FrozenPolicyFixtureSpec, SD_ACTION_ORDER as ACTION_JOINTS, SIX_FROZEN_MODEL_SPECS,
        build_frozen_contract, default_endpoint_settling, default_reference_limits,
        resolve_test_ort_lib, resolve_test_policies_dir, single_pose_entry_gate,
        walk_channel_specs,
    },
};
use onboard_robot_control_sdk::{AuthorizedStopBehavior, SkillChannelSpec, StopRamp, monotonic_ns};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
};

pub struct DaemonFixtureContext {
    pub bin: &'static str,
    pub run_dir: PathBuf,
    pub hal_sock: PathBuf,
    pub control_sock: PathBuf,
    pub cfg_path: PathBuf,
    pub has_live_onnx: bool,
    pub release: ActiveRelease,
    pub topology_sha256: [u8; 32],
}

fn sha256_file_hex(path: &Path) -> String {
    let bytes = fs::read(path).expect("read file for sha256");
    format!("{:x}", Sha256::digest(&bytes))
}

fn write_sim_topology_json(path: &Path) -> [u8; 32] {
    let joints: Vec<serde_json::Value> = ACTION_JOINTS
        .iter()
        .enumerate()
        .map(|(idx, &name)| {
            serde_json::json!({
                "assembly_index": idx,
                "name": name,
                "domain": "body",
                "min_rad": -std::f64::consts::PI,
                "max_rad": std::f64::consts::PI,
            })
        })
        .collect();
    let doc = serde_json::json!({
        "schema_version": 1,
        "control_hz": 50,
        "body_joints_count": ACTION_JOINTS.len(),
        "joints": joints,
    });
    let bytes = serde_json::to_vec_pretty(&doc).unwrap();
    fs::write(path, &bytes).unwrap();
    Sha256::digest(&bytes).into()
}

pub fn prepare_daemon_fixture() -> DaemonFixtureContext {
    let policies_dir = resolve_test_policies_dir();
    let ort_lib = resolve_test_ort_lib();
    let has_live_onnx = policies_dir
        .as_ref()
        .is_some_and(|dir| dir.join("bipedal_walk.onnx").is_file())
        && ort_lib.as_ref().is_some_and(|p| p.is_file());

    let run_dir = env::temp_dir().join(format!(
        "rc-daemon-e2e-{}-{}",
        std::process::id(),
        monotonic_ns()
    ));
    fs::create_dir_all(&run_dir).unwrap();
    let hal_sock = run_dir.join("hal-rt.sock");
    let control_sock = run_dir.join("control.sock");
    let rel_path = run_dir.join("active-release.bin");
    let cfg_path = run_dir.join("robot-core.json");
    let topo_path = run_dir.join("topology.json");
    let topology_sha256 = write_sim_topology_json(&topo_path);
    let calibration_sha256 = [0x55; 32];
    let resolved_limits_sha256 = [0x66; 32];
    let timing = KernelTimingConfig::default();
    let platform_digest: [u8; 32] = Sha256::digest(encode_platform_digest_preimage(
        &topology_sha256,
        &calibration_sha256,
        &resolved_limits_sha256,
        timing.period_ns,
    ))
    .into();

    let policy_entries = match (&policies_dir, has_live_onnx) {
        (Some(dir), true) => build_six_policy_entries(&run_dir, dir),
        _ => Vec::new(),
    };
    let catalog_digest = [0x22; 32];
    let approval_digest = compute_approval_digest_v1(
        &platform_digest,
        &catalog_digest,
        &timing,
        &policy_entries,
        false,
    )
    .unwrap();
    let release = ActiveRelease {
        revision: 1,
        platform_digest,
        catalog_digest,
        approval_digest,
        catalog_generation: 1,
    };
    persist_active_release(&rel_path, &release).unwrap();

    let uid = rustix::process::getuid().as_raw();
    let cfg = CoreConfig {
        schema_version: 1,
        hal_rt_socket: hal_sock.clone(),
        control_socket: control_sock.clone(),
        active_release_path: rel_path,
        app_uid: Some(uid),
        app_user: None,
        hal_uid: Some(uid),
        hal_user: None,
        target_domain: TargetDomain::Simulation,
        enable_gimbal: true,
        require_rt_scheduling: false,
        timing,
        ort_library_path: ort_lib.clone(),
        topology_path: topo_path,
        resolved_limits_path: None,
        joint_names: ACTION_JOINTS.iter().map(|s| (*s).to_owned()).collect(),
        topology_sha256: format_hex_32(&topology_sha256),
        calibration_sha256: format_hex_32(&calibration_sha256),
        resolved_limits_sha256: format_hex_32(&resolved_limits_sha256),
        approval_digest_sha256: format_hex_32(&release.approval_digest),
        trial_override: false,
        policies: policy_entries,
    };
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    DaemonFixtureContext {
        bin: env!("CARGO_BIN_EXE_robot-core"),
        run_dir,
        hal_sock,
        control_sock,
        cfg_path,
        has_live_onnx,
        release,
        topology_sha256,
    }
}

fn write_contract(dir: &Path, model_path: &Path, spec: &FrozenPolicyFixtureSpec) -> PathBuf {
    let contract = build_frozen_contract(model_path, spec).expect("build frozen contract");
    let out = dir.join(format!("{}.contract.json", spec.name));
    fs::write(&out, serde_json::to_vec_pretty(&contract).unwrap()).unwrap();
    out
}

fn make_walk_channels(vx_min: i64, vx_max: i64) -> (Vec<SkillChannelSpec>, AuthorizedStopBehavior) {
    let channels = walk_channel_specs((vx_min, vx_max), 300, "rad/s");
    let decel: BTreeMap<String, u64> = channels.iter().map(|c| (c.id.clone(), 1000)).collect();
    let stop = AuthorizedStopBehavior::ZeroRates {
        zero_channel_ids: BTreeSet::from(["vx".into(), "vy".into(), "wz".into()]),
        ramp: StopRamp::QualifiedDecel {
            per_channel_max_decel_ticks_per_s2: decel,
            max_stop_ms: 1000,
            settled_window_slots: NonZeroU32::new(2).unwrap(),
        },
        stop_adoption_budget_ms: 40,
        settled_confirm_ms: 1000,
    };
    (channels, stop)
}

fn build_six_policy_entries(run_dir: &Path, policies_dir: &Path) -> Vec<PolicyConfigEntry> {
    let ref_path = policies_dir.join("transition-reference.json");
    let explicit_settling = default_endpoint_settling();
    let explicit_ref_limits = default_reference_limits(2.5);
    let mut entries = Vec::with_capacity(SIX_FROZEN_MODEL_SPECS.len());

    for spec in &SIX_FROZEN_MODEL_SPECS {
        let model_path = policies_dir.join(spec.file);
        let contract_path = write_contract(run_dir, &model_path, spec);
        let model_sha = sha256_file_hex(&model_path);
        let contract_sha = sha256_file_hex(&contract_path);
        let mut entry = PolicyConfigEntry {
            policy_id: spec.name.into(),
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
            channels: None,
            stop_behavior: None,
            entry_gate: None,
            settling: None,
            joint_mapping: None,
            default_actuation: None,
            safety_reflex: None,
        };
        if spec.has_ref {
            entry.reference_path = Some(ref_path.clone());
            entry.reference_sha256 = Some(sha256_file_hex(&ref_path));
            entry.motion_contract = Some(format!("{}_v1", spec.name));
            entry.traversal = Some(if spec.name == "quadrupedal_to_bipedal" {
                ReferenceTraversal::ReverseEndpointInterpolation
            } else {
                ReferenceTraversal::ForwardTrajectory
            });
            entry.reference_limits = Some(explicit_ref_limits);
            entry.settling = Some(explicit_settling);
        } else if spec.command_semantics == "zero_command"
            || spec.command_semantics == "normalized_phase"
        {
            let grav = if spec.name == "supine_to_quadrupedal" {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, -1.0]
            };
            entry.phase_ramp_duration_ms =
                (spec.command_semantics == "normalized_phase").then_some(2_000);
            entry.tracking_angular_speed_rad_per_s = Some(5.0);
            entry.entry_gate = Some(single_pose_entry_gate(grav, 0.25));
            entry.settling = Some(explicit_settling);
        } else {
            let (vx_min, vx_max, grav) = if spec.name == "quadrupedal_walk" {
                (0, 400, [0.529_358_75, 0.0, -0.848_398_08])
            } else {
                (-600, 600, [0.0, 0.0, -1.0])
            };
            let (ch, stop) = make_walk_channels(vx_min, vx_max);
            entry.channels = Some(ch);
            entry.stop_behavior = Some(stop);
            entry.entry_gate = Some(single_pose_entry_gate(grav, 0.25));
        }
        entries.push(entry);
    }
    entries
}
