// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Declarative `robot-core` configuration schema, base startup validation, and offline
//! `--check-config` cold validator.
//!
//! Enforces zero `/dev/*` device paths, zero SQLite paths, valid persisted `ActiveRelease`,
//! explicit `app_uid`/`app_user` and `hal_uid`/`hal_user` peer identities, authoritative
//! topology provenance via `onboard-robot-control-sdk::topology`, target-domain board-motion
//! gating, explicit approved motion contracts, strictly named joint bindings, and raw-byte
//! SHA-256 digests.

mod policy;
mod schema;
mod stop_plan;

pub use policy::resolve_named_joints;
pub use schema::{
    CONTROL_PERIOD_NS, CheckConfigReport, CoreConfig, DEFAULT_ADOPT_BUDGET_NS,
    DEFAULT_INFERENCE_BUDGET_NS, DefaultActuationConfig, KernelTimingConfig, PolicyConfigEntry,
    SafetyReflexConfig, TargetDomain, ValidatedPolicySummary, VerifiedDigests,
    compute_approval_digest_v1, pack_body_limits_f32, resolve_os_user_uid,
    resolve_os_user_uid_from_passwd_str, resolve_peer_uid, topology_body_mask,
};
pub use stop_plan::{
    RateDecelChannelSpec, RateRamp, SettlePlan, StopPlan, compute_rate_channel_mask,
    compute_rate_decel_specs,
};

pub(crate) use policy::{
    CompiledPolicyCommon, CompiledPolicyEntry, CompiledPolicyKind, CompiledSafetyReflex,
    PolicyCompilationContext, build_policy_id_index, compile_policy_entry,
    find_unique_safety_reflex_index, validate_policy_list_metadata,
};
pub(crate) use schema::{
    check_joint_targets_within_limits, invalid_data, parse_labeled_digest, reject_forbidden_path,
    resolve_manifest_relative_path, validate_joint_names,
};

use onboard_hardware_sdk::{
    hal_rt::MAX_GIMBAL_AXES,
    hex::format_hex_32,
    release::{ActiveRelease, encode_platform_digest_preimage, load_active_release},
};
use onboard_robot_control_sdk::topology::{
    TopologyLoadOptions, load_verified_topology_and_limits as sdk_load_verified_topology_and_limits,
};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

fn manifest_base_dir(manifest_path: &Path) -> PathBuf {
    match manifest_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Verified startup bundle returned by [`load_and_validate_base_config`].
pub struct ValidatedBaseConfig {
    pub config: CoreConfig,
    /// Resolved authoritative `robot-app` OS UID (from `app_uid` XOR `app_user`).
    pub resolved_app_uid: u32,
    /// Resolved authoritative HAL daemon OS UID (from `hal_uid` XOR `hal_user`).
    pub resolved_hal_uid: u32,
    pub active_release: ActiveRelease,
    pub digests: VerifiedDigests,
    pub body_limits_rad: Vec<[f64; 2]>,
    pub gimbal_joints: [Option<String>; MAX_GIMBAL_AXES],
    pub gimbal_limits_rad: [Option<[f64; 2]>; MAX_GIMBAL_AXES],
}

/// Loads and validates base `CoreConfig` invariants (schema, multi-UID isolation, `hal_uid`,
/// timing budgets, manifest-relative path hygiene, authoritative topology provenance, persisted
/// `ActiveRelease` + v2 `platform_digest`, policy ID/receiver metadata, and target-domain
/// qualification gates) WITHOUT reading any per-policy ONNX/contract files.
///
/// Normal daemon startup uses this followed by streaming single-pass policy preload so each
/// ONNX model and contract file is read and parsed strictly once.
/// Returns a [`ValidatedBaseConfig`] after single-pass topology and physical limit verification
/// so startup preload, `PolicyPrepTable`, and `RobotKernel` reuse the exact verified limits
/// without duplicate disk reads.
pub fn load_and_validate_base_config(config_path: &Path) -> io::Result<ValidatedBaseConfig> {
    reject_forbidden_path(config_path, "config_path")?;
    let base_dir = manifest_base_dir(config_path);
    let raw = fs::read(config_path)?;
    let mut cfg: CoreConfig =
        serde_json::from_slice(&raw).map_err(|e| invalid_data(e.to_string()))?;

    if cfg.schema_version != 1 {
        return Err(invalid_data(
            "robot-core requires config schema_version == 1",
        ));
    }
    cfg.timing.validate()?;
    let (resolved_app_uid, resolved_hal_uid) = cfg.resolve_peer_uids()?;
    reject_forbidden_path(&cfg.hal_rt_socket, "hal_rt_socket")?;
    reject_forbidden_path(&cfg.control_socket, "control_socket")?;
    cfg.active_release_path = resolve_manifest_relative_path(
        Some(&base_dir),
        &cfg.active_release_path,
        "active_release_path",
    )?;
    if let Some(ort) = cfg.ort_library_path.as_ref() {
        cfg.ort_library_path = Some(resolve_manifest_relative_path(
            Some(&base_dir),
            ort,
            "ort_library_path",
        )?);
    }
    validate_joint_names(&cfg.joint_names)?;
    let approval_digest_sha256 =
        parse_labeled_digest(&cfg.approval_digest_sha256, "approval_digest_sha256")?;
    if approval_digest_sha256 == [0u8; 32] {
        return Err(invalid_data("approval_digest_sha256 must be non-zero"));
    }
    let digests = VerifiedDigests {
        topology_sha256: parse_labeled_digest(&cfg.topology_sha256, "topology_sha256")?,
        calibration_sha256: parse_labeled_digest(&cfg.calibration_sha256, "calibration_sha256")?,
        resolved_limits_sha256: parse_labeled_digest(
            &cfg.resolved_limits_sha256,
            "resolved_limits_sha256",
        )?,
        approval_digest_sha256,
    };
    cfg.topology_path =
        resolve_manifest_relative_path(Some(&base_dir), &cfg.topology_path, "topology_path")?;
    if let Some(limits_path) = cfg.resolved_limits_path.as_ref() {
        cfg.resolved_limits_path = Some(resolve_manifest_relative_path(
            Some(&base_dir),
            limits_path,
            "resolved_limits_path",
        )?);
    }
    let (effective_limits, gimbal_joints, gimbal_limits_rad) =
        load_verified_topology_and_limits(&cfg, &digests)?;

    let active_release = load_active_release(&cfg.active_release_path)?;
    active_release.validate()?;
    verify_expected_release_digests(&cfg, &active_release, &digests)?;

    validate_policy_list_metadata(&cfg.policies, cfg.target_domain)?;
    for entry in &mut cfg.policies {
        entry.model_path = resolve_manifest_relative_path(
            Some(&base_dir),
            &entry.model_path,
            "policy.model_path",
        )?;
        entry.contract_path = resolve_manifest_relative_path(
            Some(&base_dir),
            &entry.contract_path,
            "policy.contract_path",
        )?;
        if let Some(ref_path) = entry.reference_path.as_ref() {
            entry.reference_path = Some(resolve_manifest_relative_path(
                Some(&base_dir),
                ref_path,
                "policy.reference_path",
            )?);
        }
    }
    Ok(ValidatedBaseConfig {
        config: cfg,
        resolved_app_uid,
        resolved_hal_uid,
        active_release,
        digests,
        body_limits_rad: effective_limits,
        gimbal_joints,
        gimbal_limits_rad,
    })
}

type VerifiedLimitsTuple = (
    Vec<[f64; 2]>,
    [Option<String>; MAX_GIMBAL_AXES],
    [Option<[f64; 2]>; MAX_GIMBAL_AXES],
);

/// Verifies `topology_path` and/or `resolved_limits_path` raw-byte digests against `digests` via
/// the single canonical `onboard-robot-control-sdk::topology` loader and returns the authoritative
/// intersected per-joint `[min_rad, max_rad]` physical limits plus HAL-slot-indexed gimbal metadata.
fn load_verified_topology_and_limits(
    cfg: &CoreConfig,
    digests: &VerifiedDigests,
) -> io::Result<VerifiedLimitsTuple> {
    let resolved = sdk_load_verified_topology_and_limits(
        &cfg.topology_path,
        cfg.resolved_limits_path.as_deref(),
        TopologyLoadOptions {
            expected_topology_sha256: Some(&digests.topology_sha256),
            expected_limits_sha256: Some(&digests.resolved_limits_sha256),
            expected_body_joints: Some(&cfg.joint_names),
            require_body_limits: true,
            require_gimbal_limits: cfg.enable_gimbal,
        },
    )?;
    let body = resolved.body_limits_rad().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "authoritative body joint limits are required from resolved_limits_path or topology_path",
        )
    })?;
    let gimbal_joints = resolved.gimbal.joint_names_by_slot();
    let gimbal_limits = resolved.gimbal.limits_rad_by_slot();
    Ok((body, gimbal_joints, gimbal_limits))
}

/// Loads and performs full offline cold validation of a `CoreConfig` file (`--check-config`)
/// without initializing ONNX Runtime.
pub fn cold_check_config(
    config_path: &Path,
) -> io::Result<(CoreConfig, ActiveRelease, CheckConfigReport)> {
    let ValidatedBaseConfig {
        config: cfg,
        active_release,
        body_limits_rad,
        gimbal_joints,
        gimbal_limits_rad,
        ..
    } = load_and_validate_base_config(config_path)?;
    let catalog_slots = build_policy_id_index(&cfg.policies);
    let compilation_ctx = PolicyCompilationContext {
        joint_names: &cfg.joint_names,
        body_limits_rad: &body_limits_rad,
        gimbal_joints: &gimbal_joints,
        gimbal_limits_rad: &gimbal_limits_rad,
        timing: &cfg.timing,
        // Manifest-relative policy paths were already resolved in `load_and_validate_base_config`.
        base_dir: None,
        target_domain: cfg.target_domain,
        catalog_slots: &catalog_slots,
    };
    let mut validated_policies = Vec::with_capacity(cfg.policies.len());
    let mut combo_hasher = Sha256::new();
    for entry in &cfg.policies {
        let compiled = compile_policy_entry(entry, compilation_ctx)?;
        let (policy_id, model_sha256, contract_sha256, axis_count) = compiled.summary_fields();
        combo_hasher.update(policy_id.as_bytes());
        combo_hasher.update(b":");
        combo_hasher.update(model_sha256.as_bytes());
        combo_hasher.update(b":");
        combo_hasher.update(contract_sha256.as_bytes());
        combo_hasher.update(b"\n");
        validated_policies.push(ValidatedPolicySummary {
            policy_id: policy_id.to_owned(),
            model_sha256: model_sha256.to_owned(),
            contract_sha256: contract_sha256.to_owned(),
            axis_count,
        });
        // Drop `compiled` (including raw ONNX bytes) immediately before verifying the next policy.
    }
    let policies_combination_sha256 = format!("{:x}", combo_hasher.finalize());

    let report = CheckConfigReport {
        ok: true,
        schema_version: cfg.schema_version,
        target_domain: cfg.target_domain,
        active_release_revision: active_release.revision,
        approval_digest_hex: format_hex_32(&active_release.approval_digest),
        catalog_generation: active_release.catalog_generation,
        policies_combination_sha256,
        joint_count: cfg.joint_names.len(),
        validated_policies,
    };
    Ok((cfg, active_release, report))
}

fn verify_expected_release_digests(
    cfg: &CoreConfig,
    active_release: &ActiveRelease,
    digests: &VerifiedDigests,
) -> io::Result<()> {
    let preimage = encode_platform_digest_preimage(
        &digests.topology_sha256,
        &digests.calibration_sha256,
        &digests.resolved_limits_sha256,
        cfg.timing.period_ns,
    );
    let expected_platform_digest: [u8; 32] = Sha256::digest(preimage).into();
    if expected_platform_digest != active_release.platform_digest {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "persisted active release platform_digest ({}) differs from v2 platform digest for timing.period_ns={} ({})",
                format_hex_32(&active_release.platform_digest),
                cfg.timing.period_ns,
                format_hex_32(&expected_platform_digest),
            ),
        ));
    }
    let recomputed_approval_digest = compute_approval_digest_v1(
        &active_release.platform_digest,
        &active_release.catalog_digest,
        &cfg.timing,
        &cfg.policies,
        cfg.trial_override,
    )?;
    if digests.approval_digest_sha256 == [0u8; 32]
        || digests.approval_digest_sha256 != active_release.approval_digest
        || recomputed_approval_digest != active_release.approval_digest
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "persisted active release approval_digest ({}) does not match configured ({}) and recomputed full-policy approval digest ({})",
                format_hex_32(&active_release.approval_digest),
                format_hex_32(&digests.approval_digest_sha256),
                format_hex_32(&recomputed_approval_digest),
            ),
        ));
    }
    Ok(())
}
