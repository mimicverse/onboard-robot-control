// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Unified ORT-free per-policy compilation, digest binding, named joint resolution, and
//! single-read ONNX verification shared verbatim by `--check-config` and streaming off-RT
//! preload.

use super::{
    schema::{
        DefaultActuationConfig, KernelTimingConfig, PolicyConfigEntry, TargetDomain, invalid_data,
        parse_labeled_digest, reject_forbidden_path, resolve_manifest_relative_path,
        topology_body_mask, verify_configured_hex_digest, verify_configured_raw_digest,
    },
    stop_plan::StopPlan,
};
use onboard_hardware_sdk::hal_rt::{MAX_BODY_JOINTS, MAX_GIMBAL_AXES};
use onboard_robot_control_policy::{
    BoundReflexAxes, CompiledEntryGate, CompiledSkillPlan, Joint, PolicyIoContract,
    ReferenceProgramSource, ReflexAxisTarget, ReflexPolicy, ReflexSpec, SafetyReflexIoContract,
    SelfContainedProgram, SkillPolicy, ValidatedPolicyContract, VerifiedOnnxModel,
    VerifiedReflexModel, digest_raw_bytes, is_self_contained_command_semantics,
};
use onboard_robot_control_sdk::{AuthorizedStopBehavior, ValidatedSkillChannels};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::Path,
    time::Duration,
};

/// Enforces the fail-closed target-domain qualification gate.
pub(crate) fn validate_policy_qualification(
    entry: &PolicyConfigEntry,
    target_domain: TargetDomain,
) -> io::Result<()> {
    if target_domain == TargetDomain::Board && !entry.board_motion_allowed {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "policy {} rejected for target_domain=board: board_motion_allowed must be true",
                entry.policy_id
            ),
        ));
    }
    Ok(())
}

/// Enforces the system-wide invariant that at most one `safety_reflex` policy may exist,
/// returning its optional index.
pub(crate) fn find_unique_safety_reflex_index<T>(
    items: &[T],
    is_reflex: impl Fn(&T) -> bool,
) -> io::Result<Option<usize>> {
    let mut reflex_idx = None;
    for (idx, item) in items.iter().enumerate() {
        if is_reflex(item) {
            if reflex_idx.is_some() {
                return Err(invalid_data(
                    "at most one safety_reflex policy may be configured",
                ));
            }
            reflex_idx = Some(idx);
        }
    }
    Ok(reflex_idx)
}

/// Validates unique policy IDs, target-domain qualification gates, and at-most-one `safety_reflex`
/// invariant across a policy list without reading any ONNX or contract files.
pub(crate) fn validate_policy_list_metadata(
    policies: &[PolicyConfigEntry],
    target_domain: TargetDomain,
) -> io::Result<Option<usize>> {
    let mut seen_ids = BTreeSet::new();
    for entry in policies {
        if entry.policy_id.trim().is_empty() || !seen_ids.insert(entry.policy_id.as_str()) {
            return Err(invalid_data("policy_id must be non-empty and unique"));
        }
        validate_policy_qualification(entry, target_domain)?;
    }
    find_unique_safety_reflex_index(policies, |entry| entry.safety_reflex.is_some())
}

/// Builds the canonical `policy_id -> catalog_index` map for off-RT `handoff_poses` binding.
pub(crate) fn build_policy_id_index(policies: &[PolicyConfigEntry]) -> BTreeMap<&str, usize> {
    policies
        .iter()
        .enumerate()
        .map(|(idx, entry)| (entry.policy_id.as_str(), idx))
        .collect()
}

/// Strictly resolves explicit named joint bindings in **HAL assembly (`joint_names`) order**
/// as indices into `contract.action_joints`; never falls back to positional indexing.
pub(crate) fn resolve_named_joint_indices(
    policy_id: &str,
    contract: &PolicyIoContract,
    joint_names: &[String],
    explicit_mapping: Option<&BTreeMap<String, String>>,
) -> io::Result<Vec<usize>> {
    if contract.axis_count() != joint_names.len() {
        return Err(invalid_data(format!(
            "policy {policy_id} axis count ({}) differs from configured joint_names ({})",
            contract.axis_count(),
            joint_names.len()
        )));
    }
    let action_index: BTreeMap<&str, usize> = contract
        .action_joints
        .iter()
        .enumerate()
        .map(|(idx, name)| (name.as_str(), idx))
        .collect();
    let reverse_map: Option<BTreeMap<&str, &str>> = match explicit_mapping {
        Some(map) => {
            if map.len() != contract.action_joints.len() {
                return Err(invalid_data(format!(
                    "policy {policy_id} joint_mapping length differs from axis count"
                )));
            }
            let mut rev = BTreeMap::new();
            for (model_joint, body_joint) in map {
                if !action_index.contains_key(model_joint.as_str()) {
                    return Err(invalid_data(format!(
                        "policy {policy_id} joint_mapping references unknown model joint {model_joint}"
                    )));
                }
                if rev
                    .insert(body_joint.as_str(), model_joint.as_str())
                    .is_some()
                {
                    return Err(invalid_data(format!(
                        "policy {policy_id} joint_mapping maps duplicate body joint {body_joint}"
                    )));
                }
            }
            Some(rev)
        }
        None => None,
    };
    let mut used_model = vec![false; contract.action_joints.len()];
    joint_names
        .iter()
        .map(|body_joint| {
            let model_joint = match &reverse_map {
                Some(rev) => *rev.get(body_joint.as_str()).ok_or_else(|| {
                    invalid_data(format!(
                        "policy {policy_id} joint_mapping missing HAL assembly joint {body_joint}"
                    ))
                })?,
                None => body_joint.as_str(),
            };
            let Some(&idx) = action_index.get(model_joint) else {
                return Err(invalid_data(format!(
                    "policy {policy_id} joint {body_joint}->{model_joint} unknown or duplicate (positional fallback forbidden)"
                )));
            };
            if std::mem::replace(&mut used_model[idx], true) {
                return Err(invalid_data(format!(
                    "policy {policy_id} joint {body_joint}->{model_joint} unknown or duplicate (positional fallback forbidden)"
                )));
            }
            Ok(idx)
        })
        .collect()
}

/// Strictly resolves explicit named joint bindings in **HAL assembly (`joint_names`) order**;
/// never orders by model `action_joints` and never falls back to positional indexing.
pub fn resolve_named_joints<'a>(
    policy_id: &str,
    contract: &'a PolicyIoContract,
    joint_names: &'a [String],
    explicit_mapping: Option<&'a BTreeMap<String, String>>,
) -> io::Result<Vec<Joint<'a>>> {
    let indices = resolve_named_joint_indices(policy_id, contract, joint_names, explicit_mapping)?;
    Ok(indices
        .into_iter()
        .zip(joint_names.iter())
        .map(|(action_idx, body_joint)| Joint {
            model_joint: contract.action_joints[action_idx].as_str(),
            body_joint: body_joint.as_str(),
        })
        .collect())
}

/// Validated active body joint mask and default PD gain scales resolved once during compilation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedActuation {
    pub active_mask: u32,
    pub kp_scale: f32,
    pub kd_scale: f32,
}

fn resolve_actuation(
    allowed_mask: u32,
    configured: Option<DefaultActuationConfig>,
) -> io::Result<ResolvedActuation> {
    if allowed_mask == 0 {
        return Err(invalid_data(
            "policy active body joint mask cannot be empty",
        ));
    }
    match configured {
        Some(act) => {
            act.validate_for_topology(allowed_mask)?;
            Ok(ResolvedActuation {
                active_mask: act.active_mask.unwrap_or(allowed_mask),
                kp_scale: act.kp_scale.unwrap_or(1.0),
                kd_scale: act.kd_scale.unwrap_or(1.0),
            })
        }
        None => Ok(ResolvedActuation {
            active_mask: allowed_mask,
            kp_scale: 1.0,
            kd_scale: 1.0,
        }),
    }
}

fn require_field<T>(opt: Option<T>, policy_id: &str, detail: &str) -> io::Result<T> {
    opt.ok_or_else(|| invalid_data(format!("policy {policy_id} requires explicit {detail}")))
}

/// Shared ORT-free compilation context passed into [`compile_policy_entry`].
#[derive(Clone, Copy)]
pub(crate) struct PolicyCompilationContext<'a> {
    pub joint_names: &'a [String],
    pub body_limits_rad: &'a [[f64; 2]],
    pub gimbal_joints: &'a [Option<String>; MAX_GIMBAL_AXES],
    pub gimbal_limits_rad: &'a [Option<[f64; 2]>; MAX_GIMBAL_AXES],
    pub timing: &'a KernelTimingConfig,
    pub base_dir: Option<&'a Path>,
    pub target_domain: TargetDomain,
    pub catalog_slots: &'a BTreeMap<&'a str, usize>,
}

/// Common compiled artifacts shared across standard (`SkillPolicy`) entries.
pub(crate) struct CompiledPolicyCommon {
    pub policy_id: String,
    pub validated_contract: ValidatedPolicyContract,
    pub contract_sha256: String,
    pub verified_model: VerifiedOnnxModel,
    pub entry_digest: [u8; 32],
    pub resolved_action_indices: Vec<usize>,
    pub actuation: ResolvedActuation,
}

/// Compiled payload for a `safety_reflex` policy entry.
pub(crate) struct CompiledSafetyReflex {
    pub policy_id: String,
    pub entry_digest: [u8; 32],
    pub actuation: ResolvedActuation,
    pub stop_plan: StopPlan,
    pub stand_hold_targets_rad: [f32; MAX_BODY_JOINTS],
    pub present_gimbal_mask: u8,
    pub reflex_entry_gate: Option<CompiledEntryGate>,
    pub contract: SafetyReflexIoContract,
    pub contract_sha256: String,
    pub verified_model: VerifiedReflexModel,
    pub bound_axes: BoundReflexAxes,
    pub spec: ReflexSpec,
}

/// Tagged ORT-free compilation kind preserved end-to-end into ORT loading and catalog
/// registration.
#[allow(clippy::large_enum_variant)]
pub(crate) enum CompiledPolicyKind {
    ChannelDriven {
        plan: CompiledSkillPlan,
        stop_plan: StopPlan,
    },
    ReferenceProgram {
        plan: CompiledSkillPlan,
    },
    SelfContainedProgram {
        plan: CompiledSkillPlan,
    },
}

/// Complete ORT-free compiled policy entry consumed directly by both `--check-config` and
/// production preloading.
pub(crate) enum CompiledPolicyEntry {
    Standard {
        common: Box<CompiledPolicyCommon>,
        kind: Box<CompiledPolicyKind>,
    },
    SafetyReflex(Box<CompiledSafetyReflex>),
}

impl CompiledPolicyEntry {
    pub(crate) fn summary_fields(&self) -> (&str, &str, &str, usize) {
        match self {
            Self::Standard { common, .. } => (
                common.policy_id.as_str(),
                common.verified_model.sha256(),
                common.contract_sha256.as_str(),
                common.validated_contract.contract().axis_count(),
            ),
            Self::SafetyReflex(reflex) => (
                reflex.policy_id.as_str(),
                reflex.verified_model.sha256(),
                reflex.contract_sha256.as_str(),
                reflex.contract.axis_count(),
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct PolicyDigests {
    entry: [u8; 32],
    model: [u8; 32],
    contract: [u8; 32],
}

fn compile_standard_policy_kind(
    entry: &PolicyConfigEntry,
    reference_path: Option<&Path>,
    verified_model: &VerifiedOnnxModel,
    validated_contract: &ValidatedPolicyContract,
    expected_reference_sha256: Option<[u8; 32]>,
    ctx: PolicyCompilationContext<'_>,
) -> io::Result<CompiledPolicyKind> {
    let contract = validated_contract.contract();
    let pid = &entry.policy_id;
    let period = ctx.timing.period();

    if let Some(ref_path) = reference_path {
        if entry.channels.is_some() || entry.stop_behavior.is_some() {
            return Err(invalid_data(format!(
                "reference policy {pid} forbids channels or stop_behavior (always CancelOnly)"
            )));
        }
        reject_forbidden_path(ref_path, "policy.reference_path")?;
        let expected = expected_reference_sha256.ok_or_else(|| {
            invalid_data(format!("policy {pid} requires explicit reference_sha256"))
        })?;
        let ref_bytes = fs::read(ref_path)?;
        let actual_ref_sha = digest_raw_bytes(&ref_bytes);
        verify_configured_raw_digest(
            &actual_ref_sha,
            &expected,
            &format!("policy {pid} reference_path"),
            "reference_sha256",
        )?;
        let (Some(motion_contract), Some(traversal), Some(limits)) = (
            entry
                .motion_contract
                .as_deref()
                .filter(|s| !s.trim().is_empty()),
            entry.traversal,
            entry.reference_limits,
        ) else {
            return Err(invalid_data(format!(
                "reference policy {pid} requires explicit motion_contract, traversal, and reference_limits"
            )));
        };
        let settling = require_field(entry.settling, pid, "settling limits")?;
        let plan = CompiledSkillPlan::compile_reference_program(
            verified_model,
            validated_contract,
            ReferenceProgramSource {
                reference: ref_path,
                expected_motion_contract: motion_contract,
                traversal,
                limits,
            },
            Some(&ref_bytes),
            Some(settling),
            Some(period),
        )?;
        return Ok(CompiledPolicyKind::ReferenceProgram { plan });
    }

    if is_self_contained_command_semantics(&contract.command_semantics) {
        if entry.channels.is_some() || entry.stop_behavior.is_some() {
            return Err(invalid_data(format!(
                "self-contained policy {pid} forbids channels or stop_behavior (always CancelOnly)"
            )));
        }
        let entry_gate = require_field(entry.entry_gate.clone(), pid, "entry_gate")?;
        let omega = require_field(
            entry.tracking_angular_speed_rad_per_s,
            pid,
            "tracking_angular_speed_rad_per_s",
        )?;
        let settling = require_field(entry.settling, pid, "settling limits")?;
        let source = SelfContainedProgram {
            period,
            tracking_angular_speed_rad_per_s: omega,
            target_projected_gravity: None,
            phase_ramp_duration: entry.phase_ramp_duration_ms.map(Duration::from_millis),
        };
        let plan = CompiledSkillPlan::compile_self_contained_program(
            verified_model,
            validated_contract,
            source,
            entry_gate,
            Some(settling),
            ctx.joint_names,
            Some(ctx.body_limits_rad),
        )?;
        return Ok(CompiledPolicyKind::SelfContainedProgram { plan });
    }

    let raw_channels = require_field(entry.channels.clone(), pid, "approved channels bounds")?;
    let channels = ValidatedSkillChannels::new(raw_channels).map_err(invalid_data)?;
    let stop_behavior = require_field(entry.stop_behavior.clone(), pid, "stop_behavior")?;
    let stop_plan = StopPlan::compile(
        &stop_behavior,
        channels.as_slice(),
        entry.settling,
        ctx.timing,
    )?;
    let entry_gate = require_field(entry.entry_gate.clone(), pid, "entry_gate")?;
    let plan = CompiledSkillPlan::compile_channel_driven(
        verified_model,
        validated_contract,
        channels,
        entry_gate,
        ctx.joint_names,
        Some(ctx.body_limits_rad),
    )?;
    Ok(CompiledPolicyKind::ChannelDriven { plan, stop_plan })
}

fn resolve_stand_hold_targets(
    policy_id: &str,
    bound_axes: &BoundReflexAxes,
    active_mask: u32,
    joint_names: &[String],
) -> io::Result<[f32; MAX_BODY_JOINTS]> {
    let mut stand_hold_targets_rad = [0.0f32; MAX_BODY_JOINTS];
    let mut covered_stand_mask = 0u32;
    for axis in bound_axes.as_slice() {
        let ReflexAxisTarget::Body(bi) = axis.target else {
            continue;
        };
        let in_active_mask = ((active_mask >> bi) & 1) != 0;
        match axis.stand_ref_rad {
            Some(target) => {
                if !target.is_finite() || target < axis.target_lo || target > axis.target_hi {
                    return Err(invalid_data(format!(
                        "safety reflex policy {policy_id} stand_reference_rad for {} ({target}) lies outside validated limits [{}, {}]",
                        joint_names[bi], axis.target_lo, axis.target_hi
                    )));
                }
                stand_hold_targets_rad[bi] = target;
                covered_stand_mask |= 1u32 << bi;
            }
            None if in_active_mask => {
                return Err(invalid_data(format!(
                    "safety reflex policy {policy_id} active body joint {} missing explicit stand_reference_rad",
                    joint_names[bi]
                )));
            }
            None => {}
        }
    }
    if (active_mask & !covered_stand_mask) != 0 {
        return Err(invalid_data(format!(
            "safety reflex policy {policy_id} stand_reference_rad does not cover active_mask (0x{active_mask:x})"
        )));
    }
    Ok(stand_hold_targets_rad)
}

fn compile_safety_reflex_entry(
    entry: &PolicyConfigEntry,
    model_path: &Path,
    spec: ReflexSpec,
    ctx: PolicyCompilationContext<'_>,
    digests: PolicyDigests,
    contract_bytes: &[u8],
) -> io::Result<CompiledSafetyReflex> {
    let pid = &entry.policy_id;
    if entry.reference_path.is_some()
        || entry.reference_sha256.is_some()
        || entry.channels.is_some()
    {
        return Err(invalid_data(format!(
            "safety reflex policy {pid} forbids reference_path or channels"
        )));
    }
    let stop_behavior = entry
        .stop_behavior
        .clone()
        .unwrap_or(AuthorizedStopBehavior::CancelOnly);
    if matches!(stop_behavior, AuthorizedStopBehavior::ZeroRates { .. }) {
        return Err(invalid_data(format!(
            "safety reflex policy {pid} forbids ZeroRates stop_behavior (only CancelOnly or HoldCurrentTargets allowed)"
        )));
    }
    let stop_plan = StopPlan::compile(&stop_behavior, &[], entry.settling, ctx.timing)?;
    spec.validate()?;
    let (contract, contract_sha256) = SafetyReflexIoContract::from_raw_json(contract_bytes)?;
    verify_configured_hex_digest(
        &contract_sha256,
        &digests.contract,
        &format!("policy {pid} contract_path"),
        "contract_sha256",
    )?;
    let verified_model = ReflexPolicy::verify_onnx_file(model_path, &contract, &spec)?;
    verify_configured_hex_digest(
        verified_model.sha256(),
        &digests.model,
        &format!("policy {pid} model_path"),
        "model_sha256",
    )?;
    if verified_model.period_ns() != ctx.timing.period_ns {
        return Err(invalid_data(format!(
            "safety reflex policy {pid} ONNX period_ns ({}) differs from configured timing.period_ns ({})",
            verified_model.period_ns(),
            ctx.timing.period_ns
        )));
    }
    let bound_axes = verified_model.bind_axes(
        &spec,
        ctx.joint_names,
        ctx.body_limits_rad,
        ctx.gimbal_joints,
        ctx.gimbal_limits_rad,
        entry.joint_mapping.as_ref(),
    )?;
    let allowed_body_mask = topology_body_mask(ctx.joint_names.len()) & bound_axes.body_mask_u32();
    if allowed_body_mask == 0 {
        return Err(invalid_data(format!(
            "safety reflex policy {pid} binds zero body joints"
        )));
    }
    let actuation = resolve_actuation(allowed_body_mask, entry.default_actuation)?;
    let stand_hold_targets_rad =
        resolve_stand_hold_targets(pid, &bound_axes, actuation.active_mask, ctx.joint_names)?;
    let mut present_gimbal_mask = 0u8;
    for (slot, joint_opt) in ctx.gimbal_joints.iter().enumerate() {
        if joint_opt.is_some() {
            present_gimbal_mask |= 1u8 << slot;
        }
    }
    let reflex_entry_gate = entry
        .entry_gate
        .as_ref()
        .map(|gate| {
            let mut compiled = CompiledEntryGate::from_body_topology(
                gate,
                ctx.joint_names,
                Some(ctx.body_limits_rad),
                Some(&stand_hold_targets_rad[..ctx.joint_names.len()]),
            )?;
            compiled.bind_handoff_sources(|src_id| ctx.catalog_slots.get(src_id).copied());
            Ok::<_, io::Error>(compiled)
        })
        .transpose()?;
    Ok(CompiledSafetyReflex {
        policy_id: entry.policy_id.clone(),
        entry_digest: digests.entry,
        actuation,
        stop_plan,
        stand_hold_targets_rad,
        present_gimbal_mask,
        reflex_entry_gate,
        contract,
        contract_sha256,
        verified_model,
        bound_axes,
        spec,
    })
}

/// Unified ORT-free policy compiler shared verbatim by `--check-config` and production preload.
/// Reads each contract, ONNX model, and reference file strictly once.
pub(crate) fn compile_policy_entry(
    entry: &PolicyConfigEntry,
    ctx: PolicyCompilationContext<'_>,
) -> io::Result<CompiledPolicyEntry> {
    validate_policy_qualification(entry, ctx.target_domain)?;
    let model_path =
        resolve_manifest_relative_path(ctx.base_dir, &entry.model_path, "policy.model_path")?;
    let contract_path =
        resolve_manifest_relative_path(ctx.base_dir, &entry.contract_path, "policy.contract_path")?;
    let reference_path = entry
        .reference_path
        .as_ref()
        .map(|ref_path| {
            resolve_manifest_relative_path(ctx.base_dir, ref_path, "policy.reference_path")
        })
        .transpose()?;
    let pid = &entry.policy_id;
    let entry_digest = parse_labeled_digest(&entry.entry_digest_sha256, "entry_digest_sha256")?;
    if entry_digest == [0u8; 32] {
        return Err(invalid_data(format!(
            "policy {pid} entry_digest_sha256 must be non-zero"
        )));
    }
    let model_digest = parse_labeled_digest(&entry.model_sha256, "model_sha256")?;
    let contract_digest = parse_labeled_digest(&entry.contract_sha256, "contract_sha256")?;
    if model_digest == [0u8; 32] || contract_digest == [0u8; 32] {
        return Err(invalid_data(format!(
            "policy {pid} model_sha256 and contract_sha256 must be non-zero"
        )));
    }
    let digests = PolicyDigests {
        entry: entry_digest,
        model: model_digest,
        contract: contract_digest,
    };
    let expected_reference_sha = match (&reference_path, entry.reference_sha256.as_deref()) {
        (Some(_), Some(raw)) => {
            let dig = parse_labeled_digest(raw, "reference_sha256")?;
            if dig == [0u8; 32] {
                return Err(invalid_data(format!(
                    "policy {pid} reference_sha256 must be non-zero"
                )));
            }
            Some(dig)
        }
        (Some(_), None) => {
            return Err(invalid_data(format!(
                "policy {pid} requires explicit reference_sha256"
            )));
        }
        (None, Some(_)) => {
            return Err(invalid_data(format!(
                "policy {pid} sets reference_sha256 without reference_path"
            )));
        }
        (None, None) => None,
    };

    let contract_bytes = fs::read(&contract_path)?;
    if let Some(spec) = entry.safety_reflex.clone() {
        let compiled =
            compile_safety_reflex_entry(entry, &model_path, spec, ctx, digests, &contract_bytes)?;
        return Ok(CompiledPolicyEntry::SafetyReflex(Box::new(compiled)));
    }

    let (validated_contract, contract_sha256) =
        ValidatedPolicyContract::from_raw_json(&contract_bytes)?;
    verify_configured_hex_digest(
        &contract_sha256,
        &digests.contract,
        &format!("policy {pid} contract_path"),
        "contract_sha256",
    )?;
    let resolved_action_indices = resolve_named_joint_indices(
        pid,
        validated_contract.contract(),
        ctx.joint_names,
        entry.joint_mapping.as_ref(),
    )?;
    let allowed_body_mask = topology_body_mask(ctx.joint_names.len())
        & topology_body_mask(validated_contract.contract().axis_count());
    let actuation = resolve_actuation(allowed_body_mask, entry.default_actuation)?;

    let verified_model = SkillPolicy::verify_onnx_file_validated(&model_path, &validated_contract)?;
    verify_configured_hex_digest(
        verified_model.sha256(),
        &digests.model,
        &format!("policy {pid} model_path"),
        "model_sha256",
    )?;
    let kind = compile_standard_policy_kind(
        entry,
        reference_path.as_deref(),
        &verified_model,
        &validated_contract,
        expected_reference_sha,
        ctx,
    )?;
    let common = CompiledPolicyCommon {
        policy_id: entry.policy_id.clone(),
        validated_contract,
        contract_sha256,
        verified_model,
        entry_digest: digests.entry,
        resolved_action_indices,
        actuation,
    };

    Ok(CompiledPolicyEntry::Standard {
        common: Box::new(common),
        kind: Box::new(kind),
    })
}
