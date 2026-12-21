// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Off-RT ONNX policy preloader and unified [`PolicySlotId`] catalog builder
//! (`intra_threads = 1`, zero dynamic loading at runtime, zero positional fallbacks,
//! end-to-end `RegisteredPolicyKind` preservation).

pub use crate::config::{
    RateDecelChannelSpec, RateRamp, SettlePlan, StopPlan, compute_rate_channel_mask,
    compute_rate_decel_specs,
};
use crate::{
    command_prep::{PolicyPrepEntry, PolicyPrepTable},
    config::{
        CompiledPolicyCommon, CompiledPolicyEntry, CompiledPolicyKind, CompiledSafetyReflex,
        KernelTimingConfig, PolicyCompilationContext, PolicyConfigEntry, TargetDomain,
        build_policy_id_index, compile_policy_entry, invalid_data, pack_body_limits_f32,
        reject_forbidden_path, topology_body_mask, validate_joint_names,
        validate_policy_list_metadata,
    },
};
use onboard_hardware_sdk::{
    hal_rt::{MAX_BODY_JOINTS, MAX_GIMBAL_AXES},
    release::ActiveRelease,
};
use onboard_robot_control_policy::{
    CompiledEntryGate, Joint, JointGoalRange, PreloadedPolicySlot, ReflexPolicy, Runtime,
    SkillPolicy,
};
pub use onboard_robot_control_policy::{PolicySlotId, PreloadedSafetyReflex};
use onboard_robot_control_sdk::ValidatedSkillChannels;
use std::{collections::BTreeMap, io, path::Path, sync::Arc};

/// Long-lived RT policy kind preserved end-to-end without boolean flags or split optional
/// payloads. Kept inline for fixed-size RT descriptor storage.
#[allow(clippy::large_enum_variant)]
pub enum RegisteredPolicyKind {
    /// Continuous channel-driven policy (`PolicyReference::SkillInput`).
    ChannelDriven {
        stop_plan: StopPlan,
        entry_policy: Option<Arc<SkillPolicy>>,
    },
    /// Finite timed program (`ReferenceProgram` or `SelfContainedProgram`,
    /// `PolicyReference::TimedPolicy`), always `StopPlan::CancelOnly` and
    /// `deadman_applicable == false`.
    TimedProgram {
        has_completion: bool,
        entry_policy: Option<Arc<SkillPolicy>>,
    },
    /// Safety-reflex upright hold / fall-protection policy descriptor. One-shot reflex runtime
    /// initialization lives separately on [`KernelPolicyCatalog::safety_reflex`].
    SafetyReflex {
        stop_plan: StopPlan,
        stand_hold_targets_rad: [f32; MAX_BODY_JOINTS],
        entry_gate: Option<CompiledEntryGate>,
    },
}

/// Static RT policy registration metadata loaded off-RT before entering the 50 Hz RT loop.
pub struct RegisteredPolicy {
    pub policy_id: String,
    pub slot_id: PolicySlotId,
    pub snapshot_words: usize,
    pub action_words: usize,
    pub active_mask: u32,
    pub default_kp_scale: f32,
    pub default_kd_scale: f32,
    pub approved_approval_digest: [u8; 32],
    pub approved_catalog_generation: u64,
    pub approved_entry_digest: [u8; 32],
    pub kind: RegisteredPolicyKind,
}

impl RegisteredPolicy {
    /// Returns the compiled immutable [`StopPlan`] for this policy.
    pub const fn stop_plan(&self) -> StopPlan {
        match &self.kind {
            RegisteredPolicyKind::ChannelDriven { stop_plan, .. }
            | RegisteredPolicyKind::SafetyReflex { stop_plan, .. } => *stop_plan,
            RegisteredPolicyKind::TimedProgram { .. } => StopPlan::CancelOnly,
        }
    }

    /// Single source of truth for whether this policy authorizes controlled `Stop` ->
    /// `Stopping` -> `HoldSettled` settling.
    pub const fn permits_stop(&self) -> bool {
        self.stop_plan().permits_stop()
    }

    /// Explicit deadman lease applicability:
    /// - Finite timed programs explicitly ignore controller deadman TTL (`false`).
    /// - Continuous / reflex policies apply deadman iff they have an executable `StopPlan`.
    pub const fn deadman_applicable(&self) -> bool {
        match &self.kind {
            RegisteredPolicyKind::TimedProgram { .. } => false,
            RegisteredPolicyKind::ChannelDriven { stop_plan, .. }
            | RegisteredPolicyKind::SafetyReflex { stop_plan, .. } => stop_plan.permits_stop(),
        }
    }

    pub const fn is_timed_program(&self) -> bool {
        matches!(self.kind, RegisteredPolicyKind::TimedProgram { .. })
    }

    pub const fn is_safety_reflex(&self) -> bool {
        matches!(self.kind, RegisteredPolicyKind::SafetyReflex { .. })
    }
}

/// Complete RT policy catalog handed into `RobotKernel::new`, binding RT descriptors, warmed
/// worker slots, and optional one-shot safety-reflex runtime init under one [`PolicySlotId`]
/// index space.
#[derive(Default)]
pub struct KernelPolicyCatalog {
    pub registered: Vec<RegisteredPolicy>,
    pub worker_slots: Vec<Arc<dyn PreloadedPolicySlot>>,
    pub safety_reflex: Option<PreloadedSafetyReflex>,
}

/// Off-RT policy preloading options carrying full [`KernelTimingConfig`], path resolution,
/// target-domain qualification gate policy, and authoritative platform physical joint limits
/// (`[min_rad, max_rad]` in `joint_names` order) plus optional HAL-slot gimbal metadata.
#[derive(Clone, Copy, Debug)]
pub struct PolicyPreloadOptions<'a> {
    pub ort_library_path: Option<&'a Path>,
    pub timing: KernelTimingConfig,
    pub base_dir: Option<&'a Path>,
    pub target_domain: TargetDomain,
    pub body_limits_rad: &'a [[f64; 2]],
    pub gimbal_joints: &'a [Option<String>; MAX_GIMBAL_AXES],
    pub gimbal_limits_rad: &'a [Option<[f64; 2]>; MAX_GIMBAL_AXES],
}

/// Empty gimbal metadata constant for body-only tests and callers without a configured gimbal.
pub const NO_GIMBAL_JOINTS: [Option<String>; MAX_GIMBAL_AXES] = [None, None, None];
/// Empty gimbal limits constant for body-only tests and callers without a configured gimbal.
pub const NO_GIMBAL_LIMITS: [Option<[f64; 2]>; MAX_GIMBAL_AXES] = [None, None, None];

/// Typed off-RT preload request grouping policy entries, HAL assembly joint order, active release,
/// and runtime preloading options.
#[derive(Clone, Copy, Debug)]
pub struct PreloadRequest<'a> {
    pub entries: &'a [PolicyConfigEntry],
    pub joint_names: &'a [String],
    pub active_release: &'a ActiveRelease,
    pub config_approval_digest: [u8; 32],
    pub options: PolicyPreloadOptions<'a>,
}

/// Unified off-RT preload outcome pairing the RT [`KernelPolicyCatalog`] with the off-RT
/// [`PolicyPrepTable`].
pub struct PreloadOutcome {
    pub catalog: KernelPolicyCatalog,
    pub prep_table: PolicyPrepTable,
}

/// Single private catalog builder assigning unified [`PolicySlotId`]s across RT descriptors,
/// off-RT prep entries, warmed worker slots, and optional one-shot safety-reflex initialization.
struct PolicyCatalogBuilder {
    registered: Vec<RegisteredPolicy>,
    prep_entries: Vec<PolicyPrepEntry>,
    worker_slots: Vec<Arc<dyn PreloadedPolicySlot>>,
    safety_reflex: Option<PreloadedSafetyReflex>,
}

impl PolicyCatalogBuilder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            registered: Vec::with_capacity(cap),
            prep_entries: Vec::with_capacity(cap),
            worker_slots: Vec::with_capacity(cap),
            safety_reflex: None,
        }
    }

    fn next_slot_id(&self) -> io::Result<PolicySlotId> {
        let raw = u32::try_from(self.registered.len())
            .map_err(|_| invalid_data("policy catalog slot count exceeds u32::MAX"))?;
        Ok(PolicySlotId(raw))
    }

    fn push_standard(
        &mut self,
        common: &CompiledPolicyCommon,
        policy: Arc<SkillPolicy>,
        channels: ValidatedSkillChannels,
        kind: RegisteredPolicyKind,
        approved_approval_digest: [u8; 32],
        approved_catalog_generation: u64,
    ) -> io::Result<()> {
        let slot_id = self.next_slot_id()?;
        let policy_for_state = Arc::clone(&policy);
        self.registered.push(RegisteredPolicy {
            policy_id: common.policy_id.clone(),
            slot_id,
            snapshot_words: policy.snapshot_words(),
            action_words: policy.action_width(),
            active_mask: common.actuation.active_mask,
            default_kp_scale: common.actuation.kp_scale,
            default_kd_scale: common.actuation.kd_scale,
            approved_approval_digest,
            approved_catalog_generation,
            approved_entry_digest: common.entry_digest,
            kind,
        });
        self.prep_entries.push(PolicyPrepEntry {
            policy_id: common.policy_id.clone(),
            policy_idx: slot_id.as_usize(),
            sorted_channels: channels,
            state_factory: Some(Arc::new(move || policy_for_state.new_state())),
        });
        self.worker_slots
            .push(policy as Arc<dyn PreloadedPolicySlot>);
        Ok(())
    }

    fn push_safety_reflex(
        &mut self,
        reflex: CompiledSafetyReflex,
        loaded: ReflexPolicy,
        approved_approval_digest: [u8; 32],
        approved_catalog_generation: u64,
    ) -> io::Result<()> {
        if self.safety_reflex.is_some() {
            return Err(invalid_data(
                "at most one safety_reflex policy may be configured",
            ));
        }
        let slot_id = self.next_slot_id()?;
        let layout = loaded.layout();
        self.registered.push(RegisteredPolicy {
            policy_id: reflex.policy_id.clone(),
            slot_id,
            snapshot_words: layout.history_len * layout.frame_dim,
            action_words: layout.axis_count,
            active_mask: reflex.actuation.active_mask,
            default_kp_scale: reflex.actuation.kp_scale,
            default_kd_scale: reflex.actuation.kd_scale,
            approved_approval_digest,
            approved_catalog_generation,
            approved_entry_digest: reflex.entry_digest,
            kind: RegisteredPolicyKind::SafetyReflex {
                stop_plan: reflex.stop_plan,
                stand_hold_targets_rad: reflex.stand_hold_targets_rad,
                entry_gate: reflex.reflex_entry_gate,
            },
        });
        self.prep_entries.push(PolicyPrepEntry {
            policy_id: reflex.policy_id,
            policy_idx: slot_id.as_usize(),
            sorted_channels: ValidatedSkillChannels::default(),
            state_factory: None,
        });
        self.worker_slots
            .push(Arc::new(loaded) as Arc<dyn PreloadedPolicySlot>);
        self.safety_reflex = Some(PreloadedSafetyReflex {
            slot_id,
            spec: reflex.spec,
            layout,
            bound_axes: reflex.bound_axes,
            active_mask: reflex.actuation.active_mask,
            present_gimbal_mask: reflex.present_gimbal_mask,
            kp_scale: reflex.actuation.kp_scale,
            kd_scale: reflex.actuation.kd_scale,
        });
        Ok(())
    }

    fn finish(
        self,
        period_ns: u64,
        topo_mask: u32,
        packed_limits: [[f32; 2]; MAX_BODY_JOINTS],
    ) -> PreloadOutcome {
        PreloadOutcome {
            catalog: KernelPolicyCatalog {
                registered: self.registered,
                worker_slots: self.worker_slots,
                safety_reflex: self.safety_reflex,
            },
            prep_table: PolicyPrepTable::new(
                self.prep_entries,
                period_ns,
                topo_mask,
                packed_limits,
            ),
        }
    }
}

/// Executes a typed [`PreloadRequest`] off-RT, running the exact same ORT-free compilation
/// pipeline as `--check-config`, then loading & warming each policy slot once and immediately
/// releasing raw model bytes before proceeding to the next policy.
pub fn preload_policies(request: PreloadRequest<'_>) -> io::Result<PreloadOutcome> {
    validate_joint_names(request.joint_names)?;
    request.options.timing.validate()?;
    if request.config_approval_digest == [0u8; 32]
        || request.config_approval_digest != request.active_release.approval_digest
        || request.active_release.catalog_generation == 0
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "configured approval_digest_sha256 does not match active_release approval binding",
        ));
    }
    let topo_mask = topology_body_mask(request.joint_names.len());
    let packed_limits =
        pack_body_limits_f32(request.options.body_limits_rad, request.joint_names.len())?;
    if request.entries.is_empty() {
        return Ok(PolicyCatalogBuilder::with_capacity(0).finish(
            request.options.timing.period_ns,
            topo_mask,
            packed_limits,
        ));
    }
    let expected_reflex_idx =
        validate_policy_list_metadata(request.entries, request.options.target_domain)?;
    let catalog_slots = build_policy_id_index(request.entries);
    let runtime = open_ort_runtime(request.options.ort_library_path)?;
    let compile_ctx = PolicyCompilationContext {
        joint_names: request.joint_names,
        body_limits_rad: request.options.body_limits_rad,
        gimbal_joints: request.options.gimbal_joints,
        gimbal_limits_rad: request.options.gimbal_limits_rad,
        timing: &request.options.timing,
        base_dir: request.options.base_dir,
        target_domain: request.options.target_domain,
        catalog_slots: &catalog_slots,
    };

    let mut builder = PolicyCatalogBuilder::with_capacity(request.entries.len());

    for (idx, entry) in request.entries.iter().enumerate() {
        let compiled = compile_policy_entry(entry, compile_ctx)?;
        match compiled {
            CompiledPolicyEntry::Standard { common, kind } => {
                load_and_register_standard(
                    &runtime,
                    *common,
                    *kind,
                    request.joint_names,
                    request.options.body_limits_rad,
                    request.options.target_domain,
                    &catalog_slots,
                    request.config_approval_digest,
                    request.active_release.catalog_generation,
                    &mut builder,
                )?;
            }
            CompiledPolicyEntry::SafetyReflex(reflex) => {
                if expected_reflex_idx != Some(idx) {
                    return Err(invalid_data(
                        "at most one safety_reflex policy may be configured",
                    ));
                }
                load_and_register_reflex(
                    &runtime,
                    *reflex,
                    request.options.timing.period_ns,
                    request.config_approval_digest,
                    request.active_release.catalog_generation,
                    &mut builder,
                )?;
            }
        }
    }

    Ok(builder.finish(request.options.timing.period_ns, topo_mask, packed_limits))
}

fn open_ort_runtime(ort_library_path: Option<&Path>) -> io::Result<Runtime> {
    let ort_lib = ort_library_path.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "configured policies require ort_library_path",
        )
    })?;
    reject_forbidden_path(ort_lib, "ort_library_path")?;
    Runtime::open(ort_lib)
}

fn apply_platform_goal_limits(
    loaded: &mut SkillPolicy,
    joint_names: &[String],
    body_limits_rad: &[[f64; 2]],
) -> io::Result<()> {
    let ranges: Vec<JointGoalRange<'_>> = joint_names
        .iter()
        .zip(body_limits_rad.iter())
        .map(|(name, &limits_rad)| JointGoalRange {
            body_joint: name.as_str(),
            limits_rad,
        })
        .collect();
    loaded.tighten_goal_limits(&ranges)
}

#[allow(clippy::too_many_arguments)]
fn load_and_register_standard(
    runtime: &Runtime,
    common: CompiledPolicyCommon,
    kind: CompiledPolicyKind,
    joint_names: &[String],
    body_limits_rad: &[[f64; 2]],
    target_domain: TargetDomain,
    catalog_slots: &BTreeMap<&str, usize>,
    approved_approval_digest: [u8; 32],
    approved_catalog_generation: u64,
    builder: &mut PolicyCatalogBuilder,
) -> io::Result<()> {
    let action_joints = &common.validated_contract.contract().action_joints;
    let joints: Vec<Joint<'_>> = common
        .resolved_action_indices
        .iter()
        .zip(joint_names.iter())
        .map(|(&action_idx, body_joint)| Joint {
            model_joint: action_joints[action_idx].as_str(),
            body_joint: body_joint.as_str(),
        })
        .collect();
    let (plan, channels, stop_plan_opt) = match kind {
        CompiledPolicyKind::ChannelDriven { plan, stop_plan } => {
            let channels = plan.channels().cloned().unwrap_or_default();
            (plan, channels, Some(stop_plan))
        }
        CompiledPolicyKind::ReferenceProgram { plan }
        | CompiledPolicyKind::SelfContainedProgram { plan } => {
            (plan, ValidatedSkillChannels::default(), None)
        }
    };
    let mut loaded = runtime.load_compiled_policy(
        &common.verified_model,
        &common.validated_contract,
        plan,
        &joints,
    )?;
    loaded.bind_handoff_sources(|src_id| catalog_slots.get(src_id).copied())?;
    // Physical hardware already incurs real sensor/bus latency; clear simulated observation
    // delays unconditionally on TargetDomain::Board so policies are never double-delayed.
    if target_domain == TargetDomain::Board {
        loaded.clear_sensor_delays()?;
    }
    apply_platform_goal_limits(&mut loaded, joint_names, body_limits_rad)?;
    let has_completion = loaded.has_completion();
    let policy = Arc::new(loaded);
    let reg_kind = match stop_plan_opt {
        Some(stop_plan) => RegisteredPolicyKind::ChannelDriven {
            stop_plan,
            entry_policy: Some(Arc::clone(&policy)),
        },
        None => RegisteredPolicyKind::TimedProgram {
            has_completion,
            entry_policy: Some(Arc::clone(&policy)),
        },
    };
    builder.push_standard(
        &common,
        policy,
        channels,
        reg_kind,
        approved_approval_digest,
        approved_catalog_generation,
    )
}

fn load_and_register_reflex(
    runtime: &Runtime,
    reflex: CompiledSafetyReflex,
    expected_period_ns: u64,
    approved_approval_digest: [u8; 32],
    approved_catalog_generation: u64,
    builder: &mut PolicyCatalogBuilder,
) -> io::Result<()> {
    let loaded = ReflexPolicy::load_verified_with_axes(
        runtime,
        &reflex.verified_model,
        &reflex.contract,
        reflex.bound_axes.clone(),
    )?;
    let layout = loaded.layout();
    if layout.period_ns != expected_period_ns {
        return Err(invalid_data(format!(
            "safety reflex {} ONNX period_ns ({}) differs from configured timing.period_ns ({expected_period_ns})",
            reflex.policy_id, layout.period_ns
        )));
    }
    builder.push_safety_reflex(
        reflex,
        loaded,
        approved_approval_digest,
        approved_catalog_generation,
    )
}
