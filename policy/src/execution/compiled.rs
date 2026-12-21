// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! ORT-free policy compilation pipeline shared verbatim by `--check-config` and production
//! preloading.
//!
//! Compiles validated contracts, verified ONNX metadata, reference trajectories, self-contained
//! timed schedules, command-channel bindings, and entry gates (including source-bound
//! `handoff_poses`) ONCE without initializing ONNX Runtime, so offline checks and live preloads
//! enforce identical pure-data contracts.

use super::{
    observation::extract_channel_command,
    program::{
        ProgramMotion, ReferenceMaterial, ReferenceProgramSource, SelfContainedProgram,
        model_default_gravity, parse_reference_command_layout,
        validate_self_contained_command_semantics,
    },
};
use crate::{
    admission::{CompiledEntryGate, EntryGate, SettlingLimits},
    contract::{
        Metadata, PolicyIoContract, ResolvedObservationLayout, ValidatedPolicyContract, invalid,
        qualify, verify_raw_sha256_hex,
    },
};
use onboard_robot_control_sdk::{SkillChannelSpec, TimedPolicySchedule, ValidatedSkillChannels};
use std::{fs, io, path::Path, time::Duration};

/// Cold-verified immutable ONNX model artifact (raw bytes, SHA-256 hex digest, and qualified
/// metadata) constructed by reading the ONNX file once so normal startup performs zero duplicate
/// disk reads or metadata parses.
pub struct VerifiedOnnxModel {
    pub(super) bytes: Vec<u8>,
    pub(super) sha256: String,
    pub(super) metadata: Metadata,
}

impl VerifiedOnnxModel {
    pub(super) fn verify_inner(model_path: &Path, contract: &PolicyIoContract) -> io::Result<Self> {
        let bytes = fs::read(model_path)?;
        let sha256 = verify_raw_sha256_hex(
            &bytes,
            &contract.sha256,
            io::ErrorKind::InvalidData,
            "policy model",
        )?;
        let metadata = qualify(&bytes, &contract.command_semantics)?;
        Ok(Self {
            bytes,
            sha256,
            metadata,
        })
    }

    /// Returns the raw-byte SHA-256 lowercase hex digest computed during verification.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub(super) fn metadata(&self) -> &Metadata {
        &self.metadata
    }
}

/// ORT-free compiled channel-driven skill plan (validated channels, bound command layout,
/// entry gate, and default warmup command).
pub struct CompiledChannelPlan {
    pub(super) channels: ValidatedSkillChannels,
    pub(super) command_channels: Vec<(String, i32)>,
    pub(super) entry_gate: EntryGate,
    pub(super) warmup_command: Vec<f64>,
}

/// ORT-free compiled reference-guided timed program (parsed & verified reference bank, endpoints,
/// timing schedule, optional qualified endpoint hold, and warmup command).
pub struct CompiledReferencePlan {
    pub(super) material: ReferenceMaterial,
    pub(super) settling: Option<SettlingLimits>,
    pub(super) warmup_command: Vec<f64>,
}

/// ORT-free compiled self-contained timed program (validated `normalized_phase` / `zero_command`
/// motion, model gravity parity, optional qualified endpoint hold, entry gate, and warmup command).
pub struct CompiledSelfContainedPlan {
    pub(super) motion: ProgramMotion,
    pub(super) entry_gate: EntryGate,
    pub(super) settling: Option<SettlingLimits>,
    pub(super) warmup_command: Vec<f64>,
}

/// Complete ORT-free compiled policy plan preserved as a tagged union from validation through
/// production ORT loading.
pub enum CompiledSkillPlan {
    ChannelDriven(CompiledChannelPlan),
    ReferenceProgram(CompiledReferencePlan),
    SelfContainedProgram(CompiledSelfContainedPlan),
}

impl CompiledSkillPlan {
    /// Compiles a channel-driven policy off-RT without initializing ONNX Runtime: binds command
    /// channels to the contract's `Command` observation, verifies default-input command extraction,
    /// and validates the full [`EntryGate`] (including `handoff_poses`) against `body_joints`.
    pub fn compile_channel_driven(
        model: &VerifiedOnnxModel,
        validated: &ValidatedPolicyContract,
        channels: ValidatedSkillChannels,
        entry_gate: EntryGate,
        body_joints: &[String],
        body_limits: Option<&[[f64; 2]]>,
    ) -> io::Result<Self> {
        let contract = validated.contract();
        let layout = validated.layout();
        verify_model_contract_sha(model, contract)?;
        let command_channels = bind_command_channels(contract, layout, channels.as_slice())?;
        let default_input = channels.default_input().map_err(invalid)?;
        let mut warmup_command = vec![0.0f64; layout.command_width];
        extract_channel_command(&default_input, &command_channels, &mut warmup_command)
            .map_err(|_| invalid("failed to build default channel warmup command"))?;
        let _ = CompiledEntryGate::from_body_topology(&entry_gate, body_joints, body_limits, None)?;
        Ok(Self::ChannelDriven(CompiledChannelPlan {
            channels,
            command_channels,
            entry_gate,
            warmup_command,
        }))
    }

    /// Compiles a reference-guided timed program off-RT without initializing ONNX Runtime: parses
    /// the command layout, verifies the reference bank JSON, endpoints, timing grid, joint maps,
    /// optional period parity, and optional endpoint-hold settling limits against the reference tail.
    pub fn compile_reference_program(
        model: &VerifiedOnnxModel,
        validated: &ValidatedPolicyContract,
        source: ReferenceProgramSource<'_>,
        reference_bytes: Option<&[u8]>,
        settling: Option<SettlingLimits>,
        expected_period: Option<Duration>,
    ) -> io::Result<Self> {
        let contract = validated.contract();
        let layout = validated.layout();
        verify_model_contract_sha(model, contract)?;
        let command_layout =
            parse_reference_command_layout(&contract.command_semantics, layout.command_width)?;
        let material = match reference_bytes {
            Some(bytes) => {
                ReferenceMaterial::load_from_bytes(model.metadata(), source, command_layout, bytes)?
            }
            None => ReferenceMaterial::load(model.metadata(), source, command_layout)?,
        };
        if let Some(period) = expected_period
            && material.motion.schedule.period != period
        {
            return Err(invalid(
                "reference policy period differs from configured control period",
            ));
        }
        material.validate_joints(&contract.action_joints)?;
        let qualified_settling = match settling {
            Some(limits) => {
                Some(limits.qualify(material.motion.schedule.period, Some(material.motion.tail))?)
            }
            None => None,
        };
        let mut warmup_command = vec![0.0f64; layout.command_width];
        material
            .motion
            .write_command_rt(Duration::ZERO, &mut warmup_command)
            .map_err(|_| invalid("reference warmup command width mismatch"))?;
        Ok(Self::ReferenceProgram(CompiledReferencePlan {
            material,
            settling: qualified_settling,
            warmup_command,
        }))
    }

    /// Compiles a self-contained timed program off-RT without initializing ONNX Runtime: checks
    /// `command_semantics` vs `phase_ramp_duration`, enforces `normalized_phase` `Command`
    /// observation width >= 1, checks `default_root_quat` gravity parity, qualifies optional
    /// endpoint-hold settling/schedule, and validates the [`EntryGate`] (including `handoff_poses`).
    pub fn compile_self_contained_program(
        model: &VerifiedOnnxModel,
        validated: &ValidatedPolicyContract,
        source: SelfContainedProgram,
        entry_gate: EntryGate,
        settling: Option<SettlingLimits>,
        body_joints: &[String],
        body_limits: Option<&[[f64; 2]]>,
    ) -> io::Result<Self> {
        let contract = validated.contract();
        let layout = validated.layout();
        verify_model_contract_sha(model, contract)?;
        validate_self_contained_command_semantics(contract, &source)?;
        let model_gravity = model_default_gravity(model.metadata())?;
        let mut motion =
            ProgramMotion::self_contained(source, model_gravity, layout.command_width)?;
        let qualified_settling = match settling {
            Some(limits) => Some(motion.configure_endpoint_hold(limits)?),
            None => None,
        };
        let _ = CompiledEntryGate::from_body_topology(&entry_gate, body_joints, body_limits, None)?;
        let mut warmup_command = vec![0.0f64; layout.command_width];
        motion
            .write_command_rt(Duration::ZERO, &mut warmup_command)
            .map_err(|_| invalid("self-contained warmup command width mismatch"))?;
        Ok(Self::SelfContainedProgram(CompiledSelfContainedPlan {
            motion,
            entry_gate,
            settling: qualified_settling,
            warmup_command,
        }))
    }

    /// Returns the validated channel set for a `ChannelDriven` plan, or `None` for timed programs.
    pub fn channels(&self) -> Option<&ValidatedSkillChannels> {
        match self {
            Self::ChannelDriven(plan) => Some(&plan.channels),
            Self::ReferenceProgram(_) | Self::SelfContainedProgram(_) => None,
        }
    }

    /// Returns the compiled timed schedule for finite programs, if available.
    pub fn timed_schedule(&self) -> Option<TimedPolicySchedule> {
        match self {
            Self::ChannelDriven(_) => None,
            Self::ReferenceProgram(plan) => Some(plan.material.motion.schedule),
            Self::SelfContainedProgram(plan) => plan.motion.schedule(),
        }
    }
}

fn verify_model_contract_sha(
    model: &VerifiedOnnxModel,
    contract: &PolicyIoContract,
) -> io::Result<()> {
    if contract.sha256 != model.sha256 {
        return Err(invalid(
            "policy model SHA-256 differs from PolicyIoContract",
        ));
    }
    Ok(())
}

fn bind_command_channels(
    contract: &PolicyIoContract,
    layout: &ResolvedObservationLayout,
    channels: &[SkillChannelSpec],
) -> io::Result<Vec<(String, i32)>> {
    let declared = contract.command_channel_ids().unwrap_or(&[]);
    if declared.is_empty() && layout.command_width == 0 {
        return Ok(Vec::new());
    }
    if declared.len() != layout.command_width {
        return Err(invalid(
            "channel-driven PolicyIoContract must declare explicit channel_ids matching Command width",
        ));
    }
    let mut mapped = Vec::with_capacity(declared.len());
    for id in declared {
        let spec = channels.iter().find(|c| c.id == *id).ok_or_else(|| {
            invalid("PolicyIoContract command channel_id missing from ControlMode channels")
        })?;
        mapped.push((spec.id.clone(), spec.scale_exp));
    }
    Ok(mapped)
}
