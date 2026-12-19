// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Declarative `PolicyIoContract` — single source of truth for ONNX tensor shapes,
//! observation terms and per-term delays, history layout, named axis orders, and action reset.

use onboard_robot_control_sdk::{MAX_BODY_JOINTS, MAX_GIMBAL_AXES, format_hex_32, parse_hex_32};
pub use onboard_robot_control_sdk::{
    intersect_finite_intervals, validate_finite_interval, validate_finite_interval_f32,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, io, num::NonZeroUsize};

/// Canonical declarative `PolicyIoContract` / `SafetyReflexIoContract` format version.
pub const CONTRACT_VERSION: u32 = 2;

/// Maximum fixed action/position axis words supported in the single-flight RT mailbox.
pub const MAX_MAILBOX_ACTION_WORDS: usize = MAX_BODY_JOINTS + MAX_GIMBAL_AXES;

/// Maximum fixed observation snapshot words supported in the single-flight RT mailbox.
pub const MAX_MAILBOX_SNAPSHOT_WORDS: usize = 4096;

/// Canonical `command_semantics` marker for `safety_reflex` `PolicyIoContract` v2 documents.
pub const REFLEX_COMMAND_SEMANTICS: &str = "safety_reflex";

/// Canonical ONNX `signal_layout` metadata string matching [`ReflexFrameLayout`].
pub const REFLEX_SIGNAL_LAYOUT: &str = "angular_velocity,projected_gravity,q,dq,adopted_target";

/// Single-source-of-truth per-frame feature layout for `safety_reflex` ONNX observations.
///
/// Precomputed once off-RT from `axis_count` and optional `remaining_slots`, then consumed
/// identically by `SafetyReflexIoContract`, ONNX metadata verification, and 50 Hz RT frame filling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReflexFrameLayout {
    pub axis_count: usize,
    pub signal_count: usize,
    pub angular_velocity_offset: usize,
    pub projected_gravity_offset: usize,
    pub q_offset: usize,
    pub dq_offset: usize,
    pub adopted_target_offset: usize,
    pub value_offset: usize,
    pub valid_offset: usize,
    pub age_offset: usize,
    pub remaining_slot_offset: Option<usize>,
    pub frame_dim: usize,
}

impl ReflexFrameLayout {
    pub fn new(axis_count: usize, has_remaining_slot: bool) -> io::Result<Self> {
        if axis_count == 0 || axis_count > MAX_MAILBOX_ACTION_WORDS {
            return Err(invalid(
                "safety_reflex axis_count must be positive and within MAX_MAILBOX_ACTION_WORDS",
            ));
        }
        let angular_velocity_offset = 0;
        let projected_gravity_offset = 3;
        let q_offset = 6;
        let dq_offset = q_offset + axis_count;
        let adopted_target_offset = dq_offset + axis_count;
        let signal_count = adopted_target_offset + axis_count;
        let value_offset = 0;
        let valid_offset = signal_count;
        let age_offset = 2 * signal_count;
        let base_dim = 3 * signal_count;
        let (remaining_slot_offset, frame_dim) = if has_remaining_slot {
            (Some(base_dim), base_dim + 1)
        } else {
            (None, base_dim)
        };
        Ok(Self {
            axis_count,
            signal_count,
            angular_velocity_offset,
            projected_gravity_offset,
            q_offset,
            dq_offset,
            adopted_target_offset,
            value_offset,
            valid_offset,
            age_offset,
            remaining_slot_offset,
            frame_dim,
        })
    }

    pub fn from_contract_dims(axis_count: usize, frame_dim: usize) -> io::Result<Self> {
        let base = Self::new(axis_count, false)?;
        if frame_dim == base.frame_dim {
            return Ok(base);
        }
        let with_rem = Self::new(axis_count, true)?;
        if frame_dim == with_rem.frame_dim {
            return Ok(with_rem);
        }
        Err(invalid(
            "safety_reflex PolicyIoContract v2 input frame_dim inconsistent with axis count",
        ))
    }

    #[inline]
    pub const fn value_index(self, signal_idx: usize) -> usize {
        self.value_offset + signal_idx
    }

    #[inline]
    pub const fn valid_index(self, signal_idx: usize) -> usize {
        self.valid_offset + signal_idx
    }

    #[inline]
    pub const fn age_index(self, signal_idx: usize) -> usize {
        self.age_offset + signal_idx
    }

    #[inline]
    pub const fn q_signal(self, axis_idx: usize) -> usize {
        self.q_offset + axis_idx
    }

    #[inline]
    pub const fn dq_signal(self, axis_idx: usize) -> usize {
        self.dq_offset + axis_idx
    }

    #[inline]
    pub const fn adopted_target_signal(self, axis_idx: usize) -> usize {
        self.adopted_target_offset + axis_idx
    }
}

/// Computes the raw-byte SHA-256 32-byte digest (`[u8; 32]`) once.
pub fn digest_raw_bytes(raw: &[u8]) -> [u8; 32] {
    Sha256::digest(raw).into()
}

/// Computes raw-byte SHA-256 formatted as 64 lowercase hex characters via HWI SSOT.
pub fn digest_raw_hex(raw: &[u8]) -> String {
    format_hex_32(&digest_raw_bytes(raw))
}

/// Verifies raw bytes against a strict 64-character lowercase hex SHA-256 digest,
/// comparing `[u8; 32]` internally and returning the verified lowercase hex digest.
pub fn verify_raw_sha256_hex(
    raw: &[u8],
    expected_hex: &str,
    mismatch_kind: io::ErrorKind,
    label: &str,
) -> io::Result<String> {
    let expected = parse_hex_32(expected_hex)
        .map_err(|_| invalid("expected SHA-256 digest must be 64 lowercase hex characters"))?;
    let actual = digest_raw_bytes(raw);
    let actual_hex = format_hex_32(&actual);
    if actual != expected {
        return Err(io::Error::new(
            mismatch_kind,
            format!("{label} SHA-256 ({actual_hex}) differs from expected ({expected_hex})"),
        ));
    }
    Ok(actual_hex)
}

fn validate_contract_header(
    contract_version: u32,
    model_version: &str,
    sha256: &str,
    require_trimmed_model_version: bool,
    err_msg: &'static str,
) -> io::Result<[u8; 32]> {
    if contract_version != CONTRACT_VERSION
        || model_version.trim().is_empty()
        || (require_trimmed_model_version && model_version != model_version.trim())
    {
        return Err(invalid(err_msg));
    }
    parse_hex_32(sha256).map_err(|_| invalid(err_msg))
}

pub(crate) fn gravity_aligned(actual: [f64; 3], target: [f64; 3], min_cos: f64) -> bool {
    let norm = squared_norm(actual).sqrt();
    let dot = actual
        .into_iter()
        .zip(target)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    norm.is_finite() && norm > 0.0 && dot.is_finite() && dot >= norm * min_cos
}

pub(crate) fn squared_norm(vector: [f64; 3]) -> f64 {
    vector.into_iter().map(|value| value * value).sum()
}

pub(crate) fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// Explicit ONNX input/output tensor specification validated at load time.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: String,
    pub shape: [usize; 2],
}

impl TensorSpec {
    pub fn validate(&self, expected_width: usize) -> io::Result<()> {
        if self.name.trim().is_empty()
            || self.dtype != "float32"
            || self.shape != [1, expected_width]
            || expected_width == 0
        {
            return Err(invalid("invalid policy ONNX tensor specification"));
        }
        Ok(())
    }
}

/// Closed set of observation terms supported by the public policy engine.
/// Each term carries its own single-source-of-truth `delay_ticks` (`0` or `1`).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationTerm {
    BaseAngularVelocity {
        delay_ticks: u8,
    },
    ProjectedGravity {
        delay_ticks: u8,
    },
    JointPositions {
        delay_ticks: u8,
    },
    JointVelocities {
        delay_ticks: u8,
    },
    PreviousActions,
    Command {
        width: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        channel_ids: Vec<String>,
    },
}

impl ObservationTerm {
    pub fn width(&self, axis_count: usize) -> usize {
        match self {
            Self::BaseAngularVelocity { .. } | Self::ProjectedGravity { .. } => 3,
            Self::JointPositions { .. } | Self::JointVelocities { .. } | Self::PreviousActions => {
                axis_count
            }
            Self::Command { width, .. } => *width,
        }
    }

    pub fn onnx_name(&self) -> &'static str {
        match self {
            Self::BaseAngularVelocity { .. } => "base_ang_vel",
            Self::ProjectedGravity { .. } => "projected_gravity",
            Self::JointPositions { .. } => "joint_pos",
            Self::JointVelocities { .. } => "joint_vel",
            Self::PreviousActions => "actions",
            Self::Command { .. } => "command",
        }
    }

    pub fn delay_ticks(&self) -> u8 {
        match self {
            Self::BaseAngularVelocity { delay_ticks }
            | Self::ProjectedGravity { delay_ticks }
            | Self::JointPositions { delay_ticks }
            | Self::JointVelocities { delay_ticks } => *delay_ticks,
            Self::PreviousActions | Self::Command { .. } => 0,
        }
    }
}

/// Observation history stacking layout across time steps.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HistoryLayout {
    #[default]
    SingleStep,
    TermMajor {
        steps: NonZeroUsize,
    },
    StepMajor {
        steps: NonZeroUsize,
    },
}

impl HistoryLayout {
    pub fn steps(self) -> usize {
        match self {
            Self::SingleStep => 1,
            Self::TermMajor { steps } | Self::StepMajor { steps } => steps.get(),
        }
    }
}

/// Strategy for initializing the `PreviousActions` observation on tick 0.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionHistoryReset {
    ZeroAction,
    EntryPosition,
}

/// Full declarative policy I/O contract (loaded from manifest and bound into qualification digests).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyIoContract {
    pub contract_version: u32,
    pub model_version: String,
    pub sha256: String,
    pub input: TensorSpec,
    pub output: TensorSpec,
    pub observation_terms: Vec<ObservationTerm>,
    pub history_layout: HistoryLayout,
    pub command_semantics: String,
    pub position_joints: Vec<String>,
    pub velocity_joints: Vec<String>,
    pub action_joints: Vec<String>,
    pub action_history_reset: ActionHistoryReset,
}

/// Resolved slice offsets inside one observation step vector.
#[derive(Clone, Debug)]
pub struct ResolvedObservationLayout {
    pub step_width: usize,
    pub total_width: usize,
    pub history_steps: usize,
    pub history_layout: HistoryLayout,
    pub axis_count: usize,
    pub command_width: usize,
    pub terms: Vec<(ObservationTerm, usize, usize)>, // (term, offset_in_step, width)
}

/// A validated [`PolicyIoContract`] paired with its [`ResolvedObservationLayout`].
///
/// Fields are private so the contract and layout cannot drift apart after initial validation,
/// avoiding redundant layout resolution across cold verification and runtime preloading.
#[derive(Clone, Debug)]
pub struct ValidatedPolicyContract {
    contract: PolicyIoContract,
    layout: ResolvedObservationLayout,
}

impl ValidatedPolicyContract {
    /// Parses raw publisher-signed JSON contract bytes, validates structural invariants once,
    /// and returns `(validated_contract, raw_sha256_hex)` computed over the original raw bytes.
    pub fn from_raw_json(raw: &[u8]) -> io::Result<(Self, String)> {
        let contract: PolicyIoContract = serde_json::from_slice(raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let layout = contract.resolve_layout()?;
        Ok((
            Self { contract, layout },
            PolicyIoContract::digest_raw_hex(raw),
        ))
    }

    /// Validates an already-deserialized [`PolicyIoContract`] once and bundles its resolved layout.
    pub fn new(contract: PolicyIoContract) -> io::Result<Self> {
        let layout = contract.resolve_layout()?;
        Ok(Self { contract, layout })
    }

    pub fn contract(&self) -> &PolicyIoContract {
        &self.contract
    }

    pub fn layout(&self) -> &ResolvedObservationLayout {
        &self.layout
    }
}

impl PolicyIoContract {
    pub fn axis_count(&self) -> usize {
        self.action_joints.len()
    }

    /// Lowercase hex SHA-256 over publisher-signed raw canonical contract bytes.
    pub fn digest_raw_hex(raw: &[u8]) -> String {
        digest_raw_hex(raw)
    }

    /// Parses raw publisher-signed JSON contract bytes, validates structural invariants, and
    /// returns `(contract, raw_sha256_hex)` computed strictly over the original raw bytes.
    pub fn from_raw_json(raw: &[u8]) -> io::Result<(Self, String)> {
        let (validated, digest) = ValidatedPolicyContract::from_raw_json(raw)?;
        Ok((validated.contract, digest))
    }

    pub fn validate(&self) -> io::Result<()> {
        self.resolve_layout().map(|_| ())
    }

    pub fn resolve_layout(&self) -> io::Result<ResolvedObservationLayout> {
        validate_contract_header(
            self.contract_version,
            &self.model_version,
            &self.sha256,
            false,
            "invalid policy contract version, model_version, or sha256",
        )?;
        if self.command_semantics.trim().is_empty() {
            return Err(invalid(
                "invalid policy contract version, model_version, or sha256",
            ));
        }
        let axis_count = self.action_joints.len();
        if axis_count == 0
            || self.position_joints.len() != axis_count
            || self.velocity_joints.len() != axis_count
        {
            return Err(invalid(
                "policy joint name lists must be non-empty and equal length",
            ));
        }
        validate_joint_bijection(&self.action_joints, &self.position_joints)?;
        validate_joint_bijection(&self.action_joints, &self.velocity_joints)?;

        if self.observation_terms.is_empty() {
            return Err(invalid(
                "policy contract requires at least one observation term",
            ));
        }
        let mut seen_kinds = BTreeSet::new();
        let mut step_width = 0usize;
        let mut command_width = 0usize;
        let mut terms = Vec::with_capacity(self.observation_terms.len());
        for term in &self.observation_terms {
            if term.delay_ticks() > 1 {
                return Err(invalid("observation term delay_ticks must be 0 or 1"));
            }
            if !seen_kinds.insert(term.onnx_name()) {
                return Err(invalid(
                    "duplicate observation term kind in PolicyIoContract",
                ));
            }
            if let ObservationTerm::Command { width, channel_ids } = term {
                if *width == 0 {
                    return Err(invalid("Command observation term width must be positive"));
                }
                if !channel_ids.is_empty() && channel_ids.len() != *width {
                    return Err(invalid(
                        "Command observation term channel_ids length must match width",
                    ));
                }
                let mut seen_ch = BTreeSet::new();
                for id in channel_ids {
                    if id.trim().is_empty() || !seen_ch.insert(id.as_str()) {
                        return Err(invalid(
                            "invalid or duplicate channel_id in PolicyIoContract",
                        ));
                    }
                }
                command_width = *width;
            }
            let width = term.width(axis_count);
            let offset = step_width;
            step_width = step_width
                .checked_add(width)
                .ok_or_else(|| invalid("observation width overflow"))?;
            terms.push((term.clone(), offset, width));
        }
        let history_steps = self.history_layout.steps();
        let total_width = step_width
            .checked_mul(history_steps)
            .ok_or_else(|| invalid("total observation width overflow"))?;
        self.input.validate(total_width)?;
        self.output.validate(axis_count)?;
        Ok(ResolvedObservationLayout {
            step_width,
            total_width,
            history_steps,
            history_layout: self.history_layout,
            axis_count,
            command_width,
            terms,
        })
    }

    pub fn onnx_observation_names(&self) -> String {
        self.observation_terms
            .iter()
            .map(ObservationTerm::onnx_name)
            .collect::<Vec<_>>()
            .join(",")
    }

    pub fn body_imu_delay_ticks(&self) -> io::Result<Option<u8>> {
        let ang = self.observation_terms.iter().find_map(|t| match t {
            ObservationTerm::BaseAngularVelocity { delay_ticks } => Some(*delay_ticks),
            _ => None,
        });
        let grav = self.observation_terms.iter().find_map(|t| match t {
            ObservationTerm::ProjectedGravity { delay_ticks } => Some(*delay_ticks),
            _ => None,
        });
        match (ang, grav) {
            (Some(a), Some(g)) if a == g => Ok(Some(a)),
            (Some(_), Some(_)) => Err(invalid(
                "ONNX delay_actor_body_one_tick disagrees with mismatched angular_velocity / projected_gravity delays",
            )),
            (Some(d), None) | (None, Some(d)) => Ok(Some(d)),
            (None, None) => Ok(None),
        }
    }

    pub fn joint_velocity_delay_ticks(&self) -> Option<u8> {
        self.observation_terms.iter().find_map(|t| match t {
            ObservationTerm::JointVelocities { delay_ticks } => Some(*delay_ticks),
            _ => None,
        })
    }

    pub fn command_channel_ids(&self) -> Option<&[String]> {
        self.observation_terms.iter().find_map(|t| match t {
            ObservationTerm::Command { channel_ids, .. } => Some(channel_ids.as_slice()),
            _ => None,
        })
    }

    /// Cross-verify declared ONNX metadata against the single-SSOT `PolicyIoContract`.
    pub fn verify_against_onnx(&self, actual: &OnnxInspection<'_>) -> io::Result<()> {
        if &self.input != actual.input || &self.output != actual.output {
            return Err(invalid(
                "ONNX tensor contract differs from PolicyIoContract",
            ));
        }
        if self.onnx_observation_names() != actual.obs_names
            || self.position_joints != actual.pos_joints
            || self.velocity_joints != actual.vel_joints
            || self.action_joints != actual.act_joints
        {
            return Err(invalid(
                "ONNX observation terms or axis orders differ from PolicyIoContract",
            ));
        }
        if let Some(declared) = actual.declared_body_delay {
            let expected = self.body_imu_delay_ticks()?;
            if expected.is_none_or(|d| (d == 1) != declared) {
                return Err(invalid(
                    "ONNX delay_actor_body_one_tick differs from ObservationTerm delay_ticks",
                ));
            }
        }
        if let Some(declared) = actual.declared_vel_delay {
            let expected = self.joint_velocity_delay_ticks();
            if expected.is_none_or(|d| (d == 1) != declared) {
                return Err(invalid(
                    "ONNX delay_joint_velocity_one_tick differs from ObservationTerm delay_ticks",
                ));
            }
        }
        Ok(())
    }
}

pub struct OnnxInspection<'a> {
    pub input: &'a TensorSpec,
    pub output: &'a TensorSpec,
    pub obs_names: &'a str,
    pub pos_joints: &'a [String],
    pub vel_joints: &'a [String],
    pub act_joints: &'a [String],
    pub declared_body_delay: Option<bool>,
    pub declared_vel_delay: Option<bool>,
}

/// Explicit 3D ONNX input tensor specification `[1, history_steps, frame_dim]` for `safety_reflex`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tensor3DSpec {
    pub name: String,
    pub dtype: String,
    pub shape: [usize; 3],
}

impl Tensor3DSpec {
    pub fn validate(&self, expected_steps: usize) -> io::Result<usize> {
        if self.name.trim().is_empty()
            || self.name != self.name.trim()
            || self.dtype != "float32"
            || self.shape[0] != 1
            || expected_steps == 0
            || self.shape[1] != expected_steps
            || self.shape[2] == 0
        {
            return Err(invalid(
                "invalid safety_reflex ONNX 3D input tensor specification",
            ));
        }
        Ok(self.shape[2])
    }
}

/// Formal `safety_reflex` variant of declarative `PolicyIoContract` v2.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SafetyReflexIoContract {
    pub contract_version: u32,
    pub model_version: String,
    pub sha256: String,
    pub protocol: String,
    pub input: Tensor3DSpec,
    pub output: TensorSpec,
    pub history_layout: HistoryLayout,
    pub command_semantics: String,
    pub position_joints: Vec<String>,
    pub velocity_joints: Vec<String>,
    pub action_joints: Vec<String>,
    pub action_history_reset: ActionHistoryReset,
}

impl SafetyReflexIoContract {
    pub fn axis_count(&self) -> usize {
        self.action_joints.len()
    }

    pub fn history_steps(&self) -> usize {
        self.history_layout.steps()
    }

    pub fn frame_dim(&self) -> usize {
        self.input.shape[2]
    }

    /// Parses raw publisher-signed JSON bytes, validates all `safety_reflex` v2 invariants, and
    /// returns `(contract, raw_sha256_hex)`.
    pub fn from_raw_json(raw: &[u8]) -> io::Result<(Self, String)> {
        let contract: Self = serde_json::from_slice(raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        contract.validate()?;
        Ok((contract, PolicyIoContract::digest_raw_hex(raw)))
    }

    pub fn validate(&self) -> io::Result<()> {
        self.resolve_frame_layout().map(|_| ())
    }

    pub fn resolve_frame_layout(&self) -> io::Result<ReflexFrameLayout> {
        const HEADER_ERR: &str = "invalid safety_reflex PolicyIoContract v2 header, protocol, command_semantics, or sha256";
        validate_contract_header(
            self.contract_version,
            &self.model_version,
            &self.sha256,
            true,
            HEADER_ERR,
        )?;
        if self.protocol.trim().is_empty()
            || self.protocol != self.protocol.trim()
            || self.command_semantics != REFLEX_COMMAND_SEMANTICS
        {
            return Err(invalid(HEADER_ERR));
        }
        let HistoryLayout::StepMajor { steps } = self.history_layout else {
            return Err(invalid(
                "safety_reflex PolicyIoContract v2 requires step_major history_layout",
            ));
        };
        let axis_count = self.action_joints.len();
        if axis_count == 0
            || axis_count > MAX_MAILBOX_ACTION_WORDS
            || self.position_joints != self.action_joints
            || self.velocity_joints != self.action_joints
        {
            return Err(invalid(
                "safety_reflex PolicyIoContract v2 joint lists must be non-empty, bounded, and identically ordered",
            ));
        }
        validate_joint_bijection(&self.action_joints, &self.position_joints)?;
        let frame_dim = self.input.validate(steps.get())?;
        self.output.validate(axis_count)?;
        ReflexFrameLayout::from_contract_dims(axis_count, frame_dim)
    }
}

fn validate_joint_bijection(expected: &[String], actual: &[String]) -> io::Result<()> {
    let mut expected_set = BTreeSet::new();
    for name in expected {
        if name.trim().is_empty() || name.contains(',') || !expected_set.insert(name.as_str()) {
            return Err(invalid(
                "duplicate or invalid joint name in PolicyIoContract",
            ));
        }
    }
    let mut actual_set = BTreeSet::new();
    for name in actual {
        if !expected_set.contains(name.as_str()) || !actual_set.insert(name.as_str()) {
            return Err(invalid(
                "joint order in PolicyIoContract is not a bijection",
            ));
        }
    }
    if actual_set.len() != expected_set.len() {
        return Err(invalid("joint order in PolicyIoContract is incomplete"));
    }
    Ok(())
}
