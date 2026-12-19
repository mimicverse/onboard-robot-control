// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Canonical `robot-core.json` declarative configuration schema (`CoreConfig`,
//! `PolicyConfigEntry`, `TargetDomain`, `KernelTimingConfig`, `DefaultActuationConfig`) and
//! pure-safe OS peer identity resolution (`app_uid`/`app_user`, `hal_uid`/`hal_user`).
//!
//! Strictly gated behind Cargo feature `config-schema` (implied by default `json-rpc`) so
//! `onboard-robot-control-sdk --no-default-features` stays 100% `serde`-free.

use crate::{
    policy_schema::{
        EntryGate, ReferenceProgramLimits, ReferenceTraversal, ReflexSpec, SettlingLimits,
    },
    protocol::validate_finite_interval_f32,
    skill::{AuthorizedStopBehavior, SkillChannelSpec},
};
use onboard_hardware_sdk::hal_rt::{MAX_BODY_JOINTS, VALID_BODY_JOINT_MASK};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::PathBuf,
    time::Duration,
};

/// Default 50 Hz control period (20 ms).
pub const CONTROL_PERIOD_NS: u64 = 20_000_000;
/// Default warmed ORT worker inference budget inside one 50 Hz cycle (15 ms; strictly < 19 ms adopt budget).
pub const DEFAULT_INFERENCE_BUDGET_NS: u64 = 15_000_000;
/// Default HAL adoption window margin inside one 50 Hz cycle (19 ms).
pub const DEFAULT_ADOPT_BUDGET_NS: u64 = 19_000_000;
/// Default maximum per-joint speed (rad/s) accepted as physically settled.
pub const DEFAULT_SETTLE_VELOCITY_RAD_PER_S: f32 = 0.05;
/// Default consecutive fresh monotonic slots required to confirm physical settling.
pub const DEFAULT_SETTLE_CONSECUTIVE_SLOTS: u32 = 3;
/// Default physical settling timeout (ms) when a mode does not specify a tighter contract.
pub const DEFAULT_SETTLE_TIMEOUT_MS: u32 = 1500;

/// Alias for [`ReflexSpec`] clarifying its role inside `robot-core.json` configuration.
pub type SafetyReflexConfig = ReflexSpec;

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Verified 32-byte platform and approval identity digests parsed once from [`CoreConfig`] hex fields.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VerifiedDigests {
    pub topology_sha256: [u8; 32],
    pub calibration_sha256: [u8; 32],
    pub resolved_limits_sha256: [u8; 32],
    pub approval_digest_sha256: [u8; 32],
}

/// Validates that `joint_names` contains `1..=MAX_BODY_JOINTS` non-empty unique names.
pub fn validate_joint_names(joint_names: &[String]) -> io::Result<()> {
    if joint_names.is_empty() || joint_names.len() > MAX_BODY_JOINTS {
        return Err(invalid_data("joint_names must contain 1..=23 entries"));
    }
    let mut seen = BTreeSet::new();
    for name in joint_names {
        if name.trim().is_empty() || !seen.insert(name.as_str()) {
            return Err(invalid_data("joint_names must be non-empty and unique"));
        }
    }
    Ok(())
}

/// Computes the valid body joint bitmask for a topology with `joint_count` body joints,
/// strictly bounded by [`VALID_BODY_JOINT_MASK`].
pub const fn topology_body_mask(joint_count: usize) -> u32 {
    if joint_count >= 32 {
        VALID_BODY_JOINT_MASK
    } else {
        ((1u32 << joint_count) - 1) & VALID_BODY_JOINT_MASK
    }
}

/// Packs verified `f64` physical body joint limits into a fixed-size `Copy` `f32` table for
/// zero-allocation RT enforcement.
pub fn pack_body_limits_f32(
    limits: &[[f64; 2]],
    joint_count: usize,
) -> io::Result<[[f32; 2]; MAX_BODY_JOINTS]> {
    if limits.len() != joint_count || joint_count == 0 || joint_count > MAX_BODY_JOINTS {
        return Err(invalid_data(
            "body_limits_rad count differs from configured joint_names",
        ));
    }
    let mut packed = [[0.0f32; 2]; MAX_BODY_JOINTS];
    for (i, &bounds) in limits.iter().enumerate() {
        let Some(valid_f32) = validate_finite_interval_f32(bounds) else {
            return Err(invalid_data(
                "body_limits_rad must be finite with min_rad < max_rad",
            ));
        };
        packed[i] = valid_f32;
    }
    Ok(packed)
}

/// Resolves an OS username to its numeric UID from POSIX `/etc/passwd`-formatted text,
/// rejecting invalid usernames, malformed UID fields, missing users, and `u32::MAX`.
pub fn resolve_os_user_uid_from_passwd_str(
    passwd_content: &str,
    username: &str,
) -> io::Result<u32> {
    if username.is_empty()
        || username != username.trim()
        || username
            .bytes()
            .any(|b| b == b':' || b == b'\0' || b.is_ascii_whitespace())
    {
        return Err(invalid_data(format!(
            "invalid OS username '{username}' (must be non-empty without whitespace, ':', or NUL)"
        )));
    }
    for line in passwd_content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = trimmed.split(':');
        let Some(name) = fields.next() else {
            continue;
        };
        if name != username {
            continue;
        }
        let _passwd = fields.next();
        let Some(uid_str) = fields.next() else {
            return Err(invalid_data(format!(
                "malformed /etc/passwd entry for user '{username}'"
            )));
        };
        let uid: u32 = uid_str.parse().map_err(|_| {
            invalid_data(format!(
                "malformed numeric UID '{uid_str}' for user '{username}' in /etc/passwd"
            ))
        })?;
        if uid == u32::MAX {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("resolved UID for user '{username}' is forbidden sentinel u32::MAX"),
            ));
        }
        return Ok(uid);
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("OS user '{username}' not found in /etc/passwd"),
    ))
}

/// Resolves an OS username to its numeric UID via `/etc/passwd` (100% safe, zero-unsafe,
/// compatible with `systemd-sysusers` accounts such as `onboard-app` and `onboard-hal`).
pub fn resolve_os_user_uid(username: &str) -> io::Result<u32> {
    if username.is_empty()
        || username != username.trim()
        || username
            .bytes()
            .any(|b| b == b':' || b == b'\0' || b.is_ascii_whitespace())
    {
        return Err(invalid_data(format!(
            "invalid OS username '{username}' (must be non-empty without whitespace, ':', or NUL)"
        )));
    }
    let content = fs::read_to_string("/etc/passwd")?;
    resolve_os_user_uid_from_passwd_str(&content, username)
}

/// Strictly resolves an XOR peer identity pair (`uid` vs `user`):
/// - Rejects both-set (conflict) and neither-set (missing) fail-closed with `InvalidData`.
/// - Rejects `u32::MAX` sentinel UID fail-closed with `PermissionDenied`.
/// - Resolves `user` via `/etc/passwd` when set.
pub fn resolve_peer_uid(
    uid: Option<u32>,
    user: Option<&str>,
    uid_field: &str,
    user_field: &str,
) -> io::Result<u32> {
    match (uid, user) {
        (Some(_), Some(_)) => Err(invalid_data(format!(
            "{uid_field} and {user_field} are mutually exclusive; specify only one"
        ))),
        (None, None) => Err(invalid_data(format!(
            "either {uid_field} or {user_field} must be explicitly specified"
        ))),
        (Some(u32::MAX), None) => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{uid_field} must be an explicit valid UID (u32::MAX is forbidden)"),
        )),
        (Some(raw), None) => Ok(raw),
        (None, Some(name)) => resolve_os_user_uid(name),
    }
}

/// Execution target domain governing fail-closed board motion clearance, `HAL_CAP_SIMULATION`
/// handshake isolation, and `SCHED_FIFO` enforcement.
///
/// Defaults to [`TargetDomain::Board`] so production hardware rejects non-board-cleared policies
/// fail-closed unless [`TargetDomain::Simulation`] is explicitly set.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetDomain {
    #[default]
    Board,
    Simulation,
}

/// Declarative control-loop timing and fallback settling configuration.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct KernelTimingConfig {
    pub period_ns: u64,
    pub inference_budget_ns: u64,
    pub adopt_budget_ns: u64,
    pub settle_velocity_threshold_rad_per_s: f32,
    pub settle_consecutive_slots: u32,
    pub settle_timeout_ms: u32,
}

impl Default for KernelTimingConfig {
    fn default() -> Self {
        Self {
            period_ns: CONTROL_PERIOD_NS,
            inference_budget_ns: DEFAULT_INFERENCE_BUDGET_NS,
            adopt_budget_ns: DEFAULT_ADOPT_BUDGET_NS,
            settle_velocity_threshold_rad_per_s: DEFAULT_SETTLE_VELOCITY_RAD_PER_S,
            settle_consecutive_slots: DEFAULT_SETTLE_CONSECUTIVE_SLOTS,
            settle_timeout_ms: DEFAULT_SETTLE_TIMEOUT_MS,
        }
    }
}

impl KernelTimingConfig {
    pub fn validate(&self) -> io::Result<()> {
        if self.period_ns == 0 {
            return Err(invalid_data("timing.period_ns must be positive"));
        }
        if self.adopt_budget_ns == 0 || self.adopt_budget_ns > self.period_ns {
            return Err(invalid_data(
                "timing.adopt_budget_ns must lie in (0, period_ns]",
            ));
        }
        if self.inference_budget_ns == 0 || self.inference_budget_ns >= self.adopt_budget_ns {
            return Err(invalid_data(
                "timing.inference_budget_ns must satisfy 0 < inference_budget_ns < adopt_budget_ns <= period_ns",
            ));
        }
        if !self.settle_velocity_threshold_rad_per_s.is_finite()
            || self.settle_velocity_threshold_rad_per_s <= 0.0
            || self.settle_consecutive_slots == 0
            || self.settle_timeout_ms == 0
        {
            return Err(invalid_data("timing settling defaults must be positive"));
        }
        Ok(())
    }

    pub const fn period(&self) -> Duration {
        Duration::from_nanos(self.period_ns)
    }
}

/// Top-level `robot-core` configuration file (`v0.6.0`).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CoreConfig {
    pub schema_version: u32,
    pub hal_rt_socket: PathBuf,
    pub control_socket: PathBuf,
    pub active_release_path: PathBuf,
    /// Explicit numeric `robot-app` `SO_PEERCRED` UID authorized on `control_socket`
    /// (mutually exclusive with `app_user`; must not be `u32::MAX`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_uid: Option<u32>,
    /// Explicit `robot-app` OS username resolved via `/etc/passwd` (mutually exclusive with
    /// `app_uid`, e.g. `"onboard-app"` provisioned by `systemd-sysusers`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_user: Option<String>,
    /// Explicit numeric HAL daemon `SO_PEERCRED` UID verified on `hal_rt_socket` connect
    /// (mutually exclusive with `hal_user`; must not be `u32::MAX`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hal_uid: Option<u32>,
    /// Explicit HAL daemon OS username resolved via `/etc/passwd` (mutually exclusive with
    /// `hal_uid`, e.g. `"onboard-hal"` provisioned by `systemd-sysusers`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hal_user: Option<String>,
    /// Execution target domain governing fail-closed policy qualification gates.
    #[serde(default)]
    pub target_domain: TargetDomain,
    /// Enables 3-axis gimbal capability negotiation during `hal_rt` `Hello`.
    #[serde(default)]
    pub enable_gimbal: bool,
    /// Explicitly requires Linux `SCHED_FIFO` attainment on `rt-50hz` (and `ort-worker` when
    /// preloaded policies exist) even in [`TargetDomain::Simulation`]. Always
    /// enforced on [`TargetDomain::Board`].
    #[serde(default)]
    pub require_rt_scheduling: bool,
    /// Control-loop timing and default settling parameters.
    #[serde(default)]
    pub timing: KernelTimingConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ort_library_path: Option<PathBuf>,
    /// Authoritative topology JSON binding `joint_names` order to `topology_sha256`.
    pub topology_path: PathBuf,
    /// Authoritative physical joint limits JSON binding per-joint `[min_rad, max_rad]`
    /// to `resolved_limits_sha256` (e.g. `/etc/onboard/limits.json` on real boards).
    /// When omitted, per-joint limits are read from `topology_path` (e.g. simulation
    /// `resolved-topology.json`). Startup fails closed unless effective body joint limits
    /// are supplied by `resolved_limits_path`, `topology_path`, or their intersection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_limits_path: Option<PathBuf>,
    pub joint_names: Vec<String>,
    pub topology_sha256: String,
    pub calibration_sha256: String,
    pub resolved_limits_sha256: String,
    /// Approved catalog approval digest pinned against `ActiveRelease.approval_digest`.
    pub approval_digest_sha256: String,
    /// Explicit board-trial approval override flag cryptographically bound into `approval_digest`.
    pub trial_override: bool,
    #[serde(default)]
    pub policies: Vec<PolicyConfigEntry>,
}

impl CoreConfig {
    /// Returns `true` when Linux `SCHED_FIFO` attainment is mandatory.
    pub const fn enforces_rt_scheduling(&self) -> bool {
        matches!(self.target_domain, TargetDomain::Board) || self.require_rt_scheduling
    }

    /// Resolves the authorized `robot-app` peer UID from `app_uid` XOR `app_user`.
    pub fn resolve_app_uid(&self) -> io::Result<u32> {
        resolve_peer_uid(
            self.app_uid,
            self.app_user.as_deref(),
            "app_uid",
            "app_user",
        )
    }

    /// Resolves the authorized HAL daemon peer UID from `hal_uid` XOR `hal_user`.
    pub fn resolve_hal_uid(&self) -> io::Result<u32> {
        resolve_peer_uid(
            self.hal_uid,
            self.hal_user.as_deref(),
            "hal_uid",
            "hal_user",
        )
    }

    /// Resolves both `(app_uid, hal_uid)` fail-closed.
    pub fn resolve_peer_uids(&self) -> io::Result<(u32, u32)> {
        Ok((self.resolve_app_uid()?, self.resolve_hal_uid()?))
    }
}

/// Optional per-policy default actuation mask and PD gain scales.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DefaultActuationConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_mask: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kp_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kd_scale: Option<f32>,
}

impl DefaultActuationConfig {
    /// Validates default actuation fields against `allowed_mask` derived from the active
    /// topology and policy axis count.
    pub fn validate_for_topology(&self, allowed_mask: u32) -> io::Result<()> {
        let effective_bound = allowed_mask & VALID_BODY_JOINT_MASK;
        if let Some(mask) = self.active_mask
            && (mask == 0 || (mask & !effective_bound) != 0)
        {
            return Err(invalid_data(
                "default_actuation.active_mask invalid or exceeds topology body joint mask",
            ));
        }
        if let Some(kp) = self.kp_scale
            && (!kp.is_finite() || kp < 0.0)
        {
            return Err(invalid_data(
                "default_actuation.kp_scale must be finite and non-negative",
            ));
        }
        if let Some(kd) = self.kd_scale
            && (!kd.is_finite() || kd < 0.0)
        {
            return Err(invalid_data(
                "default_actuation.kd_scale must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// One approved policy entry validated during `--check-config` and preloaded & warmed off-RT.
///
/// Every motion-contract parameter (channel bounds, stop behavior, entry gate, reference limits,
/// traversal, settling limits, and named joint mapping) MUST be declared explicitly — zero
/// skill-name heuristics or positional fallbacks exist.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyConfigEntry {
    pub policy_id: String,
    pub model_path: PathBuf,
    pub contract_path: PathBuf,
    /// Approved entry digest pinned into `StartPolicy` admission checks.
    pub entry_digest_sha256: String,
    /// Raw-byte SHA-256 of `model_path`.
    pub model_sha256: String,
    /// Raw-byte SHA-256 of `contract_path`.
    pub contract_sha256: String,
    /// Raw-byte SHA-256 of `reference_path` (required whenever `reference_path` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_sha256: Option<String>,
    /// Explicit board-motion clearance (`true` required under [`TargetDomain::Board`];
    /// defaults to `false` fail-closed).
    #[serde(default)]
    pub board_motion_allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_contract: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traversal: Option<ReferenceTraversal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_limits: Option<ReferenceProgramLimits>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_ramp_duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracking_angular_speed_rad_per_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<Vec<SkillChannelSpec>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_behavior: Option<AuthorizedStopBehavior>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_gate: Option<EntryGate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settling: Option<SettlingLimits>,
    /// Optional explicit `model_joint -> body_joint` map; when omitted, exact 1:1 joint name
    /// equality with `CoreConfig.joint_names` is required (zero positional fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_mapping: Option<BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_actuation: Option<DefaultActuationConfig>,
    /// Optional declarative safety-reflex specification (`ExecutionModel::SafetyReflex`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_reflex: Option<SafetyReflexConfig>,
}

const APPROVAL_V1_TAG_VERIFIED: &[u8] = b"onboard-approval-v1-verified\0";
const APPROVAL_V1_TAG_BOARD_TRIAL: &[u8] = b"onboard-approval-v1-board-trial\0";

#[derive(Serialize)]
struct CanonicalApprovalPolicy<'a> {
    policy_id: &'a str,
    entry_digest_sha256: &'a str,
    model_sha256: &'a str,
    contract_sha256: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_sha256: Option<&'a str>,
    board_motion_allowed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    motion_contract: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    traversal: Option<&'a ReferenceTraversal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_limits: Option<&'a ReferenceProgramLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase_ramp_duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tracking_angular_speed_rad_per_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    channels: Option<&'a [SkillChannelSpec]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_behavior: Option<&'a AuthorizedStopBehavior>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry_gate: Option<&'a EntryGate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    settling: Option<&'a SettlingLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    joint_mapping: Option<&'a BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default_actuation: Option<&'a DefaultActuationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    safety_reflex: Option<&'a SafetyReflexConfig>,
}

/// Computes the canonical v1 SHA-256 approval digest cryptographically binding
/// `(platform_digest, catalog_digest, timing, trial_override)` and every behavioral and digest
/// field across all configured [`PolicyConfigEntry`] items (sorted deterministically by
/// `policy_id`).
///
/// Filesystem location paths (`model_path`, `contract_path`, `reference_path`) are intentionally
/// excluded because their exact bytes are already pinned via `model_sha256`, `contract_sha256`,
/// and `reference_sha256`.
pub fn compute_approval_digest_v1(
    platform_digest: &[u8; 32],
    catalog_digest: &[u8; 32],
    timing: &KernelTimingConfig,
    policies: &[PolicyConfigEntry],
    trial_override: bool,
) -> io::Result<[u8; 32]> {
    timing.validate()?;
    let mut sorted: Vec<&PolicyConfigEntry> = policies.iter().collect();
    sorted.sort_by(|a, b| a.policy_id.cmp(&b.policy_id));
    for pair in sorted.windows(2) {
        if pair[0].policy_id == pair[1].policy_id {
            return Err(invalid_data(format!(
                "duplicate policy_id '{}' in approval digest computation",
                pair[0].policy_id
            )));
        }
    }

    let mut hasher = Sha256::new();
    hasher.update(if trial_override {
        APPROVAL_V1_TAG_BOARD_TRIAL
    } else {
        APPROVAL_V1_TAG_VERIFIED
    });
    hasher.update(platform_digest);
    hasher.update(catalog_digest);
    // Exhaustive destructuring guarantees any new `KernelTimingConfig` field fails to compile
    // until explicitly bound into the approval digest.
    let KernelTimingConfig {
        period_ns,
        inference_budget_ns,
        adopt_budget_ns,
        settle_velocity_threshold_rad_per_s,
        settle_consecutive_slots,
        settle_timeout_ms,
    } = *timing;
    hasher.update(period_ns.to_le_bytes());
    hasher.update(inference_budget_ns.to_le_bytes());
    hasher.update(adopt_budget_ns.to_le_bytes());
    hasher.update(settle_velocity_threshold_rad_per_s.to_bits().to_le_bytes());
    hasher.update(settle_consecutive_slots.to_le_bytes());
    hasher.update(settle_timeout_ms.to_le_bytes());
    let count =
        u32::try_from(sorted.len()).map_err(|_| invalid_data("policy count exceeds u32::MAX"))?;
    hasher.update(count.to_le_bytes());

    for entry in sorted {
        // Exhaustive destructuring guarantees any new `PolicyConfigEntry` field fails to compile
        // until explicitly bound into the approval digest.
        let PolicyConfigEntry {
            policy_id,
            model_path: _,
            contract_path: _,
            entry_digest_sha256,
            model_sha256,
            contract_sha256,
            reference_sha256,
            board_motion_allowed,
            reference_path: _,
            motion_contract,
            traversal,
            reference_limits,
            phase_ramp_duration_ms,
            tracking_angular_speed_rad_per_s,
            channels,
            stop_behavior,
            entry_gate,
            settling,
            joint_mapping,
            default_actuation,
            safety_reflex,
        } = entry;
        let canonical = CanonicalApprovalPolicy {
            policy_id: policy_id.as_str(),
            entry_digest_sha256: entry_digest_sha256.as_str(),
            model_sha256: model_sha256.as_str(),
            contract_sha256: contract_sha256.as_str(),
            reference_sha256: reference_sha256.as_deref(),
            board_motion_allowed: *board_motion_allowed,
            motion_contract: motion_contract.as_deref(),
            traversal: traversal.as_ref(),
            reference_limits: reference_limits.as_ref(),
            phase_ramp_duration_ms: *phase_ramp_duration_ms,
            tracking_angular_speed_rad_per_s: *tracking_angular_speed_rad_per_s,
            channels: channels.as_deref(),
            stop_behavior: stop_behavior.as_ref(),
            entry_gate: entry_gate.as_ref(),
            settling: settling.as_ref(),
            joint_mapping: joint_mapping.as_ref(),
            default_actuation: default_actuation.as_ref(),
            safety_reflex: safety_reflex.as_ref(),
        };
        let bytes = serde_json::to_vec(&canonical).map_err(|e| {
            invalid_data(format!(
                "failed to serialize canonical approval entry '{policy_id}': {e}"
            ))
        })?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }

    Ok(hasher.finalize().into())
}

/// Structured offline validation report printed by `robot-core --check-config`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CheckConfigReport {
    pub ok: bool,
    pub schema_version: u32,
    pub target_domain: TargetDomain,
    pub active_release_revision: u64,
    pub approval_digest_hex: String,
    pub catalog_generation: u64,
    pub policies_combination_sha256: String,
    pub joint_count: usize,
    pub validated_policies: Vec<ValidatedPolicySummary>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ValidatedPolicySummary {
    pub policy_id: String,
    pub model_sha256: String,
    pub contract_sha256: String,
    pub axis_count: usize,
}
