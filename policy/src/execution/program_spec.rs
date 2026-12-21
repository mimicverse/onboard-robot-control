// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pure-data timed policy program specifications (reference-guided command layouts,
//! reference endpoint reset checks, self-contained program validation, and gravity projection).

use crate::{
    admission::SettlingLimits,
    contract::{PolicyIoContract, invalid},
};
use onboard_robot_control_sdk::TimedPolicySchedule;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io, num::NonZeroU32, time::Duration};

/// Semantic field selectable in a reference-guided policy's `command_semantics`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceCommandField {
    Phase,
    TargetPitchRad,
    TargetHeightM,
}

/// Fixed-capacity compiled command layout for a timed reference program (zero-alloc RT).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceCommandLayout {
    fields: [ReferenceCommandField; 3],
    len: usize,
}

impl ReferenceCommandLayout {
    pub const CANONICAL: Self = Self {
        fields: [
            ReferenceCommandField::Phase,
            ReferenceCommandField::TargetPitchRad,
            ReferenceCommandField::TargetHeightM,
        ],
        len: 3,
    };

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[ReferenceCommandField] {
        &self.fields[..self.len]
    }
}

/// Parses and strictly validates reference-program `command_semantics` against the contract's
/// declared `Command` observation width, rejecting unknown/duplicate fields and any
/// width mismatch instead of silently truncating or zero-padding.
pub fn parse_reference_command_layout(
    command_semantics: &str,
    expected_command_width: usize,
) -> io::Result<ReferenceCommandLayout> {
    let mut fields = [ReferenceCommandField::Phase; 3];
    let mut len = 0usize;
    for raw in command_semantics.split(',') {
        let field = match raw.trim() {
            "phase" => ReferenceCommandField::Phase,
            "target_pitch_rad" => ReferenceCommandField::TargetPitchRad,
            "target_height_m" => ReferenceCommandField::TargetHeightM,
            _ => {
                return Err(invalid(
                    "reference program command_semantics contains unsupported field",
                ));
            }
        };
        if fields[..len].contains(&field) || len >= fields.len() {
            return Err(invalid(
                "reference program command_semantics contains duplicate or excess fields",
            ));
        }
        fields[len] = field;
        len += 1;
    }
    if len == 0 || len != expected_command_width {
        return Err(invalid(
            "reference program command_semantics dimension differs from PolicyIoContract Command width",
        ));
    }
    Ok(ReferenceCommandLayout { fields, len })
}

fn strip_contract_version_suffix(contract: &str) -> &str {
    match contract.rsplit_once("_v") {
        Some((prefix, ver))
            if !prefix.is_empty() && !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit()) =>
        {
            prefix
        }
        _ => contract,
    }
}

fn reset_entry_ready(rv: &BTreeMap<String, bool>, endpoint: &str) -> bool {
    rv.get(endpoint) == Some(&true) || rv.get(&format!("{endpoint}_ready")) == Some(&true)
}

/// Verifies `reset_validation` entries cover both declared reference endpoints (explicit pose
/// names, canonical `endpoint_0`/`endpoint_1`, or `<from>_to_<to>` contract endpoints).
pub(super) fn validate_reference_reset_entries(
    rv: &BTreeMap<String, bool>,
    pose_names: [Option<&str>; 2],
    expected_motion_contract: &str,
) -> bool {
    if rv.is_empty()
        || rv.keys().any(|k| k.trim().is_empty() || k != k.trim())
        || !rv.values().all(|&ready| ready)
    {
        return false;
    }
    match pose_names {
        [Some(a), Some(b)] => {
            let (a, b) = (a.trim(), b.trim());
            !a.is_empty()
                && !b.is_empty()
                && a != b
                && reset_entry_ready(rv, a)
                && reset_entry_ready(rv, b)
        }
        [Some(_), None] | [None, Some(_)] => false,
        [None, None] => {
            if reset_entry_ready(rv, "endpoint_0") && reset_entry_ready(rv, "endpoint_1") {
                return true;
            }
            let base = strip_contract_version_suffix(expected_motion_contract.trim());
            matches!(
                base.split_once("_to_"),
                Some((from, to))
                    if !from.is_empty()
                        && !to.is_empty()
                        && from != to
                        && !to.contains("_to_")
                        && reset_entry_ready(rv, from)
                        && reset_entry_ready(rv, to)
            )
        }
    }
}

/// Configuration for a self-contained timed policy (zero-command or normalized-phase).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SelfContainedProgram {
    pub period: Duration,
    pub tracking_angular_speed_rad_per_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_projected_gravity: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_ramp_duration: Option<Duration>,
}

/// Pure-data validated self-contained program parameters, settling limits, and schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValidatedSelfContainedProgram {
    pub program: SelfContainedProgram,
    pub settling: SettlingLimits,
    pub schedule: TimedPolicySchedule,
}

/// Computes canonical body-frame projected gravity `[sin(pitch), 0, -cos(pitch)]`.
#[inline]
pub(crate) fn projected_gravity_from_pitch(pitch_rad: f32) -> [f64; 3] {
    let (sin, cos) = f64::from(pitch_rad).sin_cos();
    [sin, 0.0, -cos]
}

/// Returns `true` when `command_semantics` identifies a self-contained timed policy.
pub fn is_self_contained_command_semantics(command_semantics: &str) -> bool {
    matches!(command_semantics, "zero_command" | "normalized_phase")
}

pub(super) fn bad_grid() -> io::Error {
    invalid("timed program timing does not form a complete finite control grid")
}

pub(super) fn validate_self_contained_params(source: &SelfContainedProgram) -> io::Result<f64> {
    if source.period.is_zero() {
        return Err(invalid(
            "self-contained program requires a positive control period",
        ));
    }
    if let Some(dur) = source.phase_ramp_duration
        && (dur.is_zero() || !dur.as_nanos().is_multiple_of(source.period.as_nanos()))
    {
        return Err(invalid(
            "self-contained program phase_ramp_duration must be a positive exact multiple of the control period",
        ));
    }
    let omega = source.tracking_angular_speed_rad_per_s;
    let omega_sq = omega.powi(2);
    if !omega.is_finite() || omega <= 0.0 || !omega_sq.is_finite() {
        return Err(invalid(
            "self-contained program requires a finite positive tracking angular speed limit",
        ));
    }
    Ok(omega_sq)
}

/// Pure-data validator for self-contained endpoint-hold settling grid and total schedule.
pub fn qualify_self_contained_endpoint_hold(
    period: Duration,
    phase_ramp_duration: Option<Duration>,
    limits: SettlingLimits,
) -> io::Result<(SettlingLimits, TimedPolicySchedule)> {
    if period.is_zero() {
        return Err(invalid(
            "self-contained program requires a positive control period",
        ));
    }
    let qualified = limits.qualify(period, None)?;
    let period_ns = period.as_nanos();
    let ramp = phase_ramp_duration.unwrap_or(Duration::ZERO);
    let timeout_ns = qualified.readiness_timeout.as_nanos();
    let stable_ns = qualified.stable_for.as_nanos();
    if !timeout_ns.is_multiple_of(period_ns) || !stable_ns.is_multiple_of(period_ns) {
        return Err(invalid(
            "Self-contained EndpointHold stable_for and readiness_timeout must be exact multiples of the control period",
        ));
    }
    let timeout_slots = u32::try_from(timeout_ns / period_ns)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(bad_grid)?;
    let tail_slots = u32::try_from(stable_ns / period_ns)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(bad_grid)?;
    if tail_slots > timeout_slots {
        return Err(invalid(
            "EndpointHold stable_for must not exceed readiness_timeout",
        ));
    }
    ramp.checked_add(qualified.readiness_timeout)
        .ok_or_else(bad_grid)?;
    let total_ns = ramp
        .as_nanos()
        .checked_add(timeout_ns)
        .ok_or_else(bad_grid)?;
    let slots = u32::try_from(total_ns / period_ns)
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(bad_grid)?;
    Ok((qualified, TimedPolicySchedule { period, slots }))
}

/// Verifies that a [`SelfContainedProgram`] `phase_ramp_duration` agrees with `contract.command_semantics`.
pub fn validate_self_contained_command_semantics(
    contract: &PolicyIoContract,
    source: &SelfContainedProgram,
) -> io::Result<()> {
    match source.phase_ramp_duration {
        Some(_) if contract.command_semantics == "normalized_phase" => Ok(()),
        Some(_) => Err(invalid(
            "self-contained program with phase_ramp_duration requires command_semantics = \"normalized_phase\"",
        )),
        None if contract.command_semantics == "zero_command" => Ok(()),
        None => Err(invalid(
            "self-contained program without phase_ramp_duration requires command_semantics = \"zero_command\"",
        )),
    }
}

/// Complete pure-data validator for self-contained policies shared by `--check-config` and
/// runtime preloading.
pub fn validate_self_contained_program(
    contract: &PolicyIoContract,
    source: SelfContainedProgram,
    settling: SettlingLimits,
) -> io::Result<ValidatedSelfContainedProgram> {
    validate_self_contained_command_semantics(contract, &source)?;
    let _ = validate_self_contained_params(&source)?;
    let (settling, schedule) =
        qualify_self_contained_endpoint_hold(source.period, source.phase_ramp_duration, settling)?;
    Ok(ValidatedSelfContainedProgram {
        program: source,
        settling,
        schedule,
    })
}
