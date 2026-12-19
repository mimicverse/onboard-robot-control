// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Data-driven timed and reference-guided policy program specifications, reference-bank
//! deserialization (`target_home` canonical with read-only `quadrupedal_home` alias and
//! dual-key rejection), and runtime trajectory/tracking evaluation.

pub use super::program_spec::{
    ReferenceCommandField, ReferenceCommandLayout, SelfContainedProgram,
    ValidatedSelfContainedProgram, is_self_contained_command_semantics,
    parse_reference_command_layout, qualify_self_contained_endpoint_hold,
    validate_self_contained_command_semantics, validate_self_contained_program,
};
use super::program_spec::{
    bad_grid, projected_gravity_from_pitch, validate_reference_reset_entries,
    validate_self_contained_params,
};
use crate::{
    admission::{Axis, QualifiedEntryGate, SettlingLimits, normalize_gravity},
    contract::{
        Metadata, gravity_aligned, invalid, parse_csv_f64, squared_norm, verify_raw_sha256_hex,
    },
};
use onboard_robot_control_sdk::{BodyObservation, PolicyStepError, TimedPolicySchedule};
pub use onboard_robot_control_sdk::{ReferenceProgramLimits, ReferenceTraversal};
use serde::Deserialize;
use std::{
    collections::BTreeMap, f64::consts::PI, fs, io, num::NonZeroU32, path::Path, time::Duration,
};

/// Maximum allowed angular divergence (degrees) between configured `target_projected_gravity`
/// and ONNX `default_root_quat` projected gravity for self-contained programs.
const MODEL_GRAVITY_PARITY_MAX_DEG: f64 = 1.0;

/// Data-driven reference program binding checked against the ONNX model's `motion_contract`.
pub struct ReferenceProgramSource<'a> {
    pub reference: &'a Path,
    pub expected_motion_contract: &'a str,
    pub traversal: ReferenceTraversal,
    pub limits: ReferenceProgramLimits,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceBank {
    schema_version: u32,
    reference_kind: String,
    physics_timestep_s: f64,
    execution_timing: Timing,
    teacher_validation: Teacher,
    reset_validation: BTreeMap<String, bool>,
    poses: [Pose; 2],
    body_reference: Vec<Point>,
    #[serde(alias = "quadrupedal_home")]
    target_home: TargetHome,
}

#[derive(Deserialize)]
struct Teacher {
    accepted: bool,
    execution_timing: Timing,
}

#[derive(Deserialize)]
struct TargetHome {
    joint_positions: BTreeMap<String, f64>,
    hold_joint_targets: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct Pose {
    #[serde(default)]
    name: Option<String>,
    #[serde(flatten)]
    body: Point,
    joint_positions: BTreeMap<String, f64>,
    reset_joint_targets: BTreeMap<String, f64>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Point {
    phase: f32,
    pitch_rad: f32,
    target_height_m: f32,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Timing {
    settle_s: f64,
    duration_s: f64,
    tail_s: f64,
    completion_deadline_s: f64,
}

/// Validates raw `transition-reference.json` schema (enforcing canonical `target_home` key,
/// `quadrupedal_home` read-only alias, strict unknown-field and dual-key rejection).
pub fn validate_reference_bank_json(raw: &str) -> io::Result<()> {
    let bank: ReferenceBank =
        serde_json::from_str(raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if bank.target_home.joint_positions.is_empty() || bank.target_home.hold_joint_targets.is_empty()
    {
        return Err(invalid("reference bank target_home must be non-empty"));
    }
    Ok(())
}

#[derive(Clone, Debug)]
enum ReferenceCurve {
    ForwardTrajectory(Vec<Point>),
    ReverseEndpoints { start: Point, end: Point },
}

impl ReferenceCurve {
    fn is_reverse(&self) -> bool {
        matches!(self, Self::ReverseEndpoints { .. })
    }

    fn sample(&self, phase: f32) -> Point {
        match self {
            Self::ForwardTrajectory(points) => {
                let last = points.len() - 1;
                let coordinate = phase * last as f32;
                let index = (coordinate as usize).min(last - 1);
                let alpha = coordinate - index as f32;
                let a = points[index];
                let b = points[index + 1];
                Point {
                    phase,
                    pitch_rad: a.pitch_rad + alpha * (b.pitch_rad - a.pitch_rad),
                    target_height_m: a.target_height_m
                        + alpha * (b.target_height_m - a.target_height_m),
                }
            }
            Self::ReverseEndpoints { start, end } => Point {
                phase,
                pitch_rad: start.pitch_rad + phase * (end.pitch_rad - start.pitch_rad),
                target_height_m: start.target_height_m
                    + phase * (end.target_height_m - start.target_height_m),
            },
        }
    }
}

pub(crate) enum ProgramMotion {
    Reference(ReferenceMotion),
    SelfContained(SelfContainedMotion),
}

pub(crate) struct ReferenceMotion {
    pub schedule: TimedPolicySchedule,
    pub tail: Duration,
    pub endpoint: Duration,
    command_layout: ReferenceCommandLayout,
    curve: ReferenceCurve,
    settle_s: f32,
    duration_s: f32,
    pub entry_joint_error_rad: f64,
    pub entry_gravity_error_rad: f64,
    pub entry_angular_speed_rad_per_s: f64,
    tracking_cos: f64,
    tracking_omega_squared: f64,
}

pub(crate) struct SelfContainedMotion {
    pub period: Duration,
    pub schedule: Option<TimedPolicySchedule>,
    pub tail: Duration,
    pub target_gravity: [f64; 3],
    pub phase_ramp_duration: Option<Duration>,
    command_width: usize,
    tracking_omega_squared: f64,
}

pub(crate) struct ReferenceMaterial {
    pub motion: ReferenceMotion,
    entry: BTreeMap<String, f64>,
    handoff_target: BTreeMap<String, f64>,
    reset_targets: BTreeMap<String, f64>,
    home: BTreeMap<String, f64>,
    offset: BTreeMap<String, f64>,
}

impl ReferenceMaterial {
    pub fn load(
        metadata: &Metadata,
        source: ReferenceProgramSource<'_>,
        command_layout: ReferenceCommandLayout,
    ) -> io::Result<Self> {
        let reference = fs::read(source.reference)?;
        Self::load_from_bytes(metadata, source, command_layout, &reference)
    }

    pub fn load_from_bytes(
        metadata: &Metadata,
        source: ReferenceProgramSource<'_>,
        command_layout: ReferenceCommandLayout,
        reference_bytes: &[u8],
    ) -> io::Result<Self> {
        let bank = verify_and_parse_reference_bank(metadata, &source, reference_bytes)?;
        let timing = resolve_reference_timing(metadata, &bank, source.traversal)?;
        let endpoints = build_reference_endpoints(
            source.traversal,
            bank.poses,
            bank.body_reference,
            bank.target_home.hold_joint_targets,
        )?;
        let (tracking_cos, tracking_omega_squared) = validate_reference_limits(source.limits)?;
        Ok(Self {
            motion: ReferenceMotion {
                schedule: timing.schedule,
                tail: timing.tail,
                endpoint: timing.endpoint,
                command_layout,
                curve: endpoints.curve,
                settle_s: timing.settle.as_secs_f32(),
                duration_s: timing.movement.as_secs_f32(),
                entry_joint_error_rad: source.limits.entry_joint_error_rad,
                entry_gravity_error_rad: source.limits.entry_gravity_error_rad,
                entry_angular_speed_rad_per_s: source.limits.entry_angular_speed_rad_per_s,
                tracking_cos,
                tracking_omega_squared,
            },
            entry: endpoints.entry,
            handoff_target: endpoints.handoff_target,
            reset_targets: endpoints.reset_targets,
            home: bank.target_home.joint_positions,
            offset: endpoints.offset,
        })
    }

    pub fn bind(
        &self,
        model_joints: &[String],
        axes: &mut [Axis],
    ) -> io::Result<QualifiedEntryGate> {
        let count = axes.len();
        if model_joints.len() != count {
            return Err(invalid(
                "reference program joint count differs from the model",
            ));
        }
        self.validate_joints(model_joints)?;
        let mut entry_positions = vec![0.0; count];
        let mut reset_targets = vec![0.0; count];
        for axis in axes.iter_mut() {
            let joint = &model_joints[axis.action];
            let stable = |actual: f32, expected: Option<&f64>| {
                expected.is_some_and(|expected| (f64::from(actual) - expected).abs() <= 1e-6)
            };
            if !stable(axis.home, self.home.get(joint))
                || !stable(axis.offset, self.offset.get(joint))
            {
                return Err(invalid(
                    "reference program actor HOME or offset differs from reference bank",
                ));
            }
            axis.handoff_target = self.handoff_target.get(joint).copied();
            reset_targets[axis.hal_index] = self.reset_targets[joint];
            entry_positions[axis.hal_index] = self.entry[joint];
        }
        let start_pitch = self.motion.sample(Duration::ZERO).pitch_rad;
        QualifiedEntryGate::from_single(
            projected_gravity_from_pitch(start_pitch),
            entry_positions,
            Some(reset_targets),
            self.motion.entry_joint_error_rad,
            self.motion.entry_gravity_error_rad,
            Some(self.motion.entry_angular_speed_rad_per_s),
        )
    }

    /// ORT-free completeness check shared by `--check-config` and [`Self::bind`].
    pub(crate) fn validate_joints(&self, action_joints: &[String]) -> io::Result<()> {
        let maps = [
            &self.entry,
            &self.handoff_target,
            &self.reset_targets,
            &self.home,
            &self.offset,
        ];
        if maps.iter().any(|m| m.len() != action_joints.len()) {
            return Err(invalid(
                "reference program joint count differs from the model",
            ));
        }
        for joint in action_joints {
            if maps
                .iter()
                .any(|m| !m.get(joint).is_some_and(|v| v.is_finite()))
            {
                return Err(invalid(
                    "reference program missing finite joint entry in reference bank",
                ));
            }
        }
        Ok(())
    }
}

impl ReferenceMotion {
    pub fn is_reverse(&self) -> bool {
        self.curve.is_reverse()
    }

    fn sample(&self, elapsed: Duration) -> Point {
        let progress = ((elapsed.as_secs_f32() - self.settle_s) / self.duration_s).clamp(0.0, 1.0);
        let phase = if self.is_reverse() {
            1.0 - progress
        } else {
            progress
        };
        self.curve.sample(phase)
    }

    /// Writes the contract-ordered reference command into `out`, enforcing exact dimension parity
    /// (`out.len() == command_layout.len()`) and returning reference pitch for gravity tracking.
    pub fn write_command_rt(
        &self,
        elapsed: Duration,
        out: &mut [f64],
    ) -> Result<f32, PolicyStepError> {
        if out.len() != self.command_layout.len() {
            return Err(PolicyStepError::InvalidCommandInput);
        }
        let sample = self.sample(elapsed);
        for (dst, &field) in out.iter_mut().zip(self.command_layout.as_slice()) {
            *dst = f64::from(match field {
                ReferenceCommandField::Phase => sample.phase,
                ReferenceCommandField::TargetPitchRad => sample.pitch_rad,
                ReferenceCommandField::TargetHeightM => sample.target_height_m,
            });
        }
        Ok(sample.pitch_rad)
    }

    pub fn end(&self) -> Duration {
        self.schedule.period * self.schedule.slots.get()
    }
}

impl ProgramMotion {
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn synthetic_reference_for_test(
        period: Duration,
        slots: NonZeroU32,
        tracking_gravity_error_rad: f64,
        tracking_angular_speed_rad_per_s: f64,
    ) -> Self {
        let total = period * slots.get();
        let tail = period * 2;
        let endpoint = total.saturating_sub(tail);
        Self::Reference(ReferenceMotion {
            schedule: TimedPolicySchedule { period, slots },
            tail,
            endpoint,
            command_layout: ReferenceCommandLayout::CANONICAL,
            curve: ReferenceCurve::ReverseEndpoints {
                start: Point {
                    phase: 0.0,
                    pitch_rad: 0.0,
                    target_height_m: 0.5,
                },
                end: Point {
                    phase: 1.0,
                    pitch_rad: 0.0,
                    target_height_m: 0.5,
                },
            },
            settle_s: 0.0,
            duration_s: endpoint.as_secs_f32().max(0.02),
            entry_joint_error_rad: 0.5,
            entry_gravity_error_rad: 0.25,
            entry_angular_speed_rad_per_s: 1.0,
            tracking_cos: tracking_gravity_error_rad.cos(),
            tracking_omega_squared: tracking_angular_speed_rad_per_s.powi(2),
        })
    }

    pub fn self_contained(
        source: SelfContainedProgram,
        model_gravity: Option<[f64; 3]>,
        command_width: usize,
    ) -> io::Result<Self> {
        let tracking_omega_squared = validate_self_contained_params(&source)?;
        if source.phase_ramp_duration.is_some() && command_width == 0 {
            return Err(invalid(
                "normalized_phase self-contained program requires Command observation width >= 1",
            ));
        }
        let target_gravity = match (source.target_projected_gravity, model_gravity) {
            (Some(configured), Some(model)) => {
                let g = normalize_gravity(configured)?;
                let m = normalize_gravity(model)?;
                let dot = g[0] * m[0] + g[1] * m[1] + g[2] * m[2];
                if dot < MODEL_GRAVITY_PARITY_MAX_DEG.to_radians().cos() {
                    return Err(invalid(
                        "self-contained target_projected_gravity differs from ONNX default_root_quat",
                    ));
                }
                g
            }
            (Some(configured), None) => normalize_gravity(configured)?,
            (None, Some(model)) => normalize_gravity(model)?,
            (None, None) => {
                return Err(invalid(
                    "self-contained program requires target_projected_gravity or ONNX default_root_quat",
                ));
            }
        };
        Ok(Self::SelfContained(SelfContainedMotion {
            period: source.period,
            schedule: None,
            tail: Duration::ZERO,
            target_gravity,
            phase_ramp_duration: source.phase_ramp_duration,
            command_width,
            tracking_omega_squared,
        }))
    }

    pub fn configure_endpoint_hold(
        &mut self,
        limits: SettlingLimits,
    ) -> io::Result<SettlingLimits> {
        match self {
            Self::Reference(traj) => limits.qualify(traj.schedule.period, Some(traj.tail)),
            Self::SelfContained(motion) => {
                let (qualified, schedule) = qualify_self_contained_endpoint_hold(
                    motion.period,
                    motion.phase_ramp_duration,
                    limits,
                )?;
                motion.schedule = Some(schedule);
                motion.tail = qualified.stable_for;
                Ok(qualified)
            }
        }
    }

    pub fn schedule(&self) -> Option<TimedPolicySchedule> {
        match self {
            Self::Reference(traj) => Some(traj.schedule),
            Self::SelfContained(motion) => motion.schedule,
        }
    }

    pub fn endpoint_time(&self) -> Duration {
        match self {
            Self::Reference(traj) => traj.endpoint,
            Self::SelfContained(motion) => motion.phase_ramp_duration.unwrap_or(Duration::ZERO),
        }
    }

    pub fn settle_after(&self) -> Duration {
        match self {
            Self::Reference(traj) => traj.end(),
            Self::SelfContained(motion) => motion.phase_ramp_duration.unwrap_or(Duration::ZERO),
        }
    }

    pub fn is_reverse_reference(&self) -> bool {
        matches!(self, Self::Reference(traj) if traj.is_reverse())
    }

    pub fn endpoint_gravity(&self) -> [f64; 3] {
        match self {
            Self::Reference(traj) => {
                projected_gravity_from_pitch(traj.sample(traj.end()).pitch_rad)
            }
            Self::SelfContained(motion) => motion.target_gravity,
        }
    }

    /// Writes the timed program command into `out` enforcing strict contract width parity,
    /// returning reference pitch (rad) for gravity tracking.
    pub fn write_command_rt(
        &self,
        elapsed: Duration,
        out: &mut [f64],
    ) -> Result<f32, PolicyStepError> {
        match self {
            Self::Reference(traj) => traj.write_command_rt(elapsed, out),
            Self::SelfContained(motion) => {
                if out.len() != motion.command_width {
                    return Err(PolicyStepError::InvalidCommandInput);
                }
                out.fill(0.0);
                if let Some(dur) = motion.phase_ramp_duration {
                    if out.is_empty() {
                        return Err(PolicyStepError::InvalidCommandInput);
                    }
                    out[0] = (elapsed.as_secs_f64() / dur.as_secs_f64()).clamp(0.0, 1.0);
                }
                Ok(0.0)
            }
        }
    }

    /// Single-pass zero-allocation RT tracking guard checking angular speed and reference gravity
    /// alignment via shared [`squared_norm`] and [`projected_gravity_from_pitch`].
    #[inline]
    pub fn check_tracking_rt(
        &self,
        body: BodyObservation,
        command_pitch: f32,
    ) -> Result<(), PolicyStepError> {
        let limit = match self {
            Self::Reference(traj) => traj.tracking_omega_squared,
            Self::SelfContained(motion) => motion.tracking_omega_squared,
        };
        let omega_squared = squared_norm(body.angular_velocity_rad_per_s);
        if !omega_squared.is_finite() || omega_squared > limit {
            return Err(PolicyStepError::TrackingAngularVelocityExceeded);
        }
        if let Self::Reference(traj) = self
            && !gravity_aligned(
                body.projected_gravity,
                projected_gravity_from_pitch(command_pitch),
                traj.tracking_cos,
            )
        {
            return Err(PolicyStepError::TrackingOutsideWindow);
        }
        Ok(())
    }
}

fn point_valid(point: Point) -> bool {
    point.phase.is_finite()
        && point.pitch_rad.is_finite()
        && point.target_height_m.is_finite()
        && point.target_height_m > 0.0
}

struct ResolvedReferenceTiming {
    schedule: TimedPolicySchedule,
    settle: Duration,
    movement: Duration,
    tail: Duration,
    endpoint: Duration,
}

struct BuiltReferenceEndpoints {
    curve: ReferenceCurve,
    reset_targets: BTreeMap<String, f64>,
    entry: BTreeMap<String, f64>,
    handoff_target: BTreeMap<String, f64>,
    offset: BTreeMap<String, f64>,
}

fn reference_endpoints_ready(bank: &ReferenceBank, expected_motion_contract: &str) -> bool {
    validate_reference_reset_entries(
        &bank.reset_validation,
        [bank.poses[0].name.as_deref(), bank.poses[1].name.as_deref()],
        expected_motion_contract,
    )
}

/// Validates `reset_validation` entries in a raw reference-bank JSON against declared endpoint
/// pose names, canonical `endpoint_0`/`endpoint_1`, or `expected_motion_contract` endpoints.
pub fn validate_reference_bank_reset_validation(
    raw: &str,
    expected_motion_contract: &str,
) -> io::Result<()> {
    let bank: ReferenceBank =
        serde_json::from_str(raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if !reference_endpoints_ready(&bank, expected_motion_contract) {
        return Err(invalid(
            "reference bank reset_validation does not cover declared reference endpoints",
        ));
    }
    Ok(())
}

fn verify_and_parse_reference_bank(
    metadata: &Metadata,
    source: &ReferenceProgramSource<'_>,
    reference: &[u8],
) -> io::Result<ReferenceBank> {
    if source.expected_motion_contract.trim().is_empty() {
        return Err(invalid("expected_motion_contract must not be empty"));
    }
    if metadata.get("motion_contract")? != source.expected_motion_contract {
        return Err(invalid(
            "reference program motion_contract differs from the assembled mode",
        ));
    }
    verify_raw_sha256_hex(
        reference,
        metadata.get("transition_reference_sha256")?,
        io::ErrorKind::InvalidData,
        "reference program",
    )?;
    let bank: ReferenceBank = serde_json::from_slice(reference)?;
    if bank.schema_version != 2
        || bank.reference_kind != "posture_endpoints"
        || !reference_endpoints_ready(&bank, source.expected_motion_contract)
        || !bank.teacher_validation.accepted
        || bank.execution_timing != bank.teacher_validation.execution_timing
    {
        return Err(invalid(
            "reference program requires qualified endpoints and an accepted reference bank",
        ));
    }
    Ok(bank)
}

fn resolve_reference_timing(
    metadata: &Metadata,
    bank: &ReferenceBank,
    traversal: ReferenceTraversal,
) -> io::Result<ResolvedReferenceTiming> {
    let timing: Timing = serde_json::from_str(metadata.get("transition_timing")?)?;
    if traversal == ReferenceTraversal::ForwardTrajectory && bank.execution_timing != timing {
        return Err(invalid(
            "forward reference timing differs from the qualified reference",
        ));
    }
    let period = positive_duration(number(metadata, "policy_dt")?)?;
    let physics = positive_duration(number(metadata, "physics_dt")?)?;
    let settle = positive_duration(timing.settle_s)?;
    let movement = positive_duration(timing.duration_s)?;
    let tail = positive_duration(timing.tail_s)?;
    let onset_deadline = positive_duration(timing.completion_deadline_s)?;
    let endpoint = settle.checked_add(movement).ok_or_else(bad_grid)?;
    let total = endpoint.checked_add(tail).ok_or_else(bad_grid)?;
    if physics != positive_duration(bank.physics_timestep_s)?
        || period <= physics
        || !period.as_nanos().is_multiple_of(physics.as_nanos())
        || !total.as_nanos().is_multiple_of(period.as_nanos())
        || onset_deadline <= endpoint
        || onset_deadline > total
    {
        return Err(bad_grid());
    }
    let slots = u32::try_from(total.as_nanos() / period.as_nanos())
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(bad_grid)?;
    Ok(ResolvedReferenceTiming {
        schedule: TimedPolicySchedule { period, slots },
        settle,
        movement,
        tail,
        endpoint,
    })
}

fn build_reference_endpoints(
    traversal: ReferenceTraversal,
    poses: [Pose; 2],
    body_reference: Vec<Point>,
    hold_joint_targets: BTreeMap<String, f64>,
) -> io::Result<BuiltReferenceEndpoints> {
    let [endpoint_zero, endpoint_one] = poses;
    if endpoint_zero.body.phase != 0.0
        || endpoint_one.body.phase != 1.0
        || !point_valid(endpoint_zero.body)
        || !point_valid(endpoint_one.body)
    {
        return Err(invalid(
            "reference endpoint poses must be valid at phases zero and one",
        ));
    }
    let (curve, reset_targets, entry, offset) = match traversal {
        ReferenceTraversal::ReverseEndpointInterpolation => (
            ReferenceCurve::ReverseEndpoints {
                start: endpoint_zero.body,
                end: endpoint_one.body,
            },
            endpoint_one.reset_joint_targets.clone(),
            endpoint_one.joint_positions,
            endpoint_one.reset_joint_targets,
        ),
        ReferenceTraversal::ForwardTrajectory => {
            let last = body_reference.len().saturating_sub(1);
            if last == 0
                || body_reference.first().is_none_or(|p| p.phase != 0.0)
                || body_reference.last().is_none_or(|p| p.phase != 1.0)
                || body_reference.iter().enumerate().any(|(index, point)| {
                    !point_valid(*point)
                        || (point.phase - index as f32 / last as f32).abs() > f32::EPSILON
                        || (index > 0 && body_reference[index - 1].phase >= point.phase)
                })
            {
                return Err(invalid(
                    "invalid uniformly sampled reference body trajectory",
                ));
            }
            (
                ReferenceCurve::ForwardTrajectory(body_reference),
                endpoint_zero.reset_joint_targets,
                endpoint_zero.joint_positions.clone(),
                hold_joint_targets,
            )
        }
    };
    Ok(BuiltReferenceEndpoints {
        curve,
        reset_targets,
        entry,
        handoff_target: endpoint_zero.joint_positions,
        offset,
    })
}

fn validate_reference_limits(limits: ReferenceProgramLimits) -> io::Result<(f64, f64)> {
    let entry_omega_squared = limits.entry_angular_speed_rad_per_s.powi(2);
    let tracking_omega_squared = limits.tracking_angular_speed_rad_per_s.powi(2);
    if !(0.0 < limits.entry_gravity_error_rad
        && limits.entry_gravity_error_rad <= limits.tracking_gravity_error_rad
        && limits.tracking_gravity_error_rad < PI
        && limits.entry_joint_error_rad.is_finite()
        && limits.entry_joint_error_rad > 0.0
        && limits.entry_angular_speed_rad_per_s > 0.0
        && entry_omega_squared.is_finite()
        && limits.tracking_angular_speed_rad_per_s > 0.0
        && tracking_omega_squared.is_finite()
        && limits.entry_angular_speed_rad_per_s <= limits.tracking_angular_speed_rad_per_s)
    {
        return Err(invalid("invalid reference program qualification limits"));
    }
    Ok((
        limits.tracking_gravity_error_rad.cos(),
        tracking_omega_squared,
    ))
}

fn number(metadata: &Metadata, key: &str) -> io::Result<f64> {
    metadata.get(key)?.parse().map_err(io::Error::other)
}

fn positive_duration(seconds: f64) -> io::Result<Duration> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|time| !time.is_zero())
        .ok_or_else(bad_grid)
}

/// Parses optional ONNX `default_root_quat` `[w, x, y, z]` metadata into projected gravity.
pub(crate) fn model_default_gravity(metadata: &Metadata) -> io::Result<Option<[f64; 3]>> {
    let Some(raw) = metadata.optional_str("default_root_quat")? else {
        return Ok(None);
    };
    let parts = parse_csv_f64(raw, 4, false, "default_root_quat")?;
    let [w, x, y, z] = [parts[0], parts[1], parts[2], parts[3]];
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(invalid(
            "ONNX default_root_quat must be finite and non-zero",
        ));
    }
    let (w, x, y, z) = (w / norm, x / norm, y / norm, z / norm);
    Ok(Some([
        2.0 * (w * y - x * z),
        -2.0 * (y * z + w * x),
        2.0 * (x * x + y * y) - 1.0,
    ]))
}
