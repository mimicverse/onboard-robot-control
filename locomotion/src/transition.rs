// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{ACTIONS, Axis, invalid, onnx::Metadata};
use onboard_robot_control_sdk::{BodyObservation, TransitionSchedule};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap, f64::consts::PI, fs, io, num::NonZeroU32, path::Path, time::Duration,
};

pub(super) const SEMANTICS: &str = "phase,target_pitch_rad,target_height_m";

/// Direction selected by the assembled mode and checked against the model.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionDirection {
    BipedalToQuadrupedal,
    QuadrupedalToBipedal,
}

/// Physical qualification supplied by the target assembly.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionLimits {
    pub entry_joint_error_rad: f64,
    pub entry_gravity_error_rad: f64,
    pub entry_angular_speed_rad_per_s: f64,
    pub tracking_gravity_error_rad: f64,
    pub tracking_angular_speed_rad_per_s: f64,
}

/// The approved posture reference, direction and physical limits for one mode.
pub struct TransitionSource<'a> {
    pub reference: &'a Path,
    pub direction: TransitionDirection,
    pub limits: TransitionLimits,
}

#[derive(Deserialize)]
struct Bank {
    schema_version: u32,
    reference_kind: String,
    physics_timestep_s: f64,
    execution_timing: Timing,
    teacher_validation: Teacher,
    reset_validation: Resets,
    poses: [Pose; 2],
    body_reference: Vec<Point>,
    quadrupedal_home: QuadrupedalHome,
}

#[derive(Deserialize)]
struct Teacher {
    accepted: bool,
    execution_timing: Timing,
}

#[derive(Deserialize)]
struct Resets {
    bipedal_ready: bool,
    quadrupedal_ready: bool,
}

#[derive(Deserialize)]
struct QuadrupedalHome {
    joint_positions: BTreeMap<String, f64>,
    hold_joint_targets: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct Pose {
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

#[derive(Clone, Debug)]
enum ReferenceCurve {
    /// Forward B2Q follows the uniformly sampled, teacher-validated body trajectory.
    QualifiedTrajectory(Vec<Point>),
    /// Reverse Q2B follows explicit linear interpolation between the two qualified posture endpoints.
    QualifiedEndpoints { bipedal: Point, quadrupedal: Point },
}

impl ReferenceCurve {
    fn is_reverse(&self) -> bool {
        matches!(self, Self::QualifiedEndpoints { .. })
    }

    fn sample(&self, phase: f32) -> [f32; 3] {
        match self {
            Self::QualifiedTrajectory(points) => {
                let last = points.len() - 1;
                let coordinate = phase * last as f32;
                let index = (coordinate as usize).min(last - 1);
                let alpha = coordinate - index as f32;
                let a = points[index];
                let b = points[index + 1];
                [
                    phase,
                    a.pitch_rad + alpha * (b.pitch_rad - a.pitch_rad),
                    a.target_height_m + alpha * (b.target_height_m - a.target_height_m),
                ]
            }
            Self::QualifiedEndpoints {
                bipedal,
                quadrupedal,
            } => [
                phase,
                bipedal.pitch_rad + phase * (quadrupedal.pitch_rad - bipedal.pitch_rad),
                bipedal.target_height_m
                    + phase * (quadrupedal.target_height_m - bipedal.target_height_m),
            ],
        }
    }
}

pub(super) struct Motion {
    pub schedule: TransitionSchedule,
    pub tail: Duration,
    pub endpoint: Duration,
    pub onset_deadline: Duration,
    curve: ReferenceCurve,
    settle_s: f32,
    duration_s: f32,
    pub entry_joint_error_rad: f64,
    entry_cos: f64,
    entry_omega_squared: f64,
    tracking_cos: f64,
    tracking_omega_squared: f64,
}

/// Reference-only values kept until the actor's joint order has been qualified.
pub(super) struct Material {
    pub motion: Motion,
    entry: BTreeMap<String, f64>,
    bipedal_home: BTreeMap<String, f64>,
    reset_targets: BTreeMap<String, f64>,
    home: BTreeMap<String, f64>,
    offset: BTreeMap<String, f64>,
}

impl Material {
    pub fn load(metadata: &Metadata, source: TransitionSource<'_>) -> io::Result<Self> {
        let reference = fs::read(source.reference)?;
        let direction = match (metadata.get("motion_contract")?, source.direction) {
            ("bipedal_to_quadrupedal_v1", TransitionDirection::BipedalToQuadrupedal) => {
                TransitionDirection::BipedalToQuadrupedal
            }
            ("quadrupedal_to_bipedal_v1", TransitionDirection::QuadrupedalToBipedal) => {
                TransitionDirection::QuadrupedalToBipedal
            }
            _ => {
                return Err(invalid(
                    "transition model direction differs from the assembled mode",
                ));
            }
        };
        if metadata.get("transition_reference_sha256")?
            != format!("{:x}", Sha256::digest(&reference))
        {
            return Err(invalid(
                "transition reference SHA-256 differs from the model",
            ));
        }
        let mut bank: Bank = serde_json::from_slice(&reference)?;
        if bank.schema_version != 2
            || bank.reference_kind != "posture_endpoints"
            || !bank.reset_validation.bipedal_ready
            || !bank.reset_validation.quadrupedal_ready
            || !bank.teacher_validation.accepted
            || bank.execution_timing != bank.teacher_validation.execution_timing
        {
            return Err(invalid(
                "transition requires qualified posture endpoints and an accepted reference bank",
            ));
        }
        let timing: Timing = serde_json::from_str(metadata.get("transition_timing")?)?;
        if matches!(direction, TransitionDirection::BipedalToQuadrupedal)
            && bank.execution_timing != timing
        {
            return Err(invalid(
                "forward transition timing differs from the qualified reference",
            ));
        }
        let period = positive_duration(number(metadata, "policy_dt")?)?;
        let physics = positive_duration(number(metadata, "physics_dt")?)?;
        let settle = positive_duration(timing.settle_s)?;
        let movement = positive_duration(timing.duration_s)?;
        let tail = positive_duration(timing.tail_s)?;
        let deadline = positive_duration(timing.completion_deadline_s)?;
        let endpoint = settle.checked_add(movement).ok_or_else(bad_grid)?;
        let total = endpoint.checked_add(tail).ok_or_else(bad_grid)?;
        if physics != positive_duration(bank.physics_timestep_s)?
            || period <= physics
            || !period.as_nanos().is_multiple_of(physics.as_nanos())
            || !total.as_nanos().is_multiple_of(period.as_nanos())
            || deadline <= endpoint
            || deadline > total
        {
            return Err(bad_grid());
        }
        let slots = u32::try_from(total.as_nanos() / period.as_nanos())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(bad_grid)?;
        let [bipedal, quadrupedal] = bank.poses;
        if bipedal.body.phase != 0.0
            || quadrupedal.body.phase != 1.0
            || !point_valid(bipedal.body)
            || !point_valid(quadrupedal.body)
        {
            return Err(invalid(
                "transition endpoint poses must be valid at phases zero and one",
            ));
        }
        let (curve, reset_targets, entry, offset) = match direction {
            TransitionDirection::QuadrupedalToBipedal => (
                ReferenceCurve::QualifiedEndpoints {
                    bipedal: bipedal.body,
                    quadrupedal: quadrupedal.body,
                },
                quadrupedal.reset_joint_targets.clone(),
                quadrupedal.joint_positions,
                quadrupedal.reset_joint_targets,
            ),
            TransitionDirection::BipedalToQuadrupedal => {
                let points = std::mem::take(&mut bank.body_reference);
                let last = points.len().saturating_sub(1);
                if last == 0
                    || points.first().is_none_or(|p| p.phase != 0.0)
                    || points.last().is_none_or(|p| p.phase != 1.0)
                    || points.iter().enumerate().any(|(index, point)| {
                        !point_valid(*point)
                            || (point.phase - index as f32 / last as f32).abs() > f32::EPSILON
                            || (index > 0 && points[index - 1].phase >= point.phase)
                    })
                {
                    return Err(invalid(
                        "invalid uniformly sampled transition body reference",
                    ));
                }
                (
                    ReferenceCurve::QualifiedTrajectory(points),
                    bipedal.reset_joint_targets,
                    bipedal.joint_positions.clone(),
                    bank.quadrupedal_home.hold_joint_targets,
                )
            }
        };
        let limits = source.limits;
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
            return Err(invalid("invalid transition physical qualification limits"));
        }
        Ok(Self {
            motion: Motion {
                schedule: TransitionSchedule { period, slots },
                tail,
                endpoint,
                onset_deadline: deadline,
                curve,
                settle_s: settle.as_secs_f32(),
                duration_s: movement.as_secs_f32(),
                entry_joint_error_rad: limits.entry_joint_error_rad,
                entry_cos: limits.entry_gravity_error_rad.cos(),
                entry_omega_squared,
                tracking_cos: limits.tracking_gravity_error_rad.cos(),
                tracking_omega_squared,
            },
            entry,
            bipedal_home: bipedal.joint_positions,
            reset_targets,
            home: bank.quadrupedal_home.joint_positions,
            offset,
        })
    }

    pub fn bind(
        &self,
        model_joints: &[String; ACTIONS],
        axes: &mut [Axis; ACTIONS],
    ) -> io::Result<()> {
        for axis in axes {
            let joint = &model_joints[axis.action];
            let stable = |actual: f32, expected: Option<&f64>| {
                expected.is_some_and(|expected| (f64::from(actual) - expected).abs() <= 1e-6)
            };
            if !stable(axis.home, self.home.get(joint))
                || !stable(axis.offset, self.offset.get(joint))
            {
                return Err(invalid(
                    "transition actor HOME or offset differs from its reference",
                ));
            }
            axis.bipedal_home = Some(
                *self
                    .bipedal_home
                    .get(joint)
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        invalid("transition bipedal home joint missing from its reference")
                    })?,
            );
            axis.reset_target = Some(
                *self
                    .reset_targets
                    .get(joint)
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        invalid("transition startup target missing from its reference")
                    })?,
            );
            axis.entry = Some(
                *self
                    .entry
                    .get(joint)
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| invalid("transition entry joint missing from its reference"))?,
            );
        }
        if [
            &self.entry,
            &self.bipedal_home,
            &self.reset_targets,
            &self.home,
            &self.offset,
        ]
        .iter()
        .any(|map| map.len() != ACTIONS)
        {
            return Err(invalid(
                "transition reference joint count differs from the model",
            ));
        }
        Ok(())
    }
}

impl Motion {
    pub(super) fn terminal_slots_remaining(&self, elapsed: Duration) -> Option<u32> {
        let period = self.schedule.period.as_nanos();
        let elapsed = elapsed.as_nanos();
        if !elapsed.is_multiple_of(period) {
            return None;
        }
        let offset = u32::try_from(elapsed / period).ok()?;
        let remaining = self.schedule.slots.get().checked_sub(offset)?;
        // The forward policy sustains the endpoint after the planned blend.
        // The reverse policy retains the bound bipedal target after the plan.
        Some(if self.is_reverse() {
            remaining.max(1)
        } else {
            remaining
        })
    }

    pub fn is_reverse(&self) -> bool {
        self.curve.is_reverse()
    }

    pub fn command(&self, elapsed: Duration) -> [f32; 3] {
        let progress = ((elapsed.as_secs_f32() - self.settle_s) / self.duration_s).clamp(0.0, 1.0);
        let phase = if self.is_reverse() {
            1.0 - progress
        } else {
            progress
        };
        self.curve.sample(phase)
    }

    /// Common body angular-speed safety bound shared across all active transition stages
    /// (main motion, endpoint hold, receiver blending, and receiver support).
    pub fn angular_speed_within_tracking_limit(&self, body: BodyObservation) -> bool {
        let omega_squared = body
            .angular_velocity_rad_per_s
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
        omega_squared.is_finite() && omega_squared <= self.tracking_omega_squared
    }

    pub fn qualifies(&self, body: BodyObservation, pitch: f32, elapsed: Duration) -> bool {
        let (sin, cos) = f64::from(pitch).sin_cos();
        let target = [sin, 0.0, -cos];
        let (minimum_alignment, max_omega_squared) = if elapsed.is_zero() {
            (self.entry_cos, self.entry_omega_squared)
        } else {
            (self.tracking_cos, self.tracking_omega_squared)
        };
        let omega_squared = body
            .angular_velocity_rad_per_s
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
        crate::gravity_aligned(body.projected_gravity, target, minimum_alignment)
            && omega_squared.is_finite()
            && omega_squared <= max_omega_squared
    }

    #[cfg(test)]
    pub(super) fn test_reverse_with_tracking_omega(
        schedule: TransitionSchedule,
        tracking_omega_rad_per_s: f64,
    ) -> Self {
        Self {
            schedule,
            tail: Duration::from_secs(2),
            endpoint: Duration::from_millis(2500),
            onset_deadline: Duration::from_secs(3),
            curve: ReferenceCurve::QualifiedEndpoints {
                bipedal: Point {
                    phase: 0.0,
                    pitch_rad: 0.0,
                    target_height_m: 0.24,
                },
                quadrupedal: Point {
                    phase: 1.0,
                    pitch_rad: 0.56,
                    target_height_m: 0.19,
                },
            },
            settle_s: 0.2,
            duration_s: 2.3,
            entry_joint_error_rad: 0.12,
            entry_cos: 0.1_f64.cos(),
            entry_omega_squared: 0.4_f64.powi(2),
            tracking_cos: 0.75_f64.cos(),
            tracking_omega_squared: tracking_omega_rad_per_s.powi(2),
        }
    }
}

fn point_valid(point: Point) -> bool {
    point.phase.is_finite()
        && point.pitch_rad.is_finite()
        && point.target_height_m.is_finite()
        && point.target_height_m > 0.0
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

fn bad_grid() -> io::Error {
    invalid("transition timing does not form a complete finite control grid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descent_phase_one_outlasts_the_finite_terminal_blend() {
        let period = Duration::from_millis(20);
        let bipedal = Point {
            phase: 0.0,
            pitch_rad: 0.0,
            target_height_m: 0.24,
        };
        let quadrupedal = Point {
            phase: 1.0,
            pitch_rad: 0.56,
            target_height_m: 0.19,
        };
        let mut motion = Motion {
            schedule: TransitionSchedule {
                period,
                slots: NonZeroU32::new(245).unwrap(),
            },
            tail: Duration::from_secs(3),
            endpoint: Duration::from_millis(1900),
            onset_deadline: Duration::from_secs(3),
            curve: ReferenceCurve::QualifiedTrajectory(vec![bipedal, quadrupedal]),
            settle_s: 0.3,
            duration_s: 1.6,
            entry_joint_error_rad: 0.025,
            entry_cos: 1.0,
            entry_omega_squared: 1.0,
            tracking_cos: 0.9,
            tracking_omega_squared: 1.0,
        };
        let last = period * 244;
        let hold = period * 245;
        assert_eq!(motion.command(hold), motion.command(last));
        assert_eq!(motion.command(hold)[0], 1.0);
        assert_eq!(motion.terminal_slots_remaining(last), Some(1));
        assert_eq!(motion.terminal_slots_remaining(hold), Some(0));
        motion.curve = ReferenceCurve::QualifiedEndpoints {
            bipedal,
            quadrupedal,
        };
        assert_eq!(motion.command(hold)[0], 0.0);
        assert_eq!(motion.terminal_slots_remaining(hold), Some(1));
    }

    #[test]
    fn active_motion_enforces_finite_angular_speed_limit_without_exemption() {
        let now = std::time::Instant::now();
        let motion = Motion {
            schedule: TransitionSchedule {
                period: Duration::from_millis(20),
                slots: NonZeroU32::new(225).unwrap(),
            },
            tail: Duration::from_secs(2),
            endpoint: Duration::from_millis(2500),
            onset_deadline: Duration::from_secs(3),
            curve: ReferenceCurve::QualifiedEndpoints {
                bipedal: Point {
                    phase: 0.0,
                    pitch_rad: 0.0,
                    target_height_m: 0.24,
                },
                quadrupedal: Point {
                    phase: 1.0,
                    pitch_rad: 0.56,
                    target_height_m: 0.19,
                },
            },
            settle_s: 0.2,
            duration_s: 2.3,
            entry_joint_error_rad: 0.12,
            entry_cos: 0.1_f64.cos(),
            entry_omega_squared: 0.4_f64.powi(2),
            tracking_cos: 0.75_f64.cos(),
            tracking_omega_squared: 4.0_f64.powi(2),
        };
        let t_active = Duration::from_secs(1);
        let pitch = motion.command(t_active)[1];
        let (sin, cos) = f64::from(pitch).sin_cos();
        let aligned_gravity = [sin, 0.0, -cos];
        let within_limit = BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: [3.9, 0.0, 0.0],
            projected_gravity: aligned_gravity,
            orientation_wxyz: None,
        };
        assert!(motion.qualifies(within_limit, pitch, t_active));
        assert!(motion.angular_speed_within_tracking_limit(within_limit));

        let exact_limit = BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: [0.0, 0.0, 4.0],
            projected_gravity: aligned_gravity,
            orientation_wxyz: None,
        };
        assert!(motion.qualifies(exact_limit, pitch, t_active));
        assert!(motion.angular_speed_within_tracking_limit(exact_limit));

        let pure_yaw_over_limit = BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: [0.0, 0.0, 4.01],
            projected_gravity: aligned_gravity,
            orientation_wxyz: None,
        };
        assert!(!motion.qualifies(pure_yaw_over_limit, pitch, t_active));
        assert!(!motion.angular_speed_within_tracking_limit(pure_yaw_over_limit));

        let non_finite = BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: [f64::NAN, 0.0, 0.0],
            projected_gravity: aligned_gravity,
            orientation_wxyz: None,
        };
        assert!(!motion.qualifies(non_finite, pitch, t_active));
        assert!(!motion.angular_speed_within_tracking_limit(non_finite));

        let legacy_exemption = r#"{
            "entry_joint_error_rad": 0.12,
            "entry_gravity_error_rad": 0.1,
            "entry_angular_speed_rad_per_s": 0.4,
            "tracking_gravity_error_rad": 0.75,
            "tracking_angular_speed_rad_per_s": 4.0,
            "active_motion_angular_speed": "finite"
        }"#;
        assert!(
            serde_json::from_str::<TransitionLimits>(legacy_exemption).is_err(),
            "active_motion_angular_speed exemption field must be rejected"
        );
    }

    #[test]
    fn reverse_transition_requires_qualified_endpoints_and_accepted_reference_bank() {
        let dir = std::env::temp_dir().join(format!(
            "onboard-transition-qual-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let limits = TransitionLimits {
            entry_joint_error_rad: 0.12,
            entry_gravity_error_rad: 0.1,
            entry_angular_speed_rad_per_s: 0.4,
            tracking_gravity_error_rad: 0.75,
            tracking_angular_speed_rad_per_s: 4.0,
        };

        let make_bank = |bipedal_ready: bool, quadrupedal_ready: bool, accepted: bool| -> String {
            serde_json::json!({
                "schema_version": 2,
                "reference_kind": "posture_endpoints",
                "physics_timestep_s": 0.005,
                "execution_timing": {
                    "settle_s": 0.2,
                    "duration_s": 1.7,
                    "tail_s": 3.0,
                    "completion_deadline_s": 3.0
                },
                "teacher_validation": {
                    "accepted": accepted,
                    "execution_timing": {
                        "settle_s": 0.2,
                        "duration_s": 1.7,
                        "tail_s": 3.0,
                        "completion_deadline_s": 3.0
                    }
                },
                "reset_validation": {
                    "bipedal_ready": bipedal_ready,
                    "quadrupedal_ready": quadrupedal_ready
                },
                "poses": [
                    {
                        "phase": 0.0,
                        "pitch_rad": 0.02,
                        "target_height_m": 0.24,
                        "joint_positions": {},
                        "reset_joint_targets": {}
                    },
                    {
                        "phase": 1.0,
                        "pitch_rad": 0.56,
                        "target_height_m": 0.19,
                        "joint_positions": {},
                        "reset_joint_targets": {}
                    }
                ],
                "body_reference": [
                    {"phase": 0.0, "pitch_rad": 0.02, "target_height_m": 0.24},
                    {"phase": 1.0, "pitch_rad": 0.56, "target_height_m": 0.19}
                ],
                "quadrupedal_home": {
                    "joint_positions": {},
                    "hold_joint_targets": {}
                }
            })
            .to_string()
        };

        for (label, bip, quad, accepted, expect_ok) in [
            ("qualified", true, true, true, true),
            ("unready_bipedal", false, true, true, false),
            ("unready_quadrupedal", true, false, true, false),
            ("unaccepted_teacher", true, true, false, false),
        ] {
            let payload = make_bank(bip, quad, accepted);
            let path = dir.join(format!("{label}.json"));
            fs::write(&path, &payload).unwrap();
            let sha = format!("{:x}", Sha256::digest(payload.as_bytes()));
            let mut props = BTreeMap::new();
            props.insert(
                "motion_contract".to_string(),
                "quadrupedal_to_bipedal_v1".to_string(),
            );
            props.insert("transition_reference_sha256".to_string(), sha);
            props.insert(
                "transition_timing".to_string(),
                r#"{"settle_s":0.2,"duration_s":2.3,"tail_s":2.0,"completion_deadline_s":3.0}"#
                    .to_string(),
            );
            props.insert("policy_dt".to_string(), "0.02".to_string());
            props.insert("physics_dt".to_string(), "0.005".to_string());
            let metadata = Metadata::from_entries(props);
            let res = Material::load(
                &metadata,
                TransitionSource {
                    reference: &path,
                    direction: TransitionDirection::QuadrupedalToBipedal,
                    limits,
                },
            );
            assert_eq!(
                res.is_ok(),
                expect_ok,
                "case {label} unexpected result: {:?}",
                res.err()
            );
        }

        // Entry angular-speed bound must not exceed tracking angular-speed bound.
        let inverted_limits = TransitionLimits {
            entry_angular_speed_rad_per_s: 4.5,
            tracking_angular_speed_rad_per_s: 4.0,
            ..limits
        };
        let payload = make_bank(true, true, true);
        let path = dir.join("inverted-omega.json");
        fs::write(&path, &payload).unwrap();
        let sha = format!("{:x}", Sha256::digest(payload.as_bytes()));
        let mut props = BTreeMap::new();
        props.insert(
            "motion_contract".to_string(),
            "quadrupedal_to_bipedal_v1".to_string(),
        );
        props.insert("transition_reference_sha256".to_string(), sha);
        props.insert(
            "transition_timing".to_string(),
            r#"{"settle_s":0.2,"duration_s":2.3,"tail_s":2.0,"completion_deadline_s":3.0}"#
                .to_string(),
        );
        props.insert("policy_dt".to_string(), "0.02".to_string());
        props.insert("physics_dt".to_string(), "0.005".to_string());
        let metadata = Metadata::from_entries(props);
        assert!(
            Material::load(
                &metadata,
                TransitionSource {
                    reference: &path,
                    direction: TransitionDirection::QuadrupedalToBipedal,
                    limits: inverted_limits,
                },
            )
            .is_err(),
            "entry_angular_speed > tracking_angular_speed must be rejected"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
