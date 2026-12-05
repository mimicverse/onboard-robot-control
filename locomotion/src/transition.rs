// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{ACTIONS, Axis, invalid, onnx::Metadata};
use onboard_robot_control_sdk::{BodyObservation, TransitionSchedule};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap, f64::consts::PI, fs, io, num::NonZeroU32, ops::Range, path::Path,
    time::Duration,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_motion_angular_speed: Option<ActiveMotionAngularSpeed>,
}

/// An explicit angular speed rule for the model's moving phase.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveMotionAngularSpeed {
    Finite,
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
    #[serde(rename = "gorilla_home")]
    quadrupedal_home: QuadrupedalHome,
}

#[derive(Deserialize)]
struct Teacher {
    accepted: bool,
    execution_timing: Timing,
}

#[derive(Deserialize)]
struct Resets {
    standing_ready: bool,
    goal_ready: bool,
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

#[derive(Clone, Copy, Deserialize)]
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

pub(super) struct Motion {
    pub schedule: TransitionSchedule,
    pub tail: Duration,
    pub endpoint: Duration,
    pub onset_deadline: Duration,
    pub reverse: bool,
    settle_s: f32,
    duration_s: f32,
    points: Vec<Point>,
    pub entry_joint_error_rad: f64,
    entry_cos: f64,
    entry_omega_squared: f64,
    tracking_cos: f64,
    tracking_omega_squared: f64,
    finite_angular_speed_phase: Option<Range<Duration>>,
}

/// Reference-only values kept until the actor's joint order has been qualified.
pub(super) struct Material {
    pub motion: Motion,
    entry: BTreeMap<String, f64>,
    standing: BTreeMap<String, f64>,
    reset_targets: BTreeMap<String, f64>,
    home: BTreeMap<String, f64>,
    offset: BTreeMap<String, f64>,
}

impl Material {
    pub fn load(metadata: &Metadata, source: TransitionSource<'_>) -> io::Result<Self> {
        let reference = fs::read(source.reference)?;
        let reverse = match (
            metadata.get("mg_motion_contract")?,
            metadata.get("mg_reverse_rise")?,
            source.direction,
        ) {
            (
                "walk_to_gorilla_deadline3s_v4",
                "false",
                TransitionDirection::BipedalToQuadrupedal,
            ) => false,
            (
                "gorilla_to_velocity_neutral_deadline3s_v2",
                "true",
                TransitionDirection::QuadrupedalToBipedal,
            ) => true,
            _ => {
                return Err(invalid(
                    "transition model direction differs from the assembled mode",
                ));
            }
        };
        if metadata.get("mg_reference_sha256")? != format!("{:x}", Sha256::digest(&reference)) {
            return Err(invalid(
                "transition reference SHA-256 differs from the model",
            ));
        }
        let mut bank: Bank = serde_json::from_slice(&reference)?;
        if bank.schema_version != 2
            || bank.reference_kind != "measured_endpoints_not_trajectory"
            || (!reverse
                && (!bank.reset_validation.standing_ready || !bank.reset_validation.goal_ready))
        {
            return Err(invalid("transition requires qualified measured endpoints"));
        }
        let timing: Timing = serde_json::from_str(metadata.get("mg_descent_timing")?)?;
        if reverse {
            for (key, value) in [
                ("mg_rise_settle_s", timing.settle_s),
                ("mg_rise_duration_s", timing.duration_s),
                (
                    "mg_rise_completion_deadline_s",
                    timing.completion_deadline_s,
                ),
            ] {
                if number(metadata, key)? != value {
                    return Err(invalid("transition model timing declarations differ"));
                }
            }
        } else if !bank.teacher_validation.accepted
            || bank.execution_timing != timing
            || bank.teacher_validation.execution_timing != timing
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
        let [standing, gorilla] = bank.poses;
        if standing.body.phase != 0.0 || gorilla.body.phase != 1.0 {
            return Err(invalid("transition endpoint phases must be zero and one"));
        }
        let reset_targets = if reverse {
            gorilla.reset_joint_targets.clone()
        } else {
            standing.reset_joint_targets
        };
        let (points, entry, offset) = if reverse {
            (
                vec![standing.body, gorilla.body],
                gorilla.joint_positions,
                gorilla.reset_joint_targets,
            )
        } else {
            let points = std::mem::take(&mut bank.body_reference);
            (
                points,
                standing.joint_positions.clone(),
                bank.quadrupedal_home.hold_joint_targets,
            )
        };
        let last = points.len().saturating_sub(1);
        if last == 0
            || points.first().is_none_or(|p| p.phase != 0.0)
            || points.last().is_none_or(|p| p.phase != 1.0)
            || points.iter().enumerate().any(|(index, point)| {
                !point.pitch_rad.is_finite()
                    || !point.target_height_m.is_finite()
                    || point.target_height_m <= 0.0
                    || (point.phase - index as f32 / last as f32).abs() > f32::EPSILON
                    || !point.phase.is_finite()
                    || (index > 0 && points[index - 1].phase >= point.phase)
            })
        {
            return Err(invalid(
                "invalid uniformly sampled transition body reference",
            ));
        }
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
            && tracking_omega_squared.is_finite())
        {
            return Err(invalid("invalid transition physical qualification limits"));
        }
        Ok(Self {
            motion: Motion {
                schedule: TransitionSchedule { period, slots },
                tail,
                endpoint,
                onset_deadline: deadline,
                reverse,
                settle_s: settle.as_secs_f32(),
                duration_s: movement.as_secs_f32(),
                points,
                entry_joint_error_rad: limits.entry_joint_error_rad,
                entry_cos: limits.entry_gravity_error_rad.cos(),
                entry_omega_squared,
                tracking_cos: limits.tracking_gravity_error_rad.cos(),
                tracking_omega_squared,
                finite_angular_speed_phase: limits
                    .active_motion_angular_speed
                    .map(|ActiveMotionAngularSpeed::Finite| settle..endpoint),
            },
            entry,
            standing: standing.joint_positions,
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
            axis.standing = Some(
                *self
                    .standing
                    .get(joint)
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        invalid("transition standing joint missing from its reference")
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
            &self.standing,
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
        // The reverse policy retains the bound standing target after the plan.
        Some(if self.reverse {
            remaining.max(1)
        } else {
            remaining
        })
    }

    pub fn command(&self, elapsed: Duration) -> [f32; 3] {
        let progress = ((elapsed.as_secs_f32() - self.settle_s) / self.duration_s).clamp(0.0, 1.0);
        let phase = if self.reverse {
            1.0 - progress
        } else {
            progress
        };
        let last = self.points.len() - 1;
        let coordinate = phase * last as f32;
        let index = (coordinate as usize).min(last - 1);
        let alpha = coordinate - index as f32;
        let a = self.points[index];
        let b = self.points[index + 1];
        [
            phase,
            a.pitch_rad + alpha * (b.pitch_rad - a.pitch_rad),
            a.target_height_m + alpha * (b.target_height_m - a.target_height_m),
        ]
    }

    pub fn qualifies(&self, body: BodyObservation, pitch: f32, elapsed: Duration) -> bool {
        let [x, _, z] = body.projected_gravity;
        let (sin, cos) = f64::from(pitch).sin_cos();
        let alignment = x * sin - z * cos;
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
        alignment >= minimum_alignment
            && omega_squared.is_finite()
            && (omega_squared <= max_omega_squared
                || self
                    .finite_angular_speed_phase
                    .as_ref()
                    .is_some_and(|phase| phase.contains(&elapsed)))
    }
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
        let mut motion = Motion {
            schedule: TransitionSchedule {
                period,
                slots: NonZeroU32::new(245).unwrap(),
            },
            tail: Duration::from_secs(3),
            endpoint: Duration::from_millis(1900),
            onset_deadline: Duration::from_secs(3),
            reverse: false,
            settle_s: 0.3,
            duration_s: 1.6,
            points: vec![
                Point {
                    phase: 0.0,
                    pitch_rad: 0.0,
                    target_height_m: 0.24,
                },
                Point {
                    phase: 1.0,
                    pitch_rad: 0.56,
                    target_height_m: 0.19,
                },
            ],
            entry_joint_error_rad: 0.025,
            entry_cos: 1.0,
            entry_omega_squared: 1.0,
            tracking_cos: 0.9,
            tracking_omega_squared: 1.0,
            finite_angular_speed_phase: None,
        };
        let last = period * 244;
        let hold = period * 245;
        assert_eq!(motion.command(hold), motion.command(last));
        assert_eq!(motion.command(hold)[0], 1.0);
        assert_eq!(motion.terminal_slots_remaining(last), Some(1));
        assert_eq!(motion.terminal_slots_remaining(hold), Some(0));
        motion.reverse = true;
        assert_eq!(motion.command(hold)[0], 0.0);
        assert_eq!(motion.terminal_slots_remaining(hold), Some(1));
    }
}
