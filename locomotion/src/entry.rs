// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Unified pose and orientation admission gate for all locomotion and posture policies.

use crate::{ACTIONS, Axis, invalid, squared_norm};
use onboard_robot_control_sdk::{BodyObservation, JointFeedback, PoweredEntryAxis};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::PI, io};

/// One qualified physical entry pose in body-joint coordinates.
///
/// Omitting `joint_positions_rad` defaults every joint to the loaded ONNX model's
/// `default_joint_pos` (`HOME`). Omitting `reset_joint_targets_rad` falls back to
/// the measured joint positions at entry (or the explicit reset targets when present).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntryPoseSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Expected body-frame projected unit gravity vector `[gx, gy, gz]`.
    pub projected_gravity: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_positions_rad: Option<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_joint_targets_rad: Option<BTreeMap<String, f64>>,
}

/// External JSON bank of entry poses referenced by `poses_file`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntryPosesFile {
    pub schema_version: u32,
    pub poses: Vec<EntryPoseSpec>,
}

/// Declarative entry admission gate shared by velocity and posture policies.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntryGate {
    pub poses: Vec<EntryPoseSpec>,
    /// When true, only pose index 0 is admissible (e.g. hardware single-pose gate).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub first_pose_only: bool,
    pub max_joint_error_rad: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_rmse_rad: Option<f64>,
    pub gravity_error_rad: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angular_speed_rad_per_s: Option<f64>,
}

/// Diagnostic verdict produced by [`QualifiedEntryGate::qualify`].
#[derive(Clone, Debug, PartialEq)]
pub struct EntryReport {
    pub nearest_pose: usize,
    pub pose_seed: Option<u64>,
    pub max_joint_error_rad: f64,
    pub joint_rmse_rad: f64,
    pub gravity_error_rad: f64,
    pub target_error_rad: f64,
    pub angular_speed_rad_per_s: f64,
    pub worst_joint_index: usize,
    pub worst_target_index: usize,
    pub blocked_by: Vec<&'static str>,
}

impl EntryReport {
    pub fn entry_ready(&self) -> bool {
        self.blocked_by.is_empty()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QualifiedEntryPose {
    pub seed: Option<u64>,
    pub projected_gravity: [f64; 3],
    pub joint_positions_rad: [f64; ACTIONS],
    pub reset_joint_targets_rad: Option<[f64; ACTIONS]>,
}

#[derive(Clone, Debug)]
pub(crate) struct QualifiedEntryGate {
    poses: Vec<QualifiedEntryPose>,
    max_joint_error_rad: f64,
    joint_rmse_rad: Option<f64>,
    gravity_error_rad: f64,
    angular_speed_rad_per_s: Option<f64>,
}

pub(crate) fn normalize_gravity(g: [f64; 3]) -> io::Result<[f64; 3]> {
    let norm = squared_norm(g).sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(invalid("entry gravity vector must be finite and non-zero"));
    }
    Ok([g[0] / norm, g[1] / norm, g[2] / norm])
}

fn resolve_joint_map(
    map: &BTreeMap<String, f64>,
    axes: &[Axis; ACTIONS],
    label: &str,
) -> io::Result<[f64; ACTIONS]> {
    if map.len() != ACTIONS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("entry {label} must define all {ACTIONS} calibrated body joints"),
        ));
    }
    let mut values = [0.0; ACTIONS];
    for (index, axis) in axes.iter().enumerate() {
        let value = map
            .get(&axis.body)
            .copied()
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("entry {label} is missing finite joint {}", axis.body),
                )
            })?;
        values[index] = value;
    }
    Ok(values)
}

fn validate_positive_finite(value: f64, label: &str) -> io::Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("entry {label} must be finite and positive"),
        ))
    }
}

impl EntryPosesFile {
    pub fn validate(&self) -> io::Result<()> {
        if self.schema_version != 1 {
            return Err(invalid("unsupported entry_poses schema_version"));
        }
        if self.poses.is_empty() {
            return Err(invalid("entry_poses file requires at least one pose"));
        }
        Ok(())
    }
}

impl QualifiedEntryGate {
    pub(crate) fn from_spec(gate: &EntryGate, axes: &[Axis; ACTIONS]) -> io::Result<Self> {
        if gate.poses.is_empty() {
            return Err(invalid("entry gate requires at least one qualified pose"));
        }
        validate_positive_finite(gate.max_joint_error_rad, "max_joint_error_rad")?;
        if let Some(rmse) = gate.joint_rmse_rad {
            validate_positive_finite(rmse, "joint_rmse_rad")?;
        }
        if !(0.0 < gate.gravity_error_rad && gate.gravity_error_rad < PI) {
            return Err(invalid("entry gravity_error_rad must lie in (0, pi)"));
        }
        if let Some(omega) = gate.angular_speed_rad_per_s {
            validate_positive_finite(omega, "angular_speed_rad_per_s")?;
            if !omega.powi(2).is_finite() {
                return Err(invalid("entry angular_speed_rad_per_s overflow"));
            }
        }
        let mut poses = Vec::with_capacity(gate.poses.len());
        for spec in &gate.poses {
            let projected_gravity = normalize_gravity(spec.projected_gravity)?;
            let joint_positions_rad = match &spec.joint_positions_rad {
                Some(map) => resolve_joint_map(map, axes, "joint_positions_rad")?,
                None => std::array::from_fn(|i| f64::from(axes[i].home)),
            };
            let reset_joint_targets_rad = spec
                .reset_joint_targets_rad
                .as_ref()
                .map(|map| resolve_joint_map(map, axes, "reset_joint_targets_rad"))
                .transpose()?;
            poses.push(QualifiedEntryPose {
                seed: spec.seed,
                projected_gravity,
                joint_positions_rad,
                reset_joint_targets_rad,
            });
        }
        if gate.first_pose_only {
            poses.truncate(1);
        }
        Ok(Self {
            poses,
            max_joint_error_rad: gate.max_joint_error_rad,
            joint_rmse_rad: gate.joint_rmse_rad,
            gravity_error_rad: gate.gravity_error_rad,
            angular_speed_rad_per_s: gate.angular_speed_rad_per_s,
        })
    }

    pub(crate) fn from_single(
        projected_gravity: [f64; 3],
        joint_positions_rad: [f64; ACTIONS],
        reset_joint_targets_rad: Option<[f64; ACTIONS]>,
        max_joint_error_rad: f64,
        gravity_error_rad: f64,
        angular_speed_rad_per_s: Option<f64>,
    ) -> io::Result<Self> {
        validate_positive_finite(max_joint_error_rad, "max_joint_error_rad")?;
        if !(0.0 < gravity_error_rad && gravity_error_rad < PI) {
            return Err(invalid("entry gravity_error_rad must lie in (0, pi)"));
        }
        if let Some(omega) = angular_speed_rad_per_s {
            validate_positive_finite(omega, "angular_speed_rad_per_s")?;
            if !omega.powi(2).is_finite() {
                return Err(invalid("entry angular_speed_rad_per_s overflow"));
            }
        }
        if !joint_positions_rad.iter().all(|v| v.is_finite())
            || reset_joint_targets_rad.is_some_and(|t| !t.iter().all(|v| v.is_finite()))
        {
            return Err(invalid("entry pose positions must be finite"));
        }
        Ok(Self {
            poses: vec![QualifiedEntryPose {
                seed: None,
                projected_gravity: normalize_gravity(projected_gravity)?,
                joint_positions_rad,
                reset_joint_targets_rad,
            }],
            max_joint_error_rad,
            joint_rmse_rad: None,
            gravity_error_rad,
            angular_speed_rad_per_s,
        })
    }

    pub(crate) fn pose_count(&self) -> usize {
        self.poses.len()
    }

    pub(crate) fn primary_gravity(&self) -> [f64; 3] {
        self.poses[0].projected_gravity
    }

    pub(crate) fn primary_positions(&self) -> [f64; ACTIONS] {
        self.poses[0].joint_positions_rad
    }

    pub(crate) fn gravity_error_rad(&self) -> f64 {
        self.gravity_error_rad
    }

    pub(crate) fn max_joint_error_rad(&self) -> f64 {
        self.max_joint_error_rad
    }

    pub(crate) fn reset_targets(&self, pose_index: usize) -> Option<&[f64; ACTIONS]> {
        self.poses
            .get(pose_index)
            .and_then(|pose| pose.reset_joint_targets_rad.as_ref())
    }

    pub(crate) fn powered_entry(&self, axes: &[Axis; ACTIONS]) -> Option<Vec<PoweredEntryAxis>> {
        if self.poses.len() != 1 {
            return None;
        }
        let primary = self.poses.first()?;
        axes.iter()
            .enumerate()
            .map(|(index, axis)| {
                let bounds = axis.bounds?;
                let position_rad = primary.joint_positions_rad[index];
                let hold_target_rad = primary
                    .reset_joint_targets_rad
                    .map_or(position_rad, |targets| targets[index]);
                if !position_rad.is_finite()
                    || !hold_target_rad.is_finite()
                    || !(bounds[0]..=bounds[1]).contains(&hold_target_rad)
                {
                    return None;
                }
                Some(PoweredEntryAxis {
                    joint: axis.body.clone(),
                    position_rad,
                    hold_target_rad,
                    limits_rad: bounds,
                    tolerance_rad: self.max_joint_error_rad,
                })
            })
            .collect()
    }

    /// Evaluate whether the current measured pose, optional held targets, and body IMU
    /// satisfy the SAME qualified entry pose row without wrapping single-turn joint angles.
    pub(crate) fn qualify(
        &self,
        axes: &[Axis; ACTIONS],
        feedback: &dyn JointFeedback,
        body: BodyObservation,
        held_targets: Option<&[f64; ACTIONS]>,
    ) -> io::Result<EntryReport> {
        if feedback.joint_count() != ACTIONS {
            return Err(invalid("entry feedback joint count differs from policy"));
        }
        let mut measured = [0.0; ACTIONS];
        for (index, axis) in axes.iter().enumerate() {
            let sample = feedback
                .sample(index)
                .ok_or_else(|| invalid("missing entry joint feedback sample"))?;
            if sample.joint != axis.body || !sample.position_rad.is_finite() {
                return Err(invalid("entry joint feedback differs from bound layout"));
            }
            measured[index] = sample.position_rad;
        }
        if let Some(targets) = held_targets
            && !targets.iter().all(|v| v.is_finite())
        {
            return Err(invalid("entry held targets must be finite"));
        }
        let gravity = normalize_gravity(body.projected_gravity)?;
        let omega_sq = squared_norm(body.angular_velocity_rad_per_s);
        if !omega_sq.is_finite() {
            return Err(invalid("entry body angular velocity must be finite"));
        }
        let omega = omega_sq.sqrt();
        let held = held_targets.unwrap_or(&measured);

        let limit_violated = axes.iter().enumerate().any(|(i, axis)| {
            axis.bounds.is_some_and(|[lo, hi]| {
                let min_v = measured[i].min(held[i]);
                let max_v = measured[i].max(held[i]);
                min_v < lo || max_v > hi
            })
        });

        let mut best: Option<(f64, EntryReport)> = None;
        for (pose_index, pose) in self.poses.iter().enumerate() {
            let ref_targets = pose
                .reset_joint_targets_rad
                .as_ref()
                .unwrap_or(&pose.joint_positions_rad);
            let mut max_err = 0.0f64;
            let mut worst_joint = 0usize;
            let mut sq_sum = 0.0f64;
            let mut max_target_err = 0.0f64;
            let mut worst_target = 0usize;
            for i in 0..ACTIONS {
                let e = (pose.joint_positions_rad[i] - measured[i]).abs();
                if e > max_err {
                    max_err = e;
                    worst_joint = i;
                }
                sq_sum += e * e;
                let te = (ref_targets[i] - held[i]).abs();
                if te > max_target_err {
                    max_target_err = te;
                    worst_target = i;
                }
            }
            let rmse = (sq_sum / ACTIONS as f64).sqrt();
            let dot = (pose.projected_gravity[0] * gravity[0]
                + pose.projected_gravity[1] * gravity[1]
                + pose.projected_gravity[2] * gravity[2])
                .clamp(-1.0, 1.0);
            let gravity_err = dot.acos();

            let mut score =
                (max_err / self.max_joint_error_rad).max(gravity_err / self.gravity_error_rad);
            if let Some(rmse_limit) = self.joint_rmse_rad {
                score = score.max(rmse / rmse_limit);
            }
            if held_targets.is_some() {
                score = score.max(max_target_err / self.max_joint_error_rad);
            }
            if let Some(omega_limit) = self.angular_speed_rad_per_s {
                score = score.max(omega / omega_limit);
            }

            let mut blocked_by = Vec::new();
            if max_err > self.max_joint_error_rad {
                blocked_by.push("joint_pose");
            }
            if self.joint_rmse_rad.is_some_and(|limit| rmse > limit) {
                blocked_by.push("joint_rmse");
            }
            if held_targets.is_some() && max_target_err > self.max_joint_error_rad {
                blocked_by.push("target_history");
            }
            if gravity_err > self.gravity_error_rad {
                blocked_by.push("orientation");
            }
            if self
                .angular_speed_rad_per_s
                .is_some_and(|limit| omega > limit)
            {
                blocked_by.push("angular_speed");
            }
            if limit_violated {
                blocked_by.push("policy_position_limit");
            }
            let report = EntryReport {
                nearest_pose: pose_index,
                pose_seed: pose.seed,
                max_joint_error_rad: max_err,
                joint_rmse_rad: rmse,
                gravity_error_rad: gravity_err,
                target_error_rad: max_target_err,
                angular_speed_rad_per_s: omega,
                worst_joint_index: worst_joint,
                worst_target_index: worst_target,
                blocked_by,
            };
            let better = match &best {
                None => true,
                Some((best_score, best_report)) => {
                    match (report.entry_ready(), best_report.entry_ready()) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => score < *best_score,
                    }
                }
            };
            if better {
                best = Some((score, report));
            }
        }

        best.map(|(_, report)| report)
            .ok_or_else(|| io::Error::other("entry gate evaluation produced no candidate"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_robot_control_sdk::Sample;
    use std::time::Instant;

    struct UniformFeedback {
        pos: f64,
        at: Instant,
    }

    impl JointFeedback for UniformFeedback {
        fn joint_count(&self) -> usize {
            ACTIONS
        }

        fn sample(&self, index: usize) -> Option<Sample<'_>> {
            static NAMES: std::sync::LazyLock<[String; ACTIONS]> =
                std::sync::LazyLock::new(|| std::array::from_fn(|i| format!("j{i}")));
            Some(Sample {
                joint: &NAMES[index],
                position_rad: self.pos,
                velocity_rad_per_s: Some(0.0),
                first_observed: self.at,
                last_observed: self.at,
            })
        }
    }

    fn test_axes(home: f32) -> [Axis; ACTIONS] {
        std::array::from_fn(|i| Axis {
            body: format!("j{i}"),
            position: i,
            velocity: i,
            action: i,
            home,
            offset: home,
            scale: 1.0,
            bounds: Some([-2.0, 2.0]),
            handoff_target: None,
        })
    }

    fn map_all(val: f64) -> BTreeMap<String, f64> {
        (0..ACTIONS).map(|i| (format!("j{i}"), val)).collect()
    }

    fn body_obs(gravity: [f64; 3], omega: [f64; 3]) -> BodyObservation {
        let now = Instant::now();
        BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: omega,
            projected_gravity: gravity,
            orientation_wxyz: None,
        }
    }

    #[test]
    fn entry_gate_selects_matching_pose_and_blocks_mismatched_gravity_or_pose() {
        let axes = test_axes(0.0);
        let gate = EntryGate {
            poses: vec![
                EntryPoseSpec {
                    seed: Some(1),
                    projected_gravity: [1.0, 0.0, 0.0],
                    joint_positions_rad: Some(map_all(0.0)),
                    reset_joint_targets_rad: None,
                },
                EntryPoseSpec {
                    seed: Some(2),
                    projected_gravity: [0.0, 0.0, -1.0],
                    joint_positions_rad: Some(map_all(0.5)),
                    reset_joint_targets_rad: None,
                },
            ],
            first_pose_only: false,
            max_joint_error_rad: 0.20,
            joint_rmse_rad: Some(0.10),
            gravity_error_rad: 10.0_f64.to_radians(),
            angular_speed_rad_per_s: Some(0.5),
        };
        let qualified = QualifiedEntryGate::from_spec(&gate, &axes).unwrap();
        let now = Instant::now();

        let ok = qualified
            .qualify(
                &axes,
                &UniformFeedback { pos: 0.48, at: now },
                body_obs([0.0, 0.0, -1.0], [0.1, 0.0, 0.0]),
                None,
            )
            .unwrap();
        assert!(ok.entry_ready(), "{ok:?}");
        assert_eq!(ok.nearest_pose, 1);
        assert_eq!(ok.pose_seed, Some(2));

        // Pose matches row 1 (0.5) while gravity matches row 0 (+X): must block!
        let split = qualified
            .qualify(
                &axes,
                &UniformFeedback { pos: 0.5, at: now },
                body_obs([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
                None,
            )
            .unwrap();
        assert!(!split.entry_ready());
        assert!(
            split.blocked_by.contains(&"orientation") || split.blocked_by.contains(&"joint_pose")
        );

        // Excess angular speed blocks admission.
        let fast = qualified
            .qualify(
                &axes,
                &UniformFeedback { pos: 0.5, at: now },
                body_obs([0.0, 0.0, -1.0], [0.6, 0.0, 0.0]),
                None,
            )
            .unwrap();
        assert!(!fast.entry_ready());
        assert!(fast.blocked_by.contains(&"angular_speed"));

        // first_pose_only restricts admission strictly to pose 0.
        let mut first_only = gate.clone();
        first_only.first_pose_only = true;
        let q_first = QualifiedEntryGate::from_spec(&first_only, &axes).unwrap();
        let blocked_row1 = q_first
            .qualify(
                &axes,
                &UniformFeedback { pos: 0.5, at: now },
                body_obs([0.0, 0.0, -1.0], [0.0, 0.0, 0.0]),
                None,
            )
            .unwrap();
        assert!(!blocked_row1.entry_ready());

        // Non-finite input fails closed.
        assert!(
            qualified
                .qualify(
                    &axes,
                    &UniformFeedback {
                        pos: f64::NAN,
                        at: now,
                    },
                    body_obs([0.0, 0.0, -1.0], [0.0, 0.0, 0.0]),
                    None,
                )
                .is_err()
        );
    }

    #[test]
    fn omitted_joint_positions_default_to_onnx_home() {
        let axes = test_axes(0.35);
        let gate = EntryGate {
            poses: vec![EntryPoseSpec {
                seed: None,
                projected_gravity: [0.0, 0.0, -1.0],
                joint_positions_rad: None,
                reset_joint_targets_rad: None,
            }],
            first_pose_only: false,
            max_joint_error_rad: 0.05,
            joint_rmse_rad: None,
            gravity_error_rad: 0.2,
            angular_speed_rad_per_s: None,
        };
        let qualified = QualifiedEntryGate::from_spec(&gate, &axes).unwrap();
        let now = Instant::now();
        let ok = qualified
            .qualify(
                &axes,
                &UniformFeedback { pos: 0.34, at: now },
                body_obs([0.0, 0.0, -1.0], [0.0, 0.0, 0.0]),
                None,
            )
            .unwrap();
        assert!(ok.entry_ready(), "{ok:?}");
    }
}
