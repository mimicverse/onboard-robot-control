// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pose/orientation entry admission gate and settling qualification limits.

use super::bind::Axis;
use crate::contract::{invalid, squared_norm, validate_finite_interval};
use onboard_robot_control_sdk::{BodyObservation, JointFeedback, PolicyStepError};
pub use onboard_robot_control_sdk::{
    EntryGate, EntryPoseSpec, EntryPosesFile, HandoffEntryPose, SettlingLimits,
};
use std::{collections::BTreeMap, f64::consts::PI, io};

/// Zero-allocation structured cause returned when an RT entry-pose check fails.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EntryGateMismatch {
    /// Body gravity tilt error exceeded `gravity_error_rad` (angles in tenths of a degree).
    GravityTilt {
        err_tenth_deg: u16,
        limit_tenth_deg: u16,
    },
    /// Worst body joint error exceeded `max_joint_error_rad` (angles in tenths of a degree).
    JointError {
        hal_index: u8,
        err_tenth_deg: u16,
        limit_tenth_deg: u16,
    },
    /// Whole-body joint RMSE exceeded `joint_rmse_rad` (angles in tenths of a degree).
    JointRmse {
        rmse_tenth_deg: u16,
        limit_tenth_deg: u16,
    },
    /// Body angular speed exceeded `angular_speed_rad_per_s` (in millirad/s).
    AngularSpeed {
        speed_mrad_s: u16,
        limit_mrad_s: u16,
    },
    /// Joint angle lies outside physical axis bounds.
    JointOutOfBounds { hal_index: u8 },
}

impl EntryGateMismatch {
    /// Formats a human-readable off-RT rejection message using optional topology joint name lookup.
    pub fn format_rejection_message(self, joint_name: Option<&str>) -> String {
        let base = "current robot posture does not match skill entry pose";
        match self {
            Self::GravityTilt {
                err_tenth_deg,
                limit_tenth_deg,
            } => format!(
                "{base} (gravity tilt {:.1} deg > {:.1} deg)",
                f64::from(err_tenth_deg) / 10.0,
                f64::from(limit_tenth_deg) / 10.0
            ),
            Self::JointError {
                hal_index,
                err_tenth_deg,
                limit_tenth_deg,
            } => {
                if let Some(name) = joint_name {
                    format!(
                        "{base} ({name} err {:.1} deg > {:.1} deg)",
                        f64::from(err_tenth_deg) / 10.0,
                        f64::from(limit_tenth_deg) / 10.0
                    )
                } else {
                    format!(
                        "{base} (joint #{hal_index} err {:.1} deg > {:.1} deg)",
                        f64::from(err_tenth_deg) / 10.0,
                        f64::from(limit_tenth_deg) / 10.0
                    )
                }
            }
            Self::JointRmse {
                rmse_tenth_deg,
                limit_tenth_deg,
            } => format!(
                "{base} (joint RMSE {:.1} deg > {:.1} deg)",
                f64::from(rmse_tenth_deg) / 10.0,
                f64::from(limit_tenth_deg) / 10.0
            ),
            Self::AngularSpeed {
                speed_mrad_s,
                limit_mrad_s,
            } => format!(
                "{base} (angular speed {:.2} rad/s > {:.2} rad/s)",
                f64::from(speed_mrad_s) / 1000.0,
                f64::from(limit_mrad_s) / 1000.0
            ),
            Self::JointOutOfBounds { hal_index } => match joint_name {
                Some(name) => format!("{base} ({name} out of physical bounds)"),
                None => format!("{base} (joint #{hal_index} out of physical bounds)"),
            },
        }
    }
}

#[inline]
fn rad_to_tenth_deg(rad: f64) -> u16 {
    (rad.abs().to_degrees() * 10.0)
        .round()
        .clamp(0.0, f64::from(u16::MAX)) as u16
}

/// Discriminated match index returned by [`QualifiedEntryGate::qualify_ready_with_handoff_rt`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MatchedEntryPose {
    Direct(usize),
    Handoff(usize),
}

#[derive(Clone, Debug)]
struct QualifiedEntryPose {
    projected_gravity: [f64; 3],
    joint_positions_rad: Vec<f64>,
    reset_joint_targets_rad: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
struct QualifiedHandoffPose {
    source_skill_id: String,
    source_policy_idx: Option<usize>,
    pose: QualifiedEntryPose,
}

#[derive(Clone, Debug)]
pub(crate) struct QualifiedEntryGate {
    poses: Vec<QualifiedEntryPose>,
    handoff_poses: Vec<QualifiedHandoffPose>,
    max_joint_error_rad: f64,
    joint_rmse_rad: Option<f64>,
    gravity_error_rad: f64,
    angular_speed_rad_per_s: Option<f64>,
}

pub(crate) fn normalize_gravity_rt(g: [f64; 3]) -> Result<[f64; 3], PolicyStepError> {
    let norm = squared_norm(g).sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(PolicyStepError::InvalidGravity);
    }
    Ok([g[0] / norm, g[1] / norm, g[2] / norm])
}

pub(crate) fn normalize_gravity(g: [f64; 3]) -> io::Result<[f64; 3]> {
    normalize_gravity_rt(g).map_err(PolicyStepError::into_io_error)
}

fn resolve_joint_map(
    map: &BTreeMap<String, f64>,
    axes: &[Axis],
    label: &str,
) -> io::Result<Vec<f64>> {
    if map.len() != axes.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "entry {label} must define all {} calibrated body joints",
                axes.len()
            ),
        ));
    }
    axes.iter()
        .map(|axis| {
            map.get(&axis.body)
                .copied()
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("entry {label} is missing finite joint {}", axis.body),
                    )
                })
        })
        .collect()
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

fn qualify_entry_pose(spec: &EntryPoseSpec, axes: &[Axis]) -> io::Result<QualifiedEntryPose> {
    let projected_gravity = normalize_gravity(spec.projected_gravity)?;
    let joint_positions_rad = match &spec.joint_positions_rad {
        Some(map) => resolve_joint_map(map, axes, "joint_positions_rad")?,
        None => axes.iter().map(|a| f64::from(a.home)).collect(),
    };
    let reset_joint_targets_rad = spec
        .reset_joint_targets_rad
        .as_ref()
        .map(|map| resolve_joint_map(map, axes, "reset_joint_targets_rad"))
        .transpose()?;
    Ok(QualifiedEntryPose {
        projected_gravity,
        joint_positions_rad,
        reset_joint_targets_rad,
    })
}

impl QualifiedEntryGate {
    pub(crate) fn from_spec(gate: &EntryGate, axes: &[Axis]) -> io::Result<Self> {
        if gate.poses.is_empty() || axes.is_empty() {
            return Err(invalid(
                "entry gate requires at least one qualified pose and axis",
            ));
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
            poses.push(qualify_entry_pose(spec, axes)?);
        }
        if gate.first_pose_only {
            poses.truncate(1);
        }
        let mut handoff_poses = Vec::with_capacity(gate.handoff_poses.len());
        for h in &gate.handoff_poses {
            if h.source_skill_id.trim().is_empty() || h.source_skill_id != h.source_skill_id.trim()
            {
                return Err(invalid(
                    "entry gate handoff_poses source_skill_id must be non-empty and trimmed",
                ));
            }
            handoff_poses.push(QualifiedHandoffPose {
                source_skill_id: h.source_skill_id.clone(),
                source_policy_idx: None,
                pose: qualify_entry_pose(&h.pose, axes)?,
            });
        }
        Ok(Self {
            poses,
            handoff_poses,
            max_joint_error_rad: gate.max_joint_error_rad,
            joint_rmse_rad: gate.joint_rmse_rad,
            gravity_error_rad: gate.gravity_error_rad,
            angular_speed_rad_per_s: gate.angular_speed_rad_per_s,
        })
    }

    pub(crate) fn from_single(
        projected_gravity: [f64; 3],
        joint_positions_rad: Vec<f64>,
        reset_joint_targets_rad: Option<Vec<f64>>,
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
        if joint_positions_rad.is_empty()
            || !joint_positions_rad.iter().all(|v| v.is_finite())
            || reset_joint_targets_rad.as_ref().is_some_and(|t| {
                t.len() != joint_positions_rad.len() || !t.iter().all(|v| v.is_finite())
            })
        {
            return Err(invalid(
                "entry pose positions must be finite and matching length",
            ));
        }
        Ok(Self {
            poses: vec![QualifiedEntryPose {
                projected_gravity: normalize_gravity(projected_gravity)?,
                joint_positions_rad,
                reset_joint_targets_rad,
            }],
            handoff_poses: Vec::new(),
            max_joint_error_rad,
            joint_rmse_rad: None,
            gravity_error_rad,
            angular_speed_rad_per_s,
        })
    }

    /// Resolves each declared `handoff_poses[i].source_skill_id` to its precompiled catalog
    /// policy slot index (`Option<usize>`) strictly off-RT so RT admission performs integer
    /// comparisons with zero string lookups or allocations.
    pub(crate) fn bind_handoff_sources(&mut self, resolve: impl Fn(&str) -> Option<usize>) {
        for handoff in &mut self.handoff_poses {
            handoff.source_policy_idx = resolve(&handoff.source_skill_id);
        }
    }

    pub(crate) fn primary_gravity(&self) -> [f64; 3] {
        self.poses[0].projected_gravity
    }

    pub(crate) fn primary_positions(&self) -> &[f64] {
        &self.poses[0].joint_positions_rad
    }

    pub(crate) const fn max_joint_error_rad(&self) -> f64 {
        self.max_joint_error_rad
    }

    pub(crate) const fn gravity_error_rad(&self) -> f64 {
        self.gravity_error_rad
    }

    pub(crate) const fn angular_speed_rad_per_s(&self) -> Option<f64> {
        self.angular_speed_rad_per_s
    }

    pub(crate) fn reset_targets(&self, matched: MatchedEntryPose) -> Option<&[f64]> {
        match matched {
            MatchedEntryPose::Direct(pose_index) => self
                .poses
                .get(pose_index)
                .and_then(|pose| pose.reset_joint_targets_rad.as_deref()),
            MatchedEntryPose::Handoff(handoff_index) => self
                .handoff_poses
                .get(handoff_index)
                .and_then(|h| h.pose.reset_joint_targets_rad.as_deref()),
        }
    }

    #[inline]
    fn score_pose_rt(
        &self,
        pose: &QualifiedEntryPose,
        axes: &[Axis],
        feedback: &dyn JointFeedback,
        gravity: [f64; 3],
        omega: f64,
    ) -> Result<Option<f64>, PolicyStepError> {
        let dot = (pose.projected_gravity[0] * gravity[0]
            + pose.projected_gravity[1] * gravity[1]
            + pose.projected_gravity[2] * gravity[2])
            .clamp(-1.0, 1.0);
        let gravity_err = dot.acos();
        if gravity_err > self.gravity_error_rad {
            return Ok(None);
        }
        let mut max_err = 0.0f64;
        let mut sq_sum = 0.0f64;
        for axis in axes {
            let hal_idx = axis.hal_index;
            let pos = feedback
                .sample(hal_idx)
                .ok_or(PolicyStepError::MissingObservation)?
                .position_rad;
            let e = (pose.joint_positions_rad[hal_idx] - pos).abs();
            if e > self.max_joint_error_rad {
                return Ok(None);
            }
            if e > max_err {
                max_err = e;
            }
            sq_sum += e * e;
        }
        let rmse = (sq_sum / axes.len() as f64).sqrt();
        if self.joint_rmse_rad.is_some_and(|limit| rmse > limit) {
            return Ok(None);
        }
        let mut score =
            (max_err / self.max_joint_error_rad).max(gravity_err / self.gravity_error_rad);
        if let Some(rmse_limit) = self.joint_rmse_rad {
            score = score.max(rmse / rmse_limit);
        }
        if let Some(omega_limit) = self.angular_speed_rad_per_s {
            score = score.max(omega / omega_limit);
        }
        Ok(Some(score))
    }

    /// Zero-allocation RT entry check returning the best matching ready pose (if any).
    ///
    /// Direct starts (`completed_source_policy_idx == None`) check `poses` ONLY; handoff starts
    /// (`Some(src_idx)`) ALSO admit matching source-bound `handoff_poses` whose resolved
    /// `source_policy_idx == Some(src_idx)`.
    pub(crate) fn qualify_ready_with_handoff_rt(
        &self,
        axes: &[Axis],
        feedback: &dyn JointFeedback,
        body: BodyObservation,
        completed_source_policy_idx: Option<usize>,
    ) -> Result<Option<MatchedEntryPose>, PolicyStepError> {
        let axis_count = axes.len();
        if feedback.joint_count() != axis_count {
            return Err(PolicyStepError::JointCountMismatch);
        }
        let gravity = normalize_gravity_rt(body.projected_gravity)?;
        let omega_sq = squared_norm(body.angular_velocity_rad_per_s);
        if !omega_sq.is_finite() {
            return Err(PolicyStepError::InvalidAngularVelocity);
        }
        let omega = omega_sq.sqrt();
        if self
            .angular_speed_rad_per_s
            .is_some_and(|limit| omega > limit)
        {
            return Ok(None);
        }
        for axis in axes {
            let sample = feedback
                .sample(axis.hal_index)
                .ok_or(PolicyStepError::MissingObservation)?;
            if sample.joint != axis.body || !sample.position_rad.is_finite() {
                return Err(PolicyStepError::JointLayoutMismatch);
            }
            if axis
                .bounds
                .is_some_and(|[lo, hi]| sample.position_rad < lo || sample.position_rad > hi)
            {
                return Ok(None);
            }
        }
        let mut best: Option<(f64, MatchedEntryPose)> = None;
        for (pose_index, pose) in self.poses.iter().enumerate() {
            if let Some(score) = self.score_pose_rt(pose, axes, feedback, gravity, omega)?
                && best.is_none_or(|(best_score, _)| score < best_score)
            {
                best = Some((score, MatchedEntryPose::Direct(pose_index)));
            }
        }
        if let Some(src_idx) = completed_source_policy_idx {
            for (handoff_index, handoff) in self.handoff_poses.iter().enumerate() {
                if handoff.source_policy_idx != Some(src_idx) {
                    continue;
                }
                if let Some(score) =
                    self.score_pose_rt(&handoff.pose, axes, feedback, gravity, omega)?
                    && best.is_none_or(|(best_score, _)| score < best_score)
                {
                    best = Some((score, MatchedEntryPose::Handoff(handoff_index)));
                }
            }
        }
        Ok(best.map(|(_, matched)| matched))
    }

    /// Zero-allocation RT diagnosis of the primary entry-pose mismatch after admission returns `None`.
    pub(crate) fn diagnose_mismatch_rt(
        &self,
        axes: &[Axis],
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Option<EntryGateMismatch> {
        let gravity = normalize_gravity_rt(body.projected_gravity).ok()?;
        let omega_sq = squared_norm(body.angular_velocity_rad_per_s);
        if !omega_sq.is_finite() {
            return None;
        }
        let omega = omega_sq.sqrt();
        if let Some(limit) = self.angular_speed_rad_per_s
            && omega > limit
        {
            return Some(EntryGateMismatch::AngularSpeed {
                speed_mrad_s: (omega * 1000.0).round().clamp(0.0, f64::from(u16::MAX)) as u16,
                limit_mrad_s: (limit * 1000.0).round().clamp(0.0, f64::from(u16::MAX)) as u16,
            });
        }
        for axis in axes {
            let sample = feedback.sample(axis.hal_index)?;
            if axis
                .bounds
                .is_some_and(|[lo, hi]| sample.position_rad < lo || sample.position_rad > hi)
            {
                return Some(EntryGateMismatch::JointOutOfBounds {
                    hal_index: axis.hal_index as u8,
                });
            }
        }
        let pose = self.poses.first()?;
        let dot = (pose.projected_gravity[0] * gravity[0]
            + pose.projected_gravity[1] * gravity[1]
            + pose.projected_gravity[2] * gravity[2])
            .clamp(-1.0, 1.0);
        let gravity_err = dot.acos();
        if gravity_err > self.gravity_error_rad {
            return Some(EntryGateMismatch::GravityTilt {
                err_tenth_deg: rad_to_tenth_deg(gravity_err),
                limit_tenth_deg: rad_to_tenth_deg(self.gravity_error_rad),
            });
        }
        let mut worst_err = 0.0f64;
        let mut worst_idx = 0u8;
        let mut sq_sum = 0.0f64;
        for axis in axes {
            let pos = feedback.sample(axis.hal_index)?.position_rad;
            let e = (pose.joint_positions_rad[axis.hal_index] - pos).abs();
            if e > worst_err {
                worst_err = e;
                worst_idx = axis.hal_index as u8;
            }
            sq_sum += e * e;
        }
        if worst_err > self.max_joint_error_rad {
            return Some(EntryGateMismatch::JointError {
                hal_index: worst_idx,
                err_tenth_deg: rad_to_tenth_deg(worst_err),
                limit_tenth_deg: rad_to_tenth_deg(self.max_joint_error_rad),
            });
        }
        let rmse = (sq_sum / axes.len().max(1) as f64).sqrt();
        if let Some(limit) = self.joint_rmse_rad
            && rmse > limit
        {
            return Some(EntryGateMismatch::JointRmse {
                rmse_tenth_deg: rad_to_tenth_deg(rmse),
                limit_tenth_deg: rad_to_tenth_deg(limit),
            });
        }
        None
    }

    /// Zero-allocation RT direct entry check (evaluates canonical `poses` ONLY).
    #[cfg(feature = "test-support")]
    pub(crate) fn qualify_ready_rt(
        &self,
        axes: &[Axis],
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Result<Option<MatchedEntryPose>, PolicyStepError> {
        self.qualify_ready_with_handoff_rt(axes, feedback, body, None)
    }
}

/// Pre-compiled, zero-allocation RT entry gate bound directly to HAL body joint topology
/// (shared by `safety_reflex` policies and cold config validation).
#[derive(Clone, Debug)]
pub struct CompiledEntryGate {
    axes: Vec<Axis>,
    gate: QualifiedEntryGate,
}

impl CompiledEntryGate {
    pub fn from_body_topology(
        spec: &EntryGate,
        body_joints: &[String],
        body_limits: Option<&[[f64; 2]]>,
        default_positions: Option<&[f32]>,
    ) -> io::Result<Self> {
        if body_joints.is_empty() {
            return Err(invalid("entry gate requires at least one body joint"));
        }
        if let Some(limits) = body_limits
            && limits.len() != body_joints.len()
        {
            return Err(invalid(
                "entry gate body_limits length differs from body_joints",
            ));
        }
        let mut axes = Vec::with_capacity(body_joints.len());
        for (idx, name) in body_joints.iter().enumerate() {
            let bounds = match body_limits {
                Some(limits) => {
                    let valid = validate_finite_interval(limits[idx]).ok_or_else(|| {
                        invalid("entry gate body_limits must be finite with min < max")
                    })?;
                    Some(valid)
                }
                None => None,
            };
            let home = default_positions
                .and_then(|pos| pos.get(idx).copied())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            axes.push(Axis {
                hal_index: idx,
                body: name.clone(),
                position: idx,
                velocity: idx,
                action: idx,
                home,
                offset: 0.0,
                scale: 1.0,
                bounds,
                handoff_target: None,
            });
        }
        let gate = QualifiedEntryGate::from_spec(spec, &axes)?;
        Ok(Self { axes, gate })
    }

    pub fn primary_gravity(&self) -> [f64; 3] {
        self.gate.primary_gravity()
    }

    pub fn primary_positions(&self) -> &[f64] {
        self.gate.primary_positions()
    }

    pub const fn max_joint_error_rad(&self) -> f64 {
        self.gate.max_joint_error_rad()
    }

    pub const fn gravity_error_rad(&self) -> f64 {
        self.gate.gravity_error_rad()
    }

    pub const fn angular_speed_rad_per_s(&self) -> Option<f64> {
        self.gate.angular_speed_rad_per_s()
    }

    pub fn bind_handoff_sources(&mut self, resolve: impl Fn(&str) -> Option<usize>) {
        self.gate.bind_handoff_sources(resolve);
    }

    pub fn check_entry_ready_with_handoff_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
        completed_source_policy_idx: Option<usize>,
    ) -> Result<bool, PolicyStepError> {
        Ok(self
            .gate
            .qualify_ready_with_handoff_rt(&self.axes, feedback, body, completed_source_policy_idx)?
            .is_some())
    }

    pub fn check_entry_ready_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Result<bool, PolicyStepError> {
        self.check_entry_ready_with_handoff_rt(feedback, body, None)
    }

    pub fn diagnose_entry_mismatch_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Option<EntryGateMismatch> {
        self.gate.diagnose_mismatch_rt(&self.axes, feedback, body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_robot_control_sdk::Sample;
    use std::time::Duration;

    struct StaticFb([f64; 2]);
    impl JointFeedback for StaticFb {
        fn joint_count(&self) -> usize {
            2
        }
        fn sample(&self, index: usize) -> Option<Sample<'_>> {
            let names = ["j0", "j1"];
            self.0.get(index).map(|&pos| Sample {
                joint: names[index],
                position_rad: pos,
                velocity_rad_per_s: Some(0.0),
                first_observed_ns: 1,
                last_observed_ns: 1,
            })
        }
    }

    #[test]
    fn handoff_poses_require_matching_source_idx_and_settling_rejects_f32_inf() {
        let joints = vec!["j0".to_owned(), "j1".to_owned()];
        let limits = vec![[-1.5, 1.5]; 2];
        let gate = EntryGate {
            poses: vec![EntryPoseSpec {
                seed: None,
                projected_gravity: [0.0, 0.0, -1.0],
                joint_positions_rad: Some(BTreeMap::from([("j0".into(), 0.0), ("j1".into(), 0.0)])),
                reset_joint_targets_rad: None,
            }],
            handoff_poses: vec![HandoffEntryPose {
                source_skill_id: "bipedal_to_quadrupedal".into(),
                pose: EntryPoseSpec {
                    seed: None,
                    projected_gravity: [0.0, 0.0, -1.0],
                    joint_positions_rad: Some(BTreeMap::from([
                        ("j0".into(), 0.9),
                        ("j1".into(), 0.9),
                    ])),
                    reset_joint_targets_rad: None,
                },
            }],
            first_pose_only: true,
            max_joint_error_rad: 0.1,
            joint_rmse_rad: None,
            gravity_error_rad: 0.2,
            angular_speed_rad_per_s: Some(0.5),
        };
        let mut compiled =
            CompiledEntryGate::from_body_topology(&gate, &joints, Some(&limits), None).unwrap();
        compiled.bind_handoff_sources(|id| (id == "bipedal_to_quadrupedal").then_some(3));
        let body = BodyObservation {
            angular_velocity_rad_per_s: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            orientation_wxyz: None,
            first_observed_ns: 1,
            last_observed_ns: 1,
        };
        let handoff_fb = StaticFb([0.9, 0.9]);
        assert_eq!(
            compiled.check_entry_ready_with_handoff_rt(&handoff_fb, body, None),
            Ok(false)
        );
        assert_eq!(
            compiled.check_entry_ready_with_handoff_rt(&handoff_fb, body, Some(1)),
            Ok(false)
        );
        assert_eq!(
            compiled.check_entry_ready_with_handoff_rt(&handoff_fb, body, Some(3)),
            Ok(true)
        );

        let inf_settling = SettlingLimits {
            stable_for: Duration::from_millis(40),
            readiness_timeout: Duration::from_millis(500),
            max_sample_gap: Duration::from_millis(100),
            stable_sample_gap: Duration::from_millis(40),
            gravity_error_rad: 0.25,
            angular_speed_rad_per_s: 0.6,
            max_joint_error_rad: None,
            joint_rmse_rad: None,
            max_joint_speed_rad_per_s: Some(1e300_f64),
            hold_gravity_error_rad: None,
        };
        assert_eq!(
            inf_settling
                .qualify(Duration::from_millis(20), None)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }
}
