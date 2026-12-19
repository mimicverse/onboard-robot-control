// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pure-data policy configuration schemas (`EntryGate`, `SettlingLimits`,
//! `ReferenceTraversal`, `ReferenceProgramLimits`, and `ReflexSpec`) shared across
//! `onboard-robot-control-sdk`, `onboard-robot-control-policy`, `robot-core`,
//! `sim-launch`, and `onboard-deploy`.

use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::PI, io, time::Duration};

fn invalid_data(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// One qualified physical entry pose in body-joint coordinates.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntryPoseSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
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

impl EntryPosesFile {
    pub fn validate(&self) -> io::Result<()> {
        if self.schema_version != 1 {
            return Err(invalid_data("unsupported entry_poses schema_version"));
        }
        if self.poses.is_empty() {
            return Err(invalid_data("entry_poses file requires at least one pose"));
        }
        Ok(())
    }
}

/// Source-bound receiver handoff entry pose permitted ONLY when the declared `source_skill_id`
/// has just completed and settled.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffEntryPose {
    pub source_skill_id: String,
    pub pose: EntryPoseSpec,
}

/// Declarative entry admission gate shared by all policies.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntryGate {
    pub poses: Vec<EntryPoseSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub handoff_poses: Vec<HandoffEntryPose>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub first_pose_only: bool,
    pub max_joint_error_rad: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_rmse_rad: Option<f64>,
    pub gravity_error_rad: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angular_speed_rad_per_s: Option<f64>,
}

/// Feedback requirements for accepting a settled endpoint or receiver handoff.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SettlingLimits {
    pub stable_for: Duration,
    pub readiness_timeout: Duration,
    pub max_sample_gap: Duration,
    pub stable_sample_gap: Duration,
    pub gravity_error_rad: f64,
    pub angular_speed_rad_per_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_joint_error_rad: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_rmse_rad: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_joint_speed_rad_per_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_gravity_error_rad: Option<f64>,
}

impl SettlingLimits {
    pub fn qualify(self, period: Duration, max_stable_for: Option<Duration>) -> io::Result<Self> {
        let positive_opt = |value: Option<f64>| value.is_none_or(|v| v.is_finite() && v > 0.0);
        let positive_f32_opt = |value: Option<f64>| {
            value.is_none_or(|v| {
                let vf = v as f32;
                v.is_finite() && v > 0.0 && vf.is_finite() && vf > 0.0
            })
        };
        if self.stable_for.is_zero()
            || max_stable_for.is_some_and(|tail| self.stable_for > tail)
            || self.readiness_timeout.is_zero()
            || self.stable_sample_gap < period
            || self.max_sample_gap < self.stable_sample_gap
            || !(0.0..PI).contains(&self.gravity_error_rad)
            || self.gravity_error_rad == 0.0
            || self
                .hold_gravity_error_rad
                .is_some_and(|v| !v.is_finite() || v < self.gravity_error_rad || v >= PI)
            || self.angular_speed_rad_per_s <= 0.0
            || !self.angular_speed_rad_per_s.powi(2).is_finite()
            || !positive_opt(self.max_joint_error_rad)
            || !positive_opt(self.joint_rmse_rad)
            || !positive_f32_opt(self.max_joint_speed_rad_per_s)
        {
            return Err(invalid_data("invalid settling limits"));
        }
        Ok(self)
    }
}

/// Declarative traversal mode over a two-endpoint reference bank.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceTraversal {
    ForwardTrajectory,
    ReverseEndpointInterpolation,
}

/// Physical qualification bounds supplied by the target assembly for a reference-guided program.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceProgramLimits {
    pub entry_joint_error_rad: f64,
    pub entry_gravity_error_rad: f64,
    pub entry_angular_speed_rad_per_s: f64,
    pub tracking_gravity_error_rad: f64,
    pub tracking_angular_speed_rad_per_s: f64,
}

/// Timing and sensor-availability contract declared in a policy `safety_reflex` block.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexTimingSpec {
    pub sample_valid_ns: u64,
    pub max_slots: u32,
    #[serde(default)]
    pub unmeasured_velocity_joints: Vec<String>,
}

/// Upright arming envelope contract declared in a policy `safety_reflex` block.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexArmingSpec {
    pub gravity_target: [f64; 3],
    pub max_tilt_rad: f64,
    pub max_gyro_rad_s: f64,
    pub stable_ticks: u32,
}

/// Pure-physics fall trigger contract declared in a policy `safety_reflex` block.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexTriggerSpec {
    pub hard_tilt_rad: f64,
    pub min_tilt_rad: f64,
    pub lead_s: f64,
    pub pred_tilt_rad: f64,
    pub confirm_ticks: u32,
}

/// Post-takeover upright recovery settle contract declared in a policy `safety_reflex` block.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexSettleSpec {
    pub window_start_slot: u32,
    pub window_end_slot: u32,
    pub consecutive_ticks: u32,
    pub max_tilt_rad: f64,
    pub max_gyro_rad_s: f64,
    pub max_joint_err_rad: f64,
    pub stand_reference_rad: BTreeMap<String, f64>,
}

/// Declarative safety-reflex contract nested on `PolicyConfigEntry.safety_reflex`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexSpec {
    pub protocol: String,
    pub release_id: String,
    pub timing: ReflexTimingSpec,
    pub arming: ReflexArmingSpec,
    pub trigger: ReflexTriggerSpec,
    pub settle: ReflexSettleSpec,
}

impl ReflexSpec {
    pub fn validate(&self) -> io::Result<()> {
        if self.protocol.trim().is_empty() {
            return Err(invalid_data("reflex spec requires non-empty protocol"));
        }
        if self.timing.sample_valid_ns == 0 || self.timing.max_slots == 0 {
            return Err(invalid_data("reflex spec timing fields must be positive"));
        }
        let g = self.arming.gravity_target;
        let g_norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if !g.iter().all(|v| v.is_finite())
            || (g_norm - 1.0).abs() > 1e-3
            || !self.arming.max_tilt_rad.is_finite()
            || self.arming.max_tilt_rad <= 0.0
            || !self.arming.max_gyro_rad_s.is_finite()
            || self.arming.max_gyro_rad_s <= 0.0
            || self.arming.stable_ticks == 0
        {
            return Err(invalid_data("reflex spec arming thresholds invalid"));
        }
        if !self.trigger.hard_tilt_rad.is_finite()
            || !self.trigger.min_tilt_rad.is_finite()
            || !self.trigger.lead_s.is_finite()
            || !self.trigger.pred_tilt_rad.is_finite()
            || self.trigger.min_tilt_rad < 0.0
            || self.trigger.min_tilt_rad > self.trigger.hard_tilt_rad
            || self.trigger.lead_s < 0.0
            || self.trigger.pred_tilt_rad <= 0.0
            || self.trigger.confirm_ticks == 0
        {
            return Err(invalid_data("reflex spec trigger thresholds invalid"));
        }
        if self.settle.window_start_slot > self.settle.window_end_slot
            || self.settle.window_end_slot >= self.timing.max_slots
            || self.settle.consecutive_ticks == 0
            || !self.settle.max_tilt_rad.is_finite()
            || self.settle.max_tilt_rad <= 0.0
            || !self.settle.max_gyro_rad_s.is_finite()
            || self.settle.max_gyro_rad_s <= 0.0
            || !self.settle.max_joint_err_rad.is_finite()
            || self.settle.max_joint_err_rad <= 0.0
            || self.settle.stand_reference_rad.is_empty()
            || self
                .settle
                .stand_reference_rad
                .values()
                .any(|v| !v.is_finite())
        {
            return Err(invalid_data("reflex spec settle thresholds invalid"));
        }
        Ok(())
    }
}
