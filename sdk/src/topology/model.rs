// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Authoritative data types for resolved robot topology and physical joint limits (SSOT).

use crate::protocol::{MotionSnapshot, PlatformInfo};
use onboard_hardware_sdk::hal_rt::{GimbalAxis, MAX_BODY_JOINTS, MAX_GIMBAL_AXES};
use serde::{Deserialize, Serialize};

/// Default control loop frequency (Hz) when `topology.json` omits `control_hz`.
pub const DEFAULT_CONTROL_HZ: u32 = 50;
/// Tolerance (rad) when cross-checking local `f32`/`f64` limits against `PlatformInfo`.
pub const LIMIT_BINDING_EPS: f64 = 1e-5;

/// Verified body joint descriptor in canonical HAL assembly order (`0..N`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedBodyJoint {
    pub assembly_index: usize,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits_rad: Option<[f64; 2]>,
}

impl ResolvedBodyJoint {
    pub const fn min_rad(&self) -> Option<f64> {
        match self.limits_rad {
            Some([lo, _]) => Some(lo),
            None => None,
        }
    }

    pub const fn max_rad(&self) -> Option<f64> {
        match self.limits_rad {
            Some([_, hi]) => Some(hi),
            None => None,
        }
    }

    pub const fn limits_f32(&self) -> Option<[f32; 2]> {
        match self.limits_rad {
            Some([lo, hi]) => Some([lo as f32, hi as f32]),
            None => None,
        }
    }
}

/// Verified gimbal axis descriptor mapped to its canonical HAL role (`"yaw"`, `"pitch"`, `"roll"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedGimbalAxis {
    pub name: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits_rad: Option<[f64; 2]>,
}

impl ResolvedGimbalAxis {
    /// Returns the canonical hardware [`GimbalAxis`] for this axis's role.
    pub fn axis(&self) -> Option<GimbalAxis> {
        GimbalAxis::from_role(&self.role)
    }

    /// Returns the fixed HAL wire/array slot (`0 = yaw`, `1 = pitch`, `2 = roll`).
    pub fn slot(&self) -> Option<usize> {
        self.axis().map(GimbalAxis::slot)
    }

    pub const fn min_rad(&self) -> Option<f64> {
        match self.limits_rad {
            Some([lo, _]) => Some(lo),
            None => None,
        }
    }

    pub const fn max_rad(&self) -> Option<f64> {
        match self.limits_rad {
            Some([_, hi]) => Some(hi),
            None => None,
        }
    }

    pub const fn limits_f32(&self) -> Option<[f32; 2]> {
        match self.limits_rad {
            Some([lo, hi]) => Some([lo as f32, hi as f32]),
            None => None,
        }
    }
}

/// Fixed HAL-slot-indexed gimbal topology and limits (`0 = yaw`, `1 = pitch`, `2 = roll`),
/// never compacted across absent slots.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedGimbalConfig {
    pub axes: [Option<ResolvedGimbalAxis>; MAX_GIMBAL_AXES],
}

impl ResolvedGimbalConfig {
    /// Returns the declared [`ResolvedGimbalAxis`] for canonical HAL `axis`.
    pub fn axis(&self, axis: GimbalAxis) -> Option<&ResolvedGimbalAxis> {
        self.axes[axis.slot()].as_ref()
    }

    /// Iterates all declared gimbal axes in canonical HAL slot order (`Yaw = 0`, `Pitch = 1`, `Roll = 2`).
    pub fn axis_slots(&self) -> impl Iterator<Item = (GimbalAxis, &ResolvedGimbalAxis)> {
        GimbalAxis::ALL
            .into_iter()
            .filter_map(|axis| self.axes[axis.slot()].as_ref().map(|a| (axis, a)))
    }

    /// Returns true if at least one gimbal axis is declared.
    pub fn is_present(&self) -> bool {
        self.axes.iter().any(Option::is_some)
    }

    /// Returns the count of declared gimbal axes (`0..=MAX_GIMBAL_AXES`).
    pub fn axis_count(&self) -> usize {
        self.axes.iter().filter(|a| a.is_some()).count()
    }

    /// Returns true iff at least one gimbal axis is declared and every declared axis has limits.
    pub fn limits_complete(&self) -> bool {
        self.is_present() && self.axis_slots().all(|(_, a)| a.limits_rad.is_some())
    }

    /// Projects declared gimbal joint names into HAL-slot order `[yaw, pitch, roll]`.
    pub fn joint_names_by_slot(&self) -> [Option<String>; MAX_GIMBAL_AXES] {
        std::array::from_fn(|slot| self.axes[slot].as_ref().map(|a| a.name.clone()))
    }

    /// Projects declared gimbal limits (radians) into HAL-slot order `[yaw, pitch, roll]`.
    pub fn limits_rad_by_slot(&self) -> [Option<[f64; 2]>; MAX_GIMBAL_AXES] {
        std::array::from_fn(|slot| self.axes[slot].as_ref().and_then(|a| a.limits_rad))
    }

    /// Resolves a gimbal axis key (canonical role/alias or declared joint name) to its fixed HAL slot.
    pub fn resolve_axis_slot(&self, key: &str) -> Option<(GimbalAxis, &ResolvedGimbalAxis)> {
        if let Some(axis) = GimbalAxis::from_role(key)
            && let Some(spec) = self.axis(axis)
        {
            return Some((axis, spec));
        }
        self.axis_slots()
            .find(|(_, spec)| spec.role == key || spec.name == key)
    }

    /// Validates 3-axis head gimbal target radians against loaded physical limits using fixed HAL slots.
    pub fn check_target(&self, target_rad: [f32; MAX_GIMBAL_AXES]) -> Result<(), String> {
        for axis in GimbalAxis::ALL {
            let slot = axis.slot();
            let val = target_rad[slot];
            if !val.is_finite() {
                return Err(format!(
                    "gimbal axis {} (slot {slot}) target must be finite",
                    axis.as_str()
                ));
            }
            if let Some(spec) = self.axis(axis)
                && let Some([lo, hi]) = spec.limits_f32()
                && (val < lo || val > hi)
            {
                return Err(format!(
                    "gimbal axis '{}' ({}) target {:.4} rad outside [{:.4}, {:.4}] rad",
                    spec.name, spec.role, val, lo, hi
                ));
            }
        }
        Ok(())
    }
}

/// Optional hardware electrical & thermal protection thresholds parsed from `limits.json` (SSOT).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedElectricalLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_supply_voltage_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_min_supply_voltage_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_supply_voltage_v: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temperature_c: Option<i16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_phase_current_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fleet_current_a: Option<f64>,
}

/// Authoritative resolved platform topology and intersected physical joint limits loaded in a
/// single pass from canonical `topology.json` and optional `limits.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedPlatformTopology {
    pub body_joints: Vec<ResolvedBodyJoint>,
    pub gimbal: ResolvedGimbalConfig,
    pub control_hz: u32,
    /// Single-pass raw-byte SHA-256 of the loaded topology JSON.
    pub topology_sha256: [u8; 32],
    /// Single-pass raw-byte SHA-256 of the loaded limits JSON (when provided).
    pub limits_sha256: Option<[u8; 32]>,
    /// Optional electrical/thermal protection limits parsed from `limits.json` (`electrical_protection`).
    pub electrical_limits: Option<ResolvedElectricalLimits>,
}

impl ResolvedPlatformTopology {
    /// Returns body joint names in exact HAL assembly order.
    pub fn body_joint_names(&self) -> Vec<String> {
        self.body_joints.iter().map(|j| j.name.clone()).collect()
    }

    /// Returns all body joint `[min_rad, max_rad]` limits iff every body joint has limits.
    pub fn body_limits_rad(&self) -> Option<Vec<[f64; 2]>> {
        self.body_joints.iter().map(|j| j.limits_rad).collect()
    }

    /// Returns `[min_rad, max_rad]` for body joint `idx`, if available.
    pub fn body_joint_limit(&self, idx: usize) -> Option<[f64; 2]> {
        self.body_joints.get(idx).and_then(|j| j.limits_rad)
    }

    /// Returns `[min_rad, max_rad]` in `f32` for body joint `idx`, if available.
    pub fn body_joint_limit_f32(&self, idx: usize) -> Option<[f32; 2]> {
        self.body_joints
            .get(idx)
            .and_then(ResolvedBodyJoint::limits_f32)
    }

    /// Resolves a joint name strictly against declared body joints (never matches gimbal axes).
    pub fn resolve_body_joint_index(&self, joint_name: &str) -> Option<usize> {
        let trimmed = joint_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        self.body_joints
            .iter()
            .position(|j| j.name == trimmed)
            .filter(|&idx| idx < MAX_BODY_JOINTS)
    }

    /// Validates a single body joint target against loaded physical joint limits.
    pub fn check_body_joint_target(&self, idx: usize, target_rad: f32) -> Result<(), String> {
        if !target_rad.is_finite() {
            return Err("target_rad must be finite".into());
        }
        let Some(joint) = self.body_joints.get(idx) else {
            return Err(format!("body joint index {idx} out of topology bounds"));
        };
        if idx >= MAX_BODY_JOINTS {
            return Err(format!("body joint index {idx} out of topology bounds"));
        }
        if let Some([lo, hi]) = joint.limits_f32()
            && (target_rad < lo || target_rad > hi)
        {
            return Err(format!(
                "joint '{}' target {:.4} rad outside [{:.4}, {:.4}] rad",
                joint.name, target_rad, lo, hi
            ));
        }
        Ok(())
    }

    /// Validates 3-axis head gimbal target radians against loaded physical gimbal limits.
    pub fn check_gimbal_target(&self, target_rad: [f32; MAX_GIMBAL_AXES]) -> Result<(), String> {
        self.gimbal.check_target(target_rad)
    }

    /// Verifies that this loaded topology and limits match live `robot-core` [`PlatformInfo`]
    /// digests, body joint order, and physical `[min_rad, max_rad]` limits.
    pub fn verify_platform_info(
        &self,
        snap: &MotionSnapshot,
        info: &PlatformInfo,
    ) -> Result<(), String> {
        if info.boot_id != snap.boot_id {
            return Err("robot-core PlatformInfo boot_id disagrees with live snapshot".into());
        }
        if info.hal_boot_id != 0 && snap.hal_boot_id != 0 && info.hal_boot_id != snap.hal_boot_id {
            return Err("robot-core PlatformInfo hal_boot_id disagrees with live snapshot".into());
        }
        if info.topology_sha256 != [0u8; 32] && self.topology_sha256 != info.topology_sha256 {
            return Err(
                "local --topology SHA-256 disagrees with live robot-core topology_sha256".into(),
            );
        }
        if info.resolved_limits_sha256 != [0u8; 32]
            && self.limits_sha256 != Some(info.resolved_limits_sha256)
        {
            return Err(
                "local --limits SHA-256 disagrees with live robot-core resolved_limits_sha256"
                    .into(),
            );
        }
        if !info.body_joints.is_empty() {
            if info.body_joints.len() != self.body_joints.len() {
                return Err(format!(
                    "local topology body joint count ({}) disagrees with robot-core PlatformInfo ({})",
                    self.body_joints.len(),
                    info.body_joints.len()
                ));
            }
            for (idx, joint) in info.body_joints.iter().enumerate() {
                let local_joint = &self.body_joints[idx];
                if usize::from(joint.assembly_index) != idx || joint.name != local_joint.name {
                    return Err(format!(
                        "local topology body_joints[{idx}] ('{}') disagrees with robot-core PlatformInfo (idx={}, name='{}')",
                        local_joint.name, joint.assembly_index, joint.name
                    ));
                }
                match (joint.min_rad, joint.max_rad) {
                    (Some(c_lo), Some(c_hi)) => {
                        if !c_lo.is_finite() || !c_hi.is_finite() || c_lo >= c_hi {
                            return Err(format!(
                                "robot-core PlatformInfo body_joints[{idx}] ('{}') has invalid limits [{c_lo}, {c_hi}]",
                                joint.name
                            ));
                        }
                        let Some([l_lo, l_hi]) = local_joint.limits_rad else {
                            return Err(format!(
                                "local topology body_joints[{idx}] ('{}') missing limits required by robot-core PlatformInfo [{c_lo}, {c_hi}]",
                                joint.name
                            ));
                        };
                        if (l_lo - c_lo).abs() > LIMIT_BINDING_EPS
                            || (l_hi - c_hi).abs() > LIMIT_BINDING_EPS
                        {
                            return Err(format!(
                                "local topology body_joints[{idx}] ('{}') limits [{l_lo}, {l_hi}] disagree with robot-core PlatformInfo [{c_lo}, {c_hi}]",
                                joint.name
                            ));
                        }
                    }
                    (None, None) => {}
                    _ => {
                        return Err(format!(
                            "robot-core PlatformInfo body_joints[{idx}] ('{}') declares partial min_rad/max_rad",
                            joint.name
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Optional verification constraints passed into [`super::load_verified_topology_and_limits`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TopologyLoadOptions<'a> {
    /// Expected raw-byte SHA-256 of `topology_path` (enforced fail-closed when `Some`).
    pub expected_topology_sha256: Option<&'a [u8; 32]>,
    /// Expected raw-byte SHA-256 of `limits_path` (enforced when both `limits_path` and digest are `Some`).
    pub expected_limits_sha256: Option<&'a [u8; 32]>,
    /// Expected exact HAL-ordered body joint names (enforced fail-closed when `Some`).
    pub expected_body_joints: Option<&'a [String]>,
    /// When `true`, every body joint must have effective limits after loading topology + limits.
    pub require_body_limits: bool,
    /// When `true`, every declared gimbal axis must have effective limits after loading topology + limits.
    pub require_gimbal_limits: bool,
}
