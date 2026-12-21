// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Declarative safety-reflex specification structs and verified bound axis masks.

use crate::contract::{
    MAX_MAILBOX_ACTION_WORDS, ReflexFrameLayout, intersect_finite_intervals, invalid,
    validate_finite_interval, validate_finite_interval_f32,
};
use onboard_robot_control_sdk::{MAX_BODY_JOINTS, MAX_GIMBAL_AXES};
pub use onboard_robot_control_sdk::{
    ReflexArmingSpec, ReflexSettleSpec, ReflexSpec, ReflexTimingSpec, ReflexTriggerSpec,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    sync::Arc,
};

const _: () = assert!(MAX_BODY_JOINTS <= u32::BITS as usize);
const _: () = assert!(MAX_GIMBAL_AXES <= u8::BITS as usize);

/// Platform target slot bound by exact joint name from ONNX `joint_names`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReflexAxisTarget {
    Body(usize),
    Gimbal(usize),
}

/// Pre-bound, zero-allocation axis metadata derived from ONNX metadata intersected with platform limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundReflexAxis {
    pub target: ReflexAxisTarget,
    pub sensor_center: f32,
    pub sensor_inv_scale: f32,
    pub target_lo: f32,
    pub target_hi: f32,
    pub vel_unmeasured: bool,
    pub stand_ref_rad: Option<f32>,
}

/// Verified bound reflex axes paired with precomputed physical body and gimbal bitmasks.
///
/// Computed once during axis binding and carried through `ValidatedSafetyReflex`,
/// `RegisteredPolicy`, `RobotKernel::new`, and `FallReflexRuntime::new` so sparse body bindings
/// (e.g. joints 0 & 3 -> `0b1001`) are never miscomputed from `action_words`.
#[derive(Clone, Debug)]
pub struct BoundReflexAxes {
    axes: Arc<[BoundReflexAxis]>,
    body_mask: u64,
    gimbal_mask: u8,
}

impl BoundReflexAxes {
    pub fn from_axes(axes: Arc<[BoundReflexAxis]>) -> io::Result<Self> {
        if axes.is_empty() || axes.len() > MAX_MAILBOX_ACTION_WORDS {
            return Err(invalid(
                "safety reflex axis count must be non-empty and within mailbox capacity",
            ));
        }
        let mut body_mask = 0u64;
        let mut gimbal_mask = 0u8;
        for axis in axes.iter() {
            match axis.target {
                ReflexAxisTarget::Body(idx) => {
                    if idx >= MAX_BODY_JOINTS {
                        return Err(invalid("safety reflex body axis index out of bounds"));
                    }
                    let bit = 1u64 << idx;
                    if (body_mask & bit) != 0 {
                        return Err(invalid("duplicate body axis target in BoundReflexAxes"));
                    }
                    body_mask |= bit;
                }
                ReflexAxisTarget::Gimbal(slot) => {
                    if slot >= MAX_GIMBAL_AXES {
                        return Err(invalid("safety reflex gimbal axis index out of bounds"));
                    }
                    let bit = 1u8 << slot;
                    if (gimbal_mask & bit) != 0 {
                        return Err(invalid("duplicate gimbal axis target in BoundReflexAxes"));
                    }
                    gimbal_mask |= bit;
                }
            }
        }
        if body_mask == 0 {
            return Err(invalid("safety reflex must bind at least one body joint"));
        }
        Ok(Self {
            axes,
            body_mask,
            gimbal_mask,
        })
    }

    pub fn as_slice(&self) -> &[BoundReflexAxis] {
        &self.axes
    }

    pub fn len(&self) -> usize {
        self.axes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.axes.is_empty()
    }

    pub const fn body_mask(&self) -> u64 {
        self.body_mask
    }

    pub const fn body_mask_u32(&self) -> u32 {
        self.body_mask as u32
    }

    pub const fn gimbal_mask(&self) -> u8 {
        self.gimbal_mask
    }
}

/// Borrowed per-axis ONNX metadata grouped for safety-reflex joint binding.
#[derive(Clone, Copy)]
pub(super) struct ReflexAxisMetadata<'a> {
    pub joint_names: &'a [String],
    pub phys_lo: &'a [f64],
    pub phys_hi: &'a [f64],
    pub tgt_lo: &'a [f64],
    pub tgt_hi: &'a [f64],
}

struct ValidatedReflexMapping<'a> {
    seen_onnx: BTreeSet<&'a str>,
    active_mapping: Option<&'a BTreeMap<String, String>>,
}

fn validate_reflex_joint_mapping<'a>(
    joint_names: &'a [String],
    joint_mapping: Option<&'a BTreeMap<String, String>>,
) -> io::Result<ValidatedReflexMapping<'a>> {
    let mut seen_onnx = BTreeSet::new();
    for name in joint_names {
        if name.trim().is_empty() || !seen_onnx.insert(name.as_str()) {
            return Err(invalid(
                "reflex ONNX joint_names contains empty or duplicate entries",
            ));
        }
    }
    let active_mapping = joint_mapping.filter(|map| !map.is_empty());
    if let Some(map) = active_mapping {
        if map.len() != joint_names.len() {
            return Err(invalid(
                "reflex joint_mapping length differs from ONNX joint_names",
            ));
        }
        let mut seen_platform = BTreeSet::new();
        for (model_joint, platform_joint) in map {
            if !seen_onnx.contains(model_joint.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "reflex joint_mapping references unknown ONNX model joint {model_joint}"
                    ),
                ));
            }
            if platform_joint.trim().is_empty() || !seen_platform.insert(platform_joint.as_str()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "reflex joint_mapping maps empty or duplicate platform joint {platform_joint}"
                    ),
                ));
            }
        }
    }
    Ok(ValidatedReflexMapping {
        seen_onnx,
        active_mapping,
    })
}

/// Binds safety-reflex ONNX joints to platform body/gimbal slots, honoring optional non-empty
/// `joint_mapping` (`model_joint -> platform_joint`) and intersecting physical command limits.
pub(super) fn bind_reflex_axes(
    model: ReflexAxisMetadata<'_>,
    spec: &ReflexSpec,
    body_joints: &[String],
    body_limits: &[[f64; 2]],
    gimbal_joints: &[Option<String>],
    gimbal_limits: &[Option<[f64; 2]>],
    joint_mapping: Option<&BTreeMap<String, String>>,
) -> io::Result<BoundReflexAxes> {
    if body_joints.len() != body_limits.len() || gimbal_joints.len() != gimbal_limits.len() {
        return Err(invalid("platform joint names and limits length mismatch"));
    }
    let unmeasured: BTreeSet<&str> = spec
        .timing
        .unmeasured_velocity_joints
        .iter()
        .map(String::as_str)
        .collect();
    let ValidatedReflexMapping {
        seen_onnx,
        active_mapping,
    } = validate_reflex_joint_mapping(model.joint_names, joint_mapping)?;
    let mut axes = Vec::with_capacity(model.joint_names.len());
    for (idx, name) in model.joint_names.iter().enumerate() {
        let Some([p_lo, p_hi]) = validate_finite_interval([model.phys_lo[idx], model.phys_hi[idx]])
        else {
            return Err(invalid(
                "reflex ONNX physical_lower_rad >= physical_upper_rad",
            ));
        };
        let platform_name = match active_mapping {
            Some(map) => map.get(name.as_str()).map(String::as_str).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("reflex joint_mapping missing ONNX model joint {name}"),
                )
            })?,
            None => name.as_str(),
        };
        let (target, plat_lim) = if let Some(b_idx) =
            body_joints.iter().position(|n| n == platform_name)
        {
            (ReflexAxisTarget::Body(b_idx), body_limits[b_idx])
        } else if let Some(g_idx) = gimbal_joints
            .iter()
            .position(|slot| slot.as_deref() == Some(platform_name))
        {
            let Some(lim) = gimbal_limits[g_idx] else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "reflex gimbal joint {name}->{platform_name} missing authoritative platform physical limits"
                    ),
                ));
            };
            (ReflexAxisTarget::Gimbal(g_idx), lim)
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "reflex ONNX joint {name}->{platform_name} not present in platform topology"
                ),
            ));
        };
        let Some([target_lo, target_hi]) =
            intersect_finite_intervals([model.tgt_lo[idx], model.tgt_hi[idx]], plat_lim)
                .and_then(validate_finite_interval_f32)
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "reflex joint {name}->{platform_name} intersected command limit range is empty"
                ),
            ));
        };
        let center = 0.5 * (p_lo + p_hi);
        let half_span = 0.5 * (p_hi - p_lo);
        axes.push(BoundReflexAxis {
            target,
            sensor_center: center as f32,
            sensor_inv_scale: (1.0 / half_span) as f32,
            target_lo,
            target_hi,
            vel_unmeasured: unmeasured.contains(name.as_str()),
            stand_ref_rad: spec.settle.stand_reference_rad.get(name).map(|&v| v as f32),
        });
    }
    for u in &spec.timing.unmeasured_velocity_joints {
        if !seen_onnx.contains(u.as_str()) {
            return Err(invalid(
                "reflex unmeasured_velocity_joints references unknown ONNX joint",
            ));
        }
    }
    for k in spec.settle.stand_reference_rad.keys() {
        if !seen_onnx.contains(k.as_str()) {
            return Err(invalid(
                "reflex stand_reference_rad references unknown ONNX joint",
            ));
        }
    }
    BoundReflexAxes::from_axes(Arc::from(axes))
}

/// Immutable tensor and normalization layout derived directly from ONNX metadata and graph shapes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflexLayout {
    pub history_len: usize,
    pub frame_dim: usize,
    pub axis_count: usize,
    pub frame_layout: ReflexFrameLayout,
    pub period_ns: u64,
    pub gyro_scale_rad_s: f32,
    pub velocity_scale_rad_s: f32,
    pub has_remaining_slot: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_spec(stand_ref: BTreeMap<String, f64>, unmeasured: Vec<String>) -> ReflexSpec {
        ReflexSpec {
            protocol: "test.reflex.v1".into(),
            release_id: "r1".into(),
            timing: ReflexTimingSpec {
                sample_valid_ns: 40_000_000,
                max_slots: 10,
                unmeasured_velocity_joints: unmeasured,
            },
            arming: ReflexArmingSpec {
                gravity_target: [0.0, 0.0, -1.0],
                max_tilt_rad: 0.25,
                max_gyro_rad_s: 1.5,
                stable_ticks: 2,
            },
            trigger: ReflexTriggerSpec {
                hard_tilt_rad: 0.45,
                min_tilt_rad: 0.15,
                lead_s: 0.1,
                pred_tilt_rad: 0.4,
                confirm_ticks: 1,
            },
            settle: ReflexSettleSpec {
                window_start_slot: 2,
                window_end_slot: 8,
                consecutive_ticks: 2,
                max_tilt_rad: 0.3,
                max_gyro_rad_s: 0.5,
                max_joint_err_rad: 0.3,
                stand_reference_rad: stand_ref,
            },
        }
    }

    #[test]
    fn reflex_joint_mapping_binds_renamed_body_and_gimbal_axes_and_rejects_invalid_maps() {
        let onnx_names = vec!["m_hip".to_owned(), "m_pitch".to_owned()];
        let phys_lo = [-1.5, -0.5];
        let phys_hi = [1.5, 0.5];
        let tgt_lo = [-1.2, -0.4];
        let tgt_hi = [1.2, 0.4];
        let body_joints = vec!["plat_hip_0".to_owned(), "plat_knee_1".to_owned()];
        let body_limits = [[-0.8, 0.9], [-1.0, 1.0]];
        let gimbal_joints = [None, Some("plat_head_pitch".to_owned()), None];
        let gimbal_limits = [None, Some([-0.25, 0.3]), None];
        let spec = test_spec(
            BTreeMap::from([("m_hip".to_owned(), 0.1)]),
            vec!["m_pitch".to_owned()],
        );

        let model = ReflexAxisMetadata {
            joint_names: &onnx_names,
            phys_lo: &phys_lo,
            phys_hi: &phys_hi,
            tgt_lo: &tgt_lo,
            tgt_hi: &tgt_hi,
        };

        assert!(
            bind_reflex_axes(
                model,
                &spec,
                &body_joints,
                &body_limits,
                &gimbal_joints,
                &gimbal_limits,
                None,
            )
            .is_err()
        );
        let empty = BTreeMap::new();
        assert!(
            bind_reflex_axes(
                model,
                &spec,
                &body_joints,
                &body_limits,
                &gimbal_joints,
                &gimbal_limits,
                Some(&empty),
            )
            .is_err()
        );

        let mapping = BTreeMap::from([
            ("m_hip".to_owned(), "plat_hip_0".to_owned()),
            ("m_pitch".to_owned(), "plat_head_pitch".to_owned()),
        ]);
        let bound = bind_reflex_axes(
            model,
            &spec,
            &body_joints,
            &body_limits,
            &gimbal_joints,
            &gimbal_limits,
            Some(&mapping),
        )
        .unwrap();
        assert_eq!(bound.as_slice()[0].target, ReflexAxisTarget::Body(0));
        assert!((bound.as_slice()[0].target_lo + 0.8).abs() < 1e-6);
        assert!((bound.as_slice()[0].target_hi - 0.9).abs() < 1e-6);
        assert_eq!(bound.as_slice()[0].stand_ref_rad, Some(0.1));
        assert_eq!(bound.as_slice()[1].target, ReflexAxisTarget::Gimbal(1));
        assert!((bound.as_slice()[1].target_lo + 0.25).abs() < 1e-6);
        assert!((bound.as_slice()[1].target_hi - 0.3).abs() < 1e-6);
        assert!(bound.as_slice()[1].vel_unmeasured);

        for bad_map in [
            BTreeMap::from([
                ("m_hip".to_owned(), "plat_hip_0".to_owned()),
                ("m_pitch".to_owned(), "plat_hip_0".to_owned()),
            ]),
            BTreeMap::from([("m_hip".to_owned(), "plat_hip_0".to_owned())]),
            BTreeMap::from([
                ("m_hip".to_owned(), "plat_hip_0".to_owned()),
                ("unknown_model".to_owned(), "plat_head_pitch".to_owned()),
            ]),
            BTreeMap::from([
                ("m_hip".to_owned(), "plat_hip_0".to_owned()),
                ("m_pitch".to_owned(), "nonexistent_plat".to_owned()),
            ]),
        ] {
            assert_eq!(
                bind_reflex_axes(
                    model,
                    &spec,
                    &body_joints,
                    &body_limits,
                    &gimbal_joints,
                    &gimbal_limits,
                    Some(&bad_map),
                )
                .unwrap_err()
                .kind(),
                io::ErrorKind::InvalidData
            );
        }
        assert_eq!(
            bind_reflex_axes(
                model,
                &spec,
                &body_joints,
                &body_limits,
                &gimbal_joints,
                &[None, None, None],
                Some(&mapping),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
    }
}
