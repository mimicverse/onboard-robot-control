// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Dynamic-axis joint binding.

use crate::contract::{PolicyIoContract, invalid, parse_csv_f32, validate_finite_interval};
use ort::session::ModelMetadata;
use std::{collections::BTreeMap, io};

/// A model joint and its calibrated body joint, in body order.
pub struct Joint<'a> {
    pub model_joint: &'a str,
    pub body_joint: &'a str,
}

/// The effective calibrated goal limits for one axis in body order.
pub struct JointGoalRange<'a> {
    pub body_joint: &'a str,
    pub limits_rad: [f64; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct Axis {
    /// Explicit HAL assembly slot index (`0..joint_names.len()`) bound to `body`.
    pub hal_index: usize,
    pub body: String,
    pub position: usize,
    pub velocity: usize,
    pub action: usize,
    pub home: f32,
    pub offset: f32,
    pub scale: f32,
    pub bounds: Option<[f64; 2]>,
    pub handoff_target: Option<f64>,
}

impl Axis {
    /// Computes joint position relative to model `home`.
    #[inline]
    pub(crate) fn relative_position(&self, position_rad: f64) -> f64 {
        position_rad - f64::from(self.home)
    }

    /// Inverts a physical joint target back into raw policy action space.
    #[inline]
    pub(crate) fn invert_action(&self, target_rad: f64) -> f64 {
        (target_rad - f64::from(self.offset)) / f64::from(self.scale)
    }
}

pub(crate) fn bind_axes(
    contract: &PolicyIoContract,
    joints: &[Joint<'_>],
    metadata: &ModelMetadata<'_>,
) -> io::Result<Vec<Axis>> {
    let count = contract.axis_count();
    if joints.len() != count {
        return Err(invalid("joint binding count differs from PolicyIoContract"));
    }
    let home = model_vector(metadata, "default_joint_pos", count, false)?;
    let offset = model_vector(metadata, "action_offset", count, false)?;
    let scale = model_vector(metadata, "action_scale", count, true)?;
    if scale.contains(&0.0) {
        return Err(invalid("policy model action scale contains zero"));
    }
    let bounds_key = "position_target_limits_rad";
    let invalid_bounds = || invalid("invalid policy model position target bounds");
    let mut bounds: BTreeMap<String, [f64; 2]> = BTreeMap::new();
    let keys = metadata.custom_keys().map_err(io::Error::other)?;
    if keys.iter().any(|key| key == bounds_key) {
        let value = metadata.custom(bounds_key).ok_or_else(invalid_bounds)?;
        bounds = serde_json::from_str(&value).map_err(|_| invalid_bounds())?;
    }
    if bounds.iter().any(|(name, range)| {
        !contract.action_joints.contains(name) || validate_finite_interval(*range).is_none()
    }) {
        return Err(invalid_bounds());
    }

    let mut used_pos = vec![false; count];
    let mut used_vel = vec![false; count];
    let mut used_act = vec![false; count];
    let mut bound = Vec::with_capacity(count);
    for (index, joint) in joints.iter().enumerate() {
        if joint.body_joint.trim().is_empty()
            || joint.model_joint.trim().is_empty()
            || joint.model_joint.contains(',')
            || joints[..index]
                .iter()
                .any(|prior| prior.body_joint == joint.body_joint)
        {
            return Err(invalid("invalid policy model or body joint identity"));
        }
        let pos_idx = find_unique(&contract.position_joints, &mut used_pos, joint.model_joint)?;
        let vel_idx = find_unique(&contract.velocity_joints, &mut used_vel, joint.model_joint)?;
        let act_idx = find_unique(&contract.action_joints, &mut used_act, joint.model_joint)?;
        bound.push(Axis {
            hal_index: index,
            body: joint.body_joint.into(),
            position: pos_idx,
            velocity: vel_idx,
            action: act_idx,
            home: home[act_idx],
            offset: offset[act_idx],
            scale: scale[act_idx],
            bounds: bounds.get(joint.model_joint).copied(),
            handoff_target: None,
        });
    }
    Ok(bound)
}

fn find_unique(order: &[String], used: &mut [bool], name: &str) -> io::Result<usize> {
    order
        .iter()
        .position(|item| item == name)
        .filter(|&index| !std::mem::replace(&mut used[index], true))
        .ok_or_else(|| invalid("policy joint order differs from the calibrated binding"))
}

fn model_vector(
    metadata: &ModelMetadata<'_>,
    key: &'static str,
    count: usize,
    scalar: bool,
) -> io::Result<Vec<f32>> {
    let value = metadata.custom(key).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid or missing policy ONNX metadata {key}"),
        )
    })?;
    parse_csv_f32(&value, count, scalar, key)
}
