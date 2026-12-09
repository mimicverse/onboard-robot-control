// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::binding::{BodyBinding, BoundJoint, JointScope, PlaybackJoint, invalid};
use onboard_hardware_sdk::joint;
use onboard_robot_control_sdk::JointWaypoint;
use std::{collections::BTreeMap, io, time::Duration};

/// Retimes and orders the admitted copy. The ledger keeps the original input.
pub(super) fn plan(
    binding: &BodyBinding,
    layout: &[BoundJoint],
    bounds: &BTreeMap<String, PlaybackJoint>,
    period: Duration,
    waypoints: &mut [JointWaypoint],
) -> io::Result<u32> {
    if waypoints.first().is_none_or(|first| first.elapsed_ns != 0) {
        return Err(invalid("teaching trajectory must start at zero"));
    }
    let order: BTreeMap<_, _> = layout
        .iter()
        .enumerate()
        .map(|(i, joint)| (joint.device.name.as_str(), i))
        .collect();
    for point in &mut *waypoints {
        binding.validate_targets(&point.positions, &JointScope::BODY)?;
        point
            .positions
            .sort_unstable_by_key(|p| order[p.joint.as_str()]);
    }

    let mut previous_source = 0;
    let mut elapsed = 0_u64;
    for i in 1..waypoints.len() {
        let (before, rest) = waypoints.split_at_mut(i);
        let previous = &before[i - 1];
        let point = &mut rest[0];
        let source = point.elapsed_ns;
        let mut span = source
            .checked_sub(previous_source)
            .filter(|span| *span != 0)
            .ok_or_else(|| invalid("teaching times must increase strictly"))?;
        for (a, b) in previous.positions.iter().zip(&point.positions) {
            let velocity = bounds[&a.joint].max_velocity_rad_per_s;
            let ns = ((b.position_rad - a.position_rad).abs() / velocity * 1_000_000_000.0).ceil();
            if !ns.is_finite() || ns >= u64::MAX as f64 {
                return Err(invalid("teaching duration is out of range"));
            }
            span = span.max(ns as u64);
        }
        elapsed = elapsed
            .checked_add(span)
            .ok_or_else(|| invalid("teaching duration overflows"))?;
        point.elapsed_ns = elapsed;
        previous_source = source;
    }
    u32::try_from(u128::from(elapsed).div_ceil(period.as_nanos()) + 1)
        .map_err(|_| invalid("teaching trajectory exceeds the slot range"))
}

pub(super) struct PlaybackGuard {
    limits: Vec<(PlaybackJoint, f64)>,
    previous: Vec<f64>,
}

impl PlaybackGuard {
    pub fn new(
        layout: &[BoundJoint],
        bounds: &BTreeMap<String, PlaybackJoint>,
        period: Duration,
    ) -> Self {
        let limits = layout
            .iter()
            .map(|joint| {
                let bound = bounds[&joint.device.name];
                (bound, bound.max_velocity_rad_per_s * period.as_secs_f64())
            })
            .collect();
        Self {
            limits,
            previous: Vec::with_capacity(layout.len()),
        }
    }

    pub fn admits(&self, positions: &[f64], batch: &joint::Batch) -> bool {
        positions
            .iter()
            .zip(&self.limits)
            .zip(&batch.samples)
            .enumerate()
            .all(|(index, ((&target, (limit, step)), (_, sample)))| {
                let Ok(sample) = sample else { return false };
                let Some(observed) = sample.position_rad else {
                    return false;
                };
                let previous = self.previous.get(index).copied().unwrap_or(observed);
                let roundoff = f64::EPSILON * target.abs().max(previous.abs());
                sample.torque_enabled
                    && sample
                        .velocity_rad_per_s
                        .is_some_and(|speed| speed.abs() <= limit.max_velocity_rad_per_s)
                    && (target - observed).abs() <= limit.max_tracking_error_rad
                    && (target - previous).abs() <= step + roundoff
            })
    }

    pub fn confirm(&mut self, positions: &[f64]) {
        self.previous.clear();
        self.previous.extend_from_slice(positions);
    }
}
