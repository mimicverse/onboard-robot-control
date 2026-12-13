// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Teaching reference policy. Assembly can install it through the SDK policy port.

#![forbid(unsafe_code)]

use onboard_robot_control_sdk::{
    ControlPolicy, FragmentOutput, PolicyReference, PolicySnapshot, PrefixRequirement,
};
use std::io;

/// Interpolates one target on the Core's admitted playback clock.
pub struct Teaching;

impl ControlPolicy for Teaching {
    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let observation = snapshot.observation;
        let PolicyReference::Playback { waypoints, elapsed } = observation.reference else {
            return Err(io::ErrorKind::InvalidInput.into());
        };
        let last = waypoints.last().ok_or(io::ErrorKind::InvalidInput)?;
        let at = elapsed.as_nanos().min(u128::from(last.elapsed_ns)) as u64;
        let next = waypoints.partition_point(|waypoint| waypoint.elapsed_ns < at);
        let upper = waypoints.get(next).ok_or(io::ErrorKind::InvalidInput)?;
        let lower = &waypoints[next.saturating_sub(1)];
        let elapsed = at
            .checked_sub(lower.elapsed_ns)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let span = upper
            .elapsed_ns
            .checked_sub(lower.elapsed_ns)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let weight = if span == 0 {
            1.0
        } else {
            elapsed as f64 / span as f64
        };
        let step = output.step(0).ok_or(io::ErrorKind::InvalidInput)?;
        if step.positions_rad.len() != upper.positions.len()
            || step.positions_rad.len() != lower.positions.len()
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        for ((position, a), b) in step
            .positions_rad
            .iter_mut()
            .zip(&lower.positions)
            .zip(&upper.positions)
        {
            *position = if weight == 1.0 {
                b.position_rad
            } else {
                (b.position_rad - a.position_rad).mul_add(weight, a.position_rad)
            };
        }
        step.control.prefix = Some(
            observation
                .adopted
                .last()
                .map_or(PrefixRequirement::Any, |prior| {
                    PrefixRequirement::PreviousAdoption(prior.transaction)
                }),
        );
        Ok(())
    }
}
