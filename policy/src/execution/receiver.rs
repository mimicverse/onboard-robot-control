// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Feedback-driven program endpoint-hold completion tracking.

use super::program::ProgramMotion;
use crate::{
    admission::{Axis, SettlingLimits},
    contract::{gravity_aligned, squared_norm},
};
use onboard_robot_control_sdk::{BodyObservation, MotionStage, PolicyObservation, PolicyStepError};
use std::time::Duration;

pub(crate) struct ProgramFrame<'a> {
    pub elapsed: Duration,
    pub observation: PolicyObservation<'a>,
    pub axes: &'a [Axis],
    pub velocities: &'a [f64],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CompletionPhase {
    Settling { stable_since: Option<Duration> },
    HoldingEndpoint,
}

impl Default for CompletionPhase {
    fn default() -> Self {
        Self::Settling { stable_since: None }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CompletionState {
    phase: CompletionPhase,
    previous_feedback: Option<(u64, Duration)>,
}

impl CompletionState {
    pub(super) fn advance(
        &mut self,
        limits: SettlingLimits,
        motion: &ProgramMotion,
        frame: ProgramFrame<'_>,
    ) -> Result<MotionStage, PolicyStepError> {
        let body = frame
            .observation
            .body
            .ok_or(PolicyStepError::MissingObservation)?;
        let now_ns = body.last_observed_ns;
        let _ = self.feedback_step(now_ns, frame.elapsed, limits)?;
        let CompletionPhase::Settling { stable_since } = &mut self.phase else {
            let hold_limit = limits
                .hold_gravity_error_rad
                .unwrap_or(limits.gravity_error_rad);
            if !aligned(body, motion.endpoint_gravity(), hold_limit.cos()) {
                return Err(PolicyStepError::EndpointHoldOrientationFault);
            }
            return Ok(MotionStage::HoldingEndpoint);
        };

        let measured_support = evaluate_measured_support(motion, &frame, body, limits)?;
        let end = motion.settle_after();
        let cutoff = end
            .checked_add(limits.readiness_timeout)
            .ok_or(PolicyStepError::MissingObservation)?;

        if frame.elapsed > cutoff {
            return Err(PolicyStepError::EndpointSettlingTimeout);
        }
        let stable = if !measured_support {
            *stable_since = None;
            Duration::ZERO
        } else {
            let onset = *stable_since.get_or_insert(frame.elapsed);
            frame.elapsed - onset
        };
        if frame.elapsed >= end && stable >= limits.stable_for {
            self.phase = CompletionPhase::HoldingEndpoint;
            return Ok(MotionStage::HoldingEndpoint);
        }
        if frame.elapsed >= cutoff {
            return Err(PolicyStepError::EndpointSettlingTimeout);
        }
        Ok(MotionStage::Actor)
    }

    fn feedback_step(
        &mut self,
        now_ns: u64,
        elapsed: Duration,
        limits: SettlingLimits,
    ) -> Result<Duration, PolicyStepError> {
        let Some((previous_ns, previous_step)) = self.previous_feedback.replace((now_ns, elapsed))
        else {
            return Ok(Duration::ZERO);
        };
        let gap = now_ns
            .checked_sub(previous_ns)
            .map(Duration::from_nanos)
            .filter(|gap| !gap.is_zero() && *gap <= limits.max_sample_gap)
            .ok_or(PolicyStepError::FeedbackOutOfSequence)?;
        if gap > limits.stable_sample_gap
            && let CompletionPhase::Settling { stable_since } = &mut self.phase
        {
            *stable_since = None;
        }
        elapsed
            .checked_sub(previous_step)
            .filter(|step| !step.is_zero())
            .ok_or(PolicyStepError::GridDidNotAdvance)
    }
}

#[inline]
fn evaluate_measured_support(
    motion: &ProgramMotion,
    frame: &ProgramFrame<'_>,
    body: BodyObservation,
    limits: SettlingLimits,
) -> Result<bool, PolicyStepError> {
    let at_endpoint = frame.elapsed >= motion.endpoint_time();
    let upright = aligned(
        body,
        motion.endpoint_gravity(),
        limits.gravity_error_rad.cos(),
    );
    let mut measured_support = at_endpoint
        && upright
        && squared_norm(body.angular_velocity_rad_per_s) < limits.angular_speed_rad_per_s.powi(2);
    if !measured_support
        || (limits.max_joint_error_rad.is_none()
            && limits.joint_rmse_rad.is_none()
            && limits.max_joint_speed_rad_per_s.is_none())
    {
        return Ok(measured_support);
    }

    let reverse = motion.is_reverse_reference();
    let mut sq_sum = 0.0f64;
    for axis in frame.axes {
        let Some(sample) = frame.observation.feedback.sample(axis.hal_index) else {
            measured_support = false;
            break;
        };
        if sample.joint != axis.body {
            return Err(PolicyStepError::JointLayoutMismatch);
        }
        let Some(target) = (if reverse {
            axis.handoff_target
        } else {
            Some(f64::from(axis.home))
        }) else {
            return Err(PolicyStepError::MissingObservation);
        };
        let err = (sample.position_rad - target).abs();
        let vel = frame.velocities[axis.velocity].abs();
        if !err.is_finite()
            || !vel.is_finite()
            || limits
                .max_joint_error_rad
                .is_some_and(|max_err| err > max_err)
            || limits
                .max_joint_speed_rad_per_s
                .is_some_and(|max_vel| vel > max_vel)
        {
            measured_support = false;
            break;
        }
        sq_sum += err * err;
    }
    if measured_support
        && let Some(max_rmse) = limits.joint_rmse_rad
        && (sq_sum / frame.axes.len() as f64).sqrt() > max_rmse
    {
        measured_support = false;
    }
    Ok(measured_support)
}

fn aligned(body: BodyObservation, gravity: [f64; 3], minimum: f64) -> bool {
    gravity_aligned(body.projected_gravity, gravity, minimum)
}
