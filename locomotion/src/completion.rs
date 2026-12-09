// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::{
    ACTIONS, Axis, COMMAND, HISTORY, OBSERVATIONS, POSITION, VELOCITY, WalkEntry, engine::Engine,
    invalid, missing, squared_norm, transition::Motion,
};
use onboard_robot_control_sdk::{BodyObservation, MotionStage, PolicyObservation};
use serde::{Deserialize, Serialize};
use std::{
    io,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Feedback requirements for accepting the measured endpoint.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SettlingLimits {
    pub stable_for: Duration,
    pub readiness_timeout: Duration,
    pub max_sample_gap: Duration,
    pub stable_sample_gap: Duration,
    pub gravity_error_rad: f64,
    pub angular_speed_rad_per_s: f64,
}

impl SettlingLimits {
    pub(super) fn qualify(self, period: Duration, tail: Duration) -> io::Result<Self> {
        if self.stable_for.is_zero()
            || self.stable_for > tail
            || self.readiness_timeout.is_zero()
            || self.stable_sample_gap < period
            || self.max_sample_gap < self.stable_sample_gap
            || !(0.0..std::f64::consts::PI).contains(&self.gravity_error_rad)
            || self.gravity_error_rad == 0.0
            || self.angular_speed_rad_per_s <= 0.0
            || !self.angular_speed_rad_per_s.powi(2).is_finite()
        {
            return Err(invalid("Invalid transition settling limits"));
        }
        Ok(self)
    }
}

pub(super) enum Completion {
    EndpointHold(SettlingLimits),
    ReceiverHandoff(ReceivingPolicy),
}

pub(super) struct ReceivingPolicy {
    pub axes: Arc<[Axis; ACTIONS]>,
    pub engine: Arc<Mutex<Engine>>,
    pub entry: WalkEntry,
    pub min_gravity_alignment: f64,
    pub settling: SettlingLimits,
    pub standing_joint_error_rad: f64,
    pub blend: Duration,
}

impl Completion {
    fn settling(&self) -> SettlingLimits {
        match self {
            Self::EndpointHold(limits) => *limits,
            Self::ReceiverHandoff(receiver) => receiver.settling,
        }
    }

    pub fn words(&self) -> usize {
        match self {
            Self::EndpointHold(_) => 0,
            Self::ReceiverHandoff(_) => OBSERVATIONS,
        }
    }
}

#[derive(Default)]
enum Phase {
    #[default]
    Moving,
    HoldingEndpoint,
    Blending {
        started: Instant,
        tracked: Duration,
    },
    ReceiverSupport,
}

pub(super) struct TransitionFrame<'a> {
    pub elapsed: Duration,
    pub observation: PolicyObservation<'a>,
    pub axes: &'a [Axis; ACTIONS],
    pub velocities: &'a [f64; ACTIONS],
}

#[derive(Default)]
pub(super) struct CompletionState {
    phase: Phase,
    previous_feedback: Option<(Instant, Duration)>,
    stable_since: Option<Duration>,
}

impl CompletionState {
    pub fn receiver_active(&self) -> bool {
        matches!(self.phase, Phase::Blending { .. } | Phase::ReceiverSupport)
    }

    pub fn advance(
        &mut self,
        completion: &Completion,
        motion: &Motion,
        frame: TransitionFrame<'_>,
        incoming: &mut [f64],
    ) -> io::Result<MotionStage> {
        let body = frame.observation.body.ok_or_else(missing)?;
        let now = body.last_observed;
        let limits = completion.settling();
        let step = self.feedback_step(now, frame.elapsed, limits)?;
        if let Completion::ReceiverHandoff(receiver) = completion
            && self.receiver_active()
        {
            return self.prepare_receiver(receiver, &frame, body, step, incoming);
        }
        if matches!(self.phase, Phase::HoldingEndpoint) {
            return Ok(MotionStage::HoldingEndpoint);
        }

        let end = motion.schedule.period * motion.schedule.slots.get();
        let [_, pitch, _] = motion.command(end);
        let (sin, cos) = f64::from(pitch).sin_cos();
        let at_endpoint = frame.elapsed >= motion.endpoint;
        let upright = aligned(body, [sin, 0.0, -cos], limits.gravity_error_rad.cos());
        let measured_support = at_endpoint
            && upright
            && squared_norm(body.angular_velocity_rad_per_s)
                < limits.angular_speed_rad_per_s.powi(2);
        let cutoff = end
            .checked_add(limits.readiness_timeout)
            .ok_or_else(missing)?;

        match completion {
            Completion::EndpointHold(_) => {
                let (_, stable) = self.stable(measured_support, frame.elapsed);
                if frame.elapsed >= end && stable >= limits.stable_for {
                    self.phase = Phase::HoldingEndpoint;
                    return Ok(MotionStage::HoldingEndpoint);
                }
                if frame.elapsed >= cutoff {
                    return Err(invalid("Transition did not settle at its endpoint"));
                }
            }
            Completion::ReceiverHandoff(receiver) => {
                let upright = measured_support
                    && frame.axes.iter().enumerate().all(|(index, axis)| {
                        frame
                            .observation
                            .feedback
                            .sample(index)
                            .zip(axis.bipedal_home)
                            .is_some_and(|(sample, target)| {
                                (sample.position_rad - target).abs()
                                    < receiver.standing_joint_error_rad
                            })
                    });
                let (onset, stable) = self.stable(upright, frame.elapsed);
                if frame.elapsed >= end
                    && stable >= limits.stable_for
                    && onset.is_some_and(|onset| onset <= motion.onset_deadline)
                {
                    self.phase = Phase::Blending {
                        started: now,
                        tracked: Duration::ZERO,
                    };
                    return self.prepare_receiver(receiver, &frame, body, step, incoming);
                }
                if frame.elapsed >= cutoff {
                    return Err(invalid(
                        "Transition did not settle before the receiver handoff",
                    ));
                }
            }
        }
        Ok(MotionStage::Actor)
    }

    fn prepare_receiver(
        &mut self,
        receiver: &ReceivingPolicy,
        frame: &TransitionFrame<'_>,
        body: BodyObservation,
        step: Duration,
        input: &mut [f64],
    ) -> io::Result<MotionStage> {
        let previous = frame.observation.previous_targets_rad;
        if previous.len() != ACTIONS {
            return Err(invalid(
                "Receiver handoff requires the last adopted joint targets",
            ));
        }
        if !aligned(
            body,
            receiver.entry.projected_gravity,
            receiver.min_gravity_alignment,
        ) {
            return Err(invalid("Receiver orientation guard stopped the handoff"));
        }
        let stage = match &mut self.phase {
            Phase::ReceiverSupport => {
                let previous_action = frame
                    .observation
                    .previous_action
                    .filter(|action| action.len() == ACTIONS)
                    .ok_or_else(missing)?;
                input[HISTORY..COMMAND].copy_from_slice(previous_action);
                MotionStage::ReceiverSupport
            }
            Phase::Blending { started, tracked } => {
                if !aligned(
                    body,
                    receiver.entry.projected_gravity,
                    receiver.entry.gravity_error_rad.cos(),
                ) {
                    return Err(invalid("Receiver orientation guard stopped the handoff"));
                }
                let tracking = previous.iter().enumerate().all(|(index, target)| {
                    frame
                        .observation
                        .feedback
                        .sample(index)
                        .is_some_and(|sample| {
                            (sample.position_rad - target).abs() <= receiver.entry.joint_error_rad
                        })
                });
                let elapsed = body.last_observed.duration_since(*started);
                for (incoming, &target) in receiver.axes.iter().zip(previous) {
                    input[HISTORY + incoming.action] =
                        (target - f64::from(incoming.offset)) / f64::from(incoming.scale);
                }
                if tracking && *tracked >= receiver.blend {
                    self.phase = Phase::ReceiverSupport;
                    MotionStage::ReceiverSupport
                } else {
                    if elapsed
                        >= receiver
                            .blend
                            .checked_add(receiver.settling.readiness_timeout)
                            .ok_or_else(missing)?
                    {
                        return Err(invalid("Receiver handoff exceeded the tracking deadline"));
                    }
                    if tracking && !elapsed.is_zero() {
                        *tracked = (*tracked + step).min(receiver.blend);
                    }
                    MotionStage::ReceiverBlend {
                        weight: tracked.as_secs_f64() / receiver.blend.as_secs_f64(),
                    }
                }
            }
            _ => return Err(missing()),
        };

        input[..3].copy_from_slice(&body.angular_velocity_rad_per_s);
        input[3..POSITION].copy_from_slice(&body.projected_gravity);
        input[COMMAND..].fill(0.0);
        for (index, (source, incoming)) in frame.axes.iter().zip(receiver.axes.iter()).enumerate() {
            let sample = frame
                .observation
                .feedback
                .sample(index)
                .ok_or_else(missing)?;
            input[POSITION + incoming.position] = sample.position_rad - f64::from(incoming.home);
            input[VELOCITY + incoming.velocity] = frame.velocities[source.velocity];
        }
        Ok(stage)
    }

    fn feedback_step(
        &mut self,
        now: Instant,
        elapsed: Duration,
        limits: SettlingLimits,
    ) -> io::Result<Duration> {
        let Some((previous, previous_step)) = self.previous_feedback.replace((now, elapsed)) else {
            return Ok(Duration::ZERO);
        };
        let gap = now
            .checked_duration_since(previous)
            .filter(|gap| !gap.is_zero() && *gap <= limits.max_sample_gap)
            .ok_or_else(|| invalid("Transition feedback is out of sequence"))?;
        if gap > limits.stable_sample_gap {
            self.stable_since = None;
        }
        elapsed
            .checked_sub(previous_step)
            .filter(|step| !step.is_zero())
            .ok_or_else(|| invalid("Transition feedback did not advance the motion grid"))
    }

    fn stable(&mut self, quiet: bool, elapsed: Duration) -> (Option<Duration>, Duration) {
        if !quiet {
            self.stable_since = None;
            return (None, Duration::ZERO);
        }
        let onset = *self.stable_since.get_or_insert(elapsed);
        (Some(onset), elapsed - onset)
    }
}

fn aligned(body: BodyObservation, gravity: [f64; 3], minimum: f64) -> bool {
    body.projected_gravity
        .into_iter()
        .zip(gravity)
        .map(|(actual, target)| actual * target)
        .sum::<f64>()
        >= minimum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_delay_does_not_extend_the_motion_grid() {
        let mut state = CompletionState::default();
        let start = Instant::now();
        let period = Duration::from_millis(20);
        let slow_sample = Duration::from_millis(35);
        let limits = SettlingLimits {
            stable_for: period * 3,
            readiness_timeout: Duration::from_secs(1),
            max_sample_gap: period * 5,
            stable_sample_gap: period * 2,
            gravity_error_rad: 0.1,
            angular_speed_rad_per_s: 0.2,
        };
        assert_eq!(
            state.feedback_step(start, Duration::ZERO, limits).unwrap(),
            Duration::ZERO
        );
        assert_eq!(state.stable(true, Duration::ZERO).1, Duration::ZERO);
        for index in 1..=3 {
            let elapsed = period * index;
            assert_eq!(
                state
                    .feedback_step(start + slow_sample * index, elapsed, limits)
                    .unwrap(),
                period
            );
            assert_eq!(state.stable(true, elapsed).1, elapsed);
        }
        let wall_only = start + slow_sample * 4;
        assert!(state.feedback_step(wall_only, period * 3, limits).is_err());
    }
}
