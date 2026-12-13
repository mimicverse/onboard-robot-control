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

pub(super) struct ReceiverConfig {
    pub axes: Arc<[Axis; ACTIONS]>,
    pub entry: WalkEntry,
    pub min_gravity_alignment: f64,
    pub settling: SettlingLimits,
    pub bipedal_joint_error_rad: f64,
    pub blend: Duration,
    pub delay_actor_body_one_tick: bool,
    pub delay_joint_velocity_one_tick: bool,
}

pub(super) struct ReceivingPolicy {
    pub config: ReceiverConfig,
    pub engine: Arc<Mutex<Engine>>,
}

impl Completion {
    fn settling(&self) -> SettlingLimits {
        match self {
            Self::EndpointHold(limits) => *limits,
            Self::ReceiverHandoff(receiver) => receiver.config.settling,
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
    pub previous_velocities: &'a [f64; ACTIONS],
    pub actor_body: &'a [f64; POSITION],
    pub previous_body: &'a [f64; POSITION],
}

#[derive(Default)]
pub(super) struct CompletionState {
    phase: Phase,
    previous_feedback: Option<(Instant, Duration)>,
    stable_since: Option<Duration>,
    timely_settling_proven: bool,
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
            return self.prepare_receiver(&receiver.config, motion, &frame, body, step, incoming);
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
                if frame.elapsed > cutoff {
                    return Err(invalid("Transition did not settle at its endpoint"));
                }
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
                                    < receiver.config.bipedal_joint_error_rad
                            })
                    });
                if self.advance_receiver_settling(
                    upright,
                    frame.elapsed,
                    end,
                    cutoff,
                    motion.onset_deadline,
                    limits,
                )? {
                    self.phase = Phase::Blending {
                        started: now,
                        tracked: Duration::ZERO,
                    };
                    return self.prepare_receiver(
                        &receiver.config,
                        motion,
                        &frame,
                        body,
                        step,
                        incoming,
                    );
                }
            }
        }
        Ok(MotionStage::Actor)
    }

    fn prepare_receiver(
        &mut self,
        receiver: &ReceiverConfig,
        motion: &Motion,
        frame: &TransitionFrame<'_>,
        body: BodyObservation,
        step: Duration,
        input: &mut [f64],
    ) -> io::Result<MotionStage> {
        if !motion.angular_speed_within_tracking_limit(body) {
            return Err(invalid("Receiver angular speed guard stopped the handoff"));
        }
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
                let deadline = receiver
                    .blend
                    .checked_add(receiver.settling.readiness_timeout)
                    .ok_or_else(missing)?;
                if elapsed > deadline {
                    return Err(invalid("Receiver handoff exceeded the tracking deadline"));
                }
                for (incoming, &target) in receiver.axes.iter().zip(previous) {
                    input[HISTORY + incoming.action] =
                        (target - f64::from(incoming.offset)) / f64::from(incoming.scale);
                }
                if tracking && *tracked >= receiver.blend {
                    self.phase = Phase::ReceiverSupport;
                    MotionStage::ReceiverSupport
                } else {
                    if elapsed >= deadline {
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

        input[..POSITION].copy_from_slice(if receiver.delay_actor_body_one_tick {
            frame.previous_body
        } else {
            frame.actor_body
        });
        input[COMMAND..].fill(0.0);
        let receiver_velocities = if receiver.delay_joint_velocity_one_tick {
            frame.previous_velocities
        } else {
            frame.velocities
        };
        for (index, (source, incoming)) in frame.axes.iter().zip(receiver.axes.iter()).enumerate() {
            let sample = frame
                .observation
                .feedback
                .sample(index)
                .ok_or_else(missing)?;
            input[POSITION + incoming.position] = sample.position_rad - f64::from(incoming.home);
            input[VELOCITY + incoming.velocity] = receiver_velocities[source.velocity];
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

    /// Advances receiver-handoff settling. Timely completion is proven once a full
    /// continuous `stable_for` window starts at or before `onset_deadline`, and actual
    /// handoff at `elapsed >= end` still requires an unbroken `stable_for` window right
    /// up to transition (bounded by `cutoff = end + readiness_timeout`).
    fn advance_receiver_settling(
        &mut self,
        upright: bool,
        elapsed: Duration,
        end: Duration,
        cutoff: Duration,
        onset_deadline: Duration,
        limits: SettlingLimits,
    ) -> io::Result<bool> {
        if elapsed > cutoff {
            return Err(invalid(
                "Transition did not settle before the receiver handoff",
            ));
        }
        let (onset, stable) = self.stable(upright, elapsed);
        if stable >= limits.stable_for && onset.is_some_and(|onset| onset <= onset_deadline) {
            self.timely_settling_proven = true;
        }
        if elapsed >= end && stable >= limits.stable_for && self.timely_settling_proven {
            return Ok(true);
        }
        if elapsed >= cutoff {
            return Err(invalid(
                "Transition did not settle before the receiver handoff",
            ));
        }
        Ok(false)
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
    crate::gravity_aligned(body.projected_gravity, gravity, minimum)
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

    #[test]
    fn receiver_blending_and_support_enforce_angular_speed_bounds() {
        use onboard_robot_control_sdk::{
            JointFeedback, PolicyReference, Sample, TransitionSchedule,
        };
        use std::num::NonZeroU32;

        struct ZeroFeedback(Instant);
        impl JointFeedback for ZeroFeedback {
            fn joint_count(&self) -> usize {
                ACTIONS
            }
            fn sample(&self, _index: usize) -> Option<Sample<'_>> {
                Some(Sample {
                    joint: "j",
                    position_rad: 0.0,
                    velocity_rad_per_s: Some(0.0),
                    first_observed: self.0,
                    last_observed: self.0,
                })
            }
        }

        let axes: Arc<[Axis; ACTIONS]> = Arc::new(std::array::from_fn(|i| Axis {
            body: format!("j{i}"),
            position: i,
            velocity: i,
            action: i,
            home: 0.0,
            offset: 0.0,
            scale: 1.0,
            bounds: Some([-1.0, 1.0]),
            entry: None,
            bipedal_home: Some(0.0),
            reset_target: Some(0.0),
        }));
        let period = Duration::from_millis(20);
        let limits = SettlingLimits {
            stable_for: period,
            readiness_timeout: Duration::from_secs(1),
            max_sample_gap: period * 5,
            stable_sample_gap: period * 2,
            gravity_error_rad: 0.1,
            angular_speed_rad_per_s: 0.4,
        };
        let receiver = ReceiverConfig {
            axes: Arc::clone(&axes),
            entry: WalkEntry {
                projected_gravity: [0.0, 0.0, -1.0],
                gravity_error_rad: 0.25,
                joint_error_rad: 0.12,
                angular_speed_rad_per_s: 0.4,
            },
            min_gravity_alignment: 0.75_f64.cos(),
            settling: limits,
            bipedal_joint_error_rad: 0.12,
            blend: period * 2,
            delay_actor_body_one_tick: false,
            delay_joint_velocity_one_tick: false,
        };
        let motion = Motion::test_reverse_with_tracking_omega(
            TransitionSchedule {
                period,
                slots: NonZeroU32::new(225).unwrap(),
            },
            4.0,
        );
        let now = Instant::now();
        let fb = ZeroFeedback(now);
        let prev_targets = [0.0; ACTIONS];
        let prev_action = [0.0; ACTIONS];
        let zeros_v = [0.0; ACTIONS];
        let zeros_b = [0.0; POSITION];

        for (stage_name, initial_phase) in [
            (
                "blending",
                Phase::Blending {
                    started: now,
                    tracked: Duration::ZERO,
                },
            ),
            ("receiver_support", Phase::ReceiverSupport),
        ] {
            for (case_name, omega, expect_ok) in [
                ("below_limit", [3.99, 0.0, 0.0], true),
                ("exact_limit", [0.0, 0.0, 4.0], true),
                ("pure_yaw_above_limit", [0.0, 0.0, 4.01], false),
                ("above_limit_x", [4.5, 0.0, 0.0], false),
                ("nan_omega", [0.0, f64::NAN, 0.0], false),
                ("inf_omega", [0.0, 0.0, f64::INFINITY], false),
            ] {
                let mut state = CompletionState {
                    phase: match initial_phase {
                        Phase::Blending { started, tracked } => {
                            Phase::Blending { started, tracked }
                        }
                        Phase::ReceiverSupport => Phase::ReceiverSupport,
                        _ => unreachable!(),
                    },
                    previous_feedback: None,
                    stable_since: None,
                    timely_settling_proven: false,
                };
                let body = BodyObservation {
                    first_observed: now,
                    last_observed: now,
                    angular_velocity_rad_per_s: omega,
                    projected_gravity: [0.0, 0.0, -1.0],
                    orientation_wxyz: None,
                };
                let frame = TransitionFrame {
                    elapsed: period * 225,
                    observation: PolicyObservation {
                        sequence: 225,
                        reference: PolicyReference::Transition {
                            elapsed: period * 225,
                        },
                        feedback: &fb,
                        body: Some(body),
                        adopted: &[],
                        previous_action: Some(&prev_action),
                        previous_targets_rad: &prev_targets,
                        cutoff: now,
                        deadline: now,
                    },
                    axes: &axes,
                    velocities: &zeros_v,
                    previous_velocities: &zeros_v,
                    actor_body: &zeros_b,
                    previous_body: &zeros_b,
                };
                let mut input = [0.0; OBSERVATIONS];
                let res =
                    state.prepare_receiver(&receiver, &motion, &frame, body, period, &mut input);
                assert_eq!(
                    res.is_ok(),
                    expect_ok,
                    "{stage_name}/{case_name} unexpected result: {:?}",
                    res.err()
                );
            }
        }
    }

    #[test]
    fn receiver_handoff_preserves_proven_timely_settling_across_brief_pre_end_disturbance() {
        let period = Duration::from_millis(20);
        let limits = SettlingLimits {
            stable_for: Duration::from_secs(1),
            readiness_timeout: Duration::from_secs(5),
            max_sample_gap: Duration::from_millis(100),
            stable_sample_gap: Duration::from_millis(40),
            gravity_error_rad: 0.087_266_462_599_716_47,
            angular_speed_rad_per_s: 0.6,
        };
        let end = Duration::from_millis(4500);
        let cutoff = end + limits.readiness_timeout;
        let onset_deadline = Duration::from_secs(3);

        // 1. Reaches upright at 2.50s (<= 3.0s), holds unbroken for 1.50s (>= 1.0s),
        //    suffers a single-tick contact micro-impulse at 4.00s, then re-settles at 4.02s.
        //    Must NOT hand off at 4.50s (only 0.48s quiet), and MUST hand off at 5.02s (1.00s quiet).
        let mut state = CompletionState::default();
        let mut handed_off_at = None;
        for step in 125u32..=300 {
            let elapsed = period * step;
            let upright = elapsed != Duration::from_millis(4000);
            let ready = state
                .advance_receiver_settling(upright, elapsed, end, cutoff, onset_deadline, limits)
                .unwrap();
            if ready {
                handed_off_at = Some(elapsed);
                break;
            }
        }
        assert_eq!(handed_off_at, Some(Duration::from_millis(5020)));

        // 2. Glancing < stable_for upright touch before onset_deadline followed by late
        //    settling must NOT latch timely_settling_proven and must fail closed at cutoff.
        let mut glancing = CompletionState::default();
        let mut err = None;
        for step in 125u32..=475 {
            let elapsed = period * step;
            // Upright only for 0.50s (2.50s..3.00s, < 1.0s), broken at 3.02s, then upright from 3.50s.
            let upright = (elapsed <= Duration::from_millis(3000))
                || (elapsed >= Duration::from_millis(3500));
            match glancing.advance_receiver_settling(
                upright,
                elapsed,
                end,
                cutoff,
                onset_deadline,
                limits,
            ) {
                Ok(true) => panic!("glancing onset must never allow late receiver handoff"),
                Ok(false) => {}
                Err(e) => {
                    err = Some((elapsed, e));
                    break;
                }
            }
        }
        assert_eq!(err.expect("expected cutoff timeout").0, cutoff);

        // 3. Pure late settling starting after onset_deadline must fail closed at cutoff.
        let mut late = CompletionState::default();
        let mut err = None;
        for step in 125u32..=475 {
            let elapsed = period * step;
            let upright = elapsed >= Duration::from_millis(3020);
            match late.advance_receiver_settling(
                upright,
                elapsed,
                end,
                cutoff,
                onset_deadline,
                limits,
            ) {
                Ok(true) => panic!("late onset must never allow receiver handoff"),
                Ok(false) => {}
                Err(e) => {
                    err = Some((elapsed, e));
                    break;
                }
            }
        }
        assert_eq!(err.expect("expected cutoff timeout").0, cutoff);

        // 4. Strictly overdue elapsed > cutoff MUST fail closed BEFORE readiness/success checks,
        //    even if timely_settling_proven is true and stable >= stable_for.
        let mut overdue = CompletionState::default();
        assert!(
            !overdue
                .advance_receiver_settling(
                    true,
                    Duration::from_millis(1500),
                    end,
                    cutoff,
                    onset_deadline,
                    limits,
                )
                .unwrap()
        );
        assert!(
            !overdue
                .advance_receiver_settling(
                    true,
                    Duration::from_millis(2600),
                    end,
                    cutoff,
                    onset_deadline,
                    limits,
                )
                .unwrap()
        );
        assert!(overdue.timely_settling_proven);
        let overdue_err = overdue.advance_receiver_settling(
            true,
            cutoff + Duration::from_millis(1),
            end,
            cutoff,
            onset_deadline,
            limits,
        );
        assert!(
            overdue_err.is_err(),
            "elapsed > cutoff must fail closed even when upright and timely_settling_proven"
        );
    }

    #[test]
    fn receiver_blending_strictly_rejects_overdue_ticks_even_when_tracked() {
        use onboard_robot_control_sdk::{
            JointFeedback, PolicyReference, Sample, TransitionSchedule,
        };
        use std::num::NonZeroU32;

        struct ZeroFeedback(Instant);
        impl JointFeedback for ZeroFeedback {
            fn joint_count(&self) -> usize {
                ACTIONS
            }
            fn sample(&self, _index: usize) -> Option<Sample<'_>> {
                Some(Sample {
                    joint: "j",
                    position_rad: 0.0,
                    velocity_rad_per_s: Some(0.0),
                    first_observed: self.0,
                    last_observed: self.0,
                })
            }
        }

        let started = Instant::now();
        let period = Duration::from_millis(20);
        let blend = Duration::from_millis(400);
        let readiness_timeout = Duration::from_millis(500);
        let overdue_now = started + blend + readiness_timeout + Duration::from_millis(1);
        let fb = ZeroFeedback(overdue_now);
        let axes: Arc<[Axis; ACTIONS]> = Arc::new(std::array::from_fn(|i| Axis {
            body: format!("j{i}"),
            position: i,
            velocity: i,
            action: i,
            home: 0.0,
            offset: 0.0,
            scale: 1.0,
            bounds: Some([-1.0, 1.0]),
            entry: None,
            bipedal_home: Some(0.0),
            reset_target: Some(0.0),
        }));
        let receiver = ReceiverConfig {
            axes: Arc::clone(&axes),
            entry: WalkEntry {
                projected_gravity: [0.0, 0.0, -1.0],
                gravity_error_rad: 0.5,
                joint_error_rad: 0.5,
                angular_speed_rad_per_s: 0.4,
            },
            min_gravity_alignment: 0.5,
            blend,
            settling: SettlingLimits {
                stable_for: Duration::from_millis(100),
                readiness_timeout,
                max_sample_gap: Duration::from_millis(100),
                stable_sample_gap: Duration::from_millis(40),
                gravity_error_rad: 0.2,
                angular_speed_rad_per_s: 0.6,
            },
            bipedal_joint_error_rad: 0.35,
            delay_actor_body_one_tick: false,
            delay_joint_velocity_one_tick: false,
        };
        let motion = Motion::test_reverse_with_tracking_omega(
            TransitionSchedule {
                period,
                slots: NonZeroU32::new(225).unwrap(),
            },
            4.0,
        );
        let mut state = CompletionState {
            phase: Phase::Blending {
                started,
                tracked: blend,
            },
            ..Default::default()
        };
        let body = BodyObservation {
            first_observed: overdue_now,
            last_observed: overdue_now,
            angular_velocity_rad_per_s: [0.0, 0.0, 0.0],
            projected_gravity: [0.0, 0.0, -1.0],
            orientation_wxyz: None,
        };
        let prev_targets = [0.0; ACTIONS];
        let zeros_v = [0.0; ACTIONS];
        let zeros_b = [0.0; POSITION];
        let frame = TransitionFrame {
            elapsed: period * 225,
            observation: PolicyObservation {
                sequence: 225,
                reference: PolicyReference::Transition {
                    elapsed: period * 225,
                },
                feedback: &fb,
                body: Some(body),
                adopted: &[],
                previous_action: None,
                previous_targets_rad: &prev_targets,
                cutoff: overdue_now,
                deadline: overdue_now,
            },
            axes: &axes,
            velocities: &zeros_v,
            previous_velocities: &zeros_v,
            actor_body: &zeros_b,
            previous_body: &zeros_b,
        };
        let mut input = [0.0; OBSERVATIONS];
        let res = state.prepare_receiver(&receiver, &motion, &frame, body, period, &mut input);
        assert!(
            res.is_err(),
            "overdue blending tick (elapsed > blend + readiness_timeout) must fail closed even when tracked >= blend"
        );
    }
}
