// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::protocol::{BodyVelocity, DeviceTransaction, JointPosition, JointWaypoint};
use std::{
    io,
    time::{Duration, Instant},
};

/// The scheduler supplies one immutable, qualified batch and the original deadline.
pub struct Sample<'a> {
    pub joint: &'a str,
    pub position_rad: f64,
    pub velocity_rad_per_s: Option<f64>,
    pub first_observed: Instant,
    pub last_observed: Instant,
}

/// Read-only view of the qualified device batch, in assembly order.
pub trait JointFeedback {
    fn sample(&self, index: usize) -> Option<Sample<'_>>;
    fn joint_count(&self) -> usize;
}

/// One confirmed slot in the bounded prefix of the current activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdoptedSlot {
    pub sequence: u64,
    pub transaction: DeviceTransaction,
}

/// Reference available to the policy associated with this activation.
#[derive(Clone, Copy)]
pub enum PolicyReference<'a> {
    Positions(&'a [JointPosition]),
    Playback {
        /// Waypoints retimed to the mode's admitted limits and in feedback order.
        waypoints: &'a [JointWaypoint],
        elapsed: Duration,
    },
    Walk(BodyVelocity),
    /// The selected slot of an admitted finite velocity plan.
    WalkPlan {
        velocity: BodyVelocity,
        /// Original plan slots remaining, including the selected slot.
        remaining_slots: u32,
        /// Consecutive zero-velocity slots after the last moving segment.
        /// An entirely stationary plan has no terminal segment.
        terminal_zero_slots: u32,
    },
    /// Elapsed time at the original grid slot, relative to plan publication.
    Transition {
        elapsed: Duration,
    },
}

/// The complete control grid required by a loaded posture transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransitionSchedule {
    pub period: Duration,
    pub slots: std::num::NonZeroU32,
}

/// Calibrated inertial data in the body frame. The interval covers both
/// measurements and their clock uncertainty in the Core's monotonic clock.
#[derive(Clone, Copy, Debug)]
pub struct BodyObservation {
    pub angular_velocity_rad_per_s: [f64; 3],
    /// Unit gravity vector projected into the body frame by the bound sampler.
    pub projected_gravity: [f64; 3],
    /// Optional unit body orientation quaternion `[w, x, y, z]` from the bound sampler.
    pub orientation_wxyz: Option<[f64; 4]>,
    pub first_observed: Instant,
    pub last_observed: Instant,
}

/// The Core supplies the latest observation once in sequence. The prefix ends
/// before this slot, the first slot whose selection can still change.
#[derive(Clone, Copy)]
pub struct PolicyObservation<'a> {
    pub sequence: u64,
    pub reference: PolicyReference<'a>,
    pub feedback: &'a dyn JointFeedback,
    pub body: Option<BodyObservation>,
    pub adopted: &'a [AdoptedSlot],
    /// The selected policy row for the last confirmed slot, in policy order.
    /// An activation starts without an action. Core-generated holds clear it.
    pub previous_action: Option<&'a [f64]>,
    /// Device targets from the last confirmed slot, in feedback order.
    pub previous_targets_rad: &'a [f64],
    pub cutoff: Instant,
    pub deadline: Instant,
}

/// Scope of an output relative to the applied command prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixRequirement {
    /// The assembled policy qualifies this output across all possible prefixes.
    Any,
    /// The exact transaction must be the last confirmed adoption. The Core
    /// also checks any physical condition configured for this mode.
    PreviousAdoption(DeviceTransaction),
    /// The mode's bound physical condition must cover the device adoption
    /// deadline. The condition may have been reached under any prior command.
    ObservedState,
}

/// Only the ordered observation worker can advance state. Each evaluation
/// receives a separate read-only copy of the state it prepared for that slot.
pub trait PolicyState: Send {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        snapshot: &mut [f64],
    ) -> io::Result<MotionStage>;
}

/// The calculation to run with this observation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MotionStage {
    #[default]
    Actor,
    HomeRamp {
        weight: f64,
    },
    HoldingEndpoint,
    ReceiverBlend {
        weight: f64,
    },
    ReceiverSupport,
}

pub struct PolicySnapshot<'a> {
    pub observation: PolicyObservation<'a>,
    pub state: &'a [f64],
    pub stage: MotionStage,
}

/// The actuator settings that accompany the selected position command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActuationPhase {
    #[default]
    Primary,
    Receiver,
}

/// Feedback-driven transition status, committed only by the original receipt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransitionProgress {
    #[default]
    Scheduled,
    InProgress,
    Complete,
}

/// The admission and execution instructions for a single candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepControl {
    pub prefix: Option<PrefixRequirement>,
    pub actuation: ActuationPhase,
    pub transition: TransitionProgress,
    /// The selected slot prepares the home pose before applying walk input.
    pub preparing_walk: bool,
}

/// Each offset is relative to the snapshot's observation sequence. A step is
/// absent until the evaluator fills its positions and declares its prefix scope.
pub struct FragmentOutput<'a> {
    axes: usize,
    action_width: usize,
    positions: &'a mut [f64],
    actions: &'a mut [f64],
    control: &'a mut [StepControl],
}

/// Fill the device target and the raw policy output for the same candidate.
pub struct FragmentStep<'a> {
    pub positions_rad: &'a mut [f64],
    /// Empty for modes that do not consume policy action history.
    pub raw_action: &'a mut [f64],
    pub control: &'a mut StepControl,
}

impl<'a> FragmentOutput<'a> {
    pub fn new(
        axes: usize,
        positions: &'a mut [f64],
        action_width: usize,
        actions: &'a mut [f64],
        control: &'a mut [StepControl],
    ) -> Self {
        Self {
            axes,
            action_width,
            positions,
            actions,
            control,
        }
    }

    pub fn step(&mut self, offset: usize) -> Option<FragmentStep<'_>> {
        let position = offset.checked_mul(self.axes)?;
        let action = offset.checked_mul(self.action_width)?;
        Some(FragmentStep {
            positions_rad: self
                .positions
                .get_mut(position..position.checked_add(self.axes)?)?,
            raw_action: self
                .actions
                .get_mut(action..action.checked_add(self.action_width)?)?,
            control: self.control.get_mut(offset)?,
        })
    }
}

/// Destination, nominal holding command, and effective joint limits of a qualified policy entry.
#[derive(Clone, Debug)]
pub struct PoweredEntryAxis {
    pub joint: String,
    /// Target measured joint posture at the receiving mode's entry.
    pub position_rad: f64,
    /// Calibrated nominal holding command at the receiving mode's entry posture.
    pub hold_target_rad: f64,
    pub limits_rad: [f64; 2],
    pub tolerance_rad: f64,
}

/// Evaluations may complete out of order. All mutable algorithm history lives
/// in PolicyState and reaches this port only through immutable snapshots.
pub trait ControlPolicy: Send + Sync {
    /// Return the entry used by this policy after all joint ranges are bound.
    fn powered_entry(&self) -> Option<Vec<PoweredEntryAxis>> {
        None
    }

    /// Return the schedule derived from the model and its bound reference.
    fn transition_schedule(&self) -> Option<TransitionSchedule> {
        None
    }

    /// Qualify fresh inertial and joint evidence before opening or enabling a motion mode.
    fn qualify_entry(
        &self,
        _feedback: &dyn JointFeedback,
        _body: BodyObservation,
    ) -> io::Result<()> {
        Ok(())
    }

    /// A feedback-qualified transition uses an open manual slot grid.
    fn feedback_transition(&self) -> bool {
        false
    }

    /// The selected policy needs an open manual grid for preparation or completion.
    fn requires_manual_grid(&self) -> bool {
        self.feedback_transition()
    }

    /// Called before publishing the run binding. Joint names are in body order.
    fn validate_layout(
        &self,
        _joints: &[&str],
        _snapshot_words: usize,
        _action_words: usize,
    ) -> io::Result<()> {
        Ok(())
    }

    /// Digest of the model bytes loaded by an artifact-backed policy.
    fn model_sha256(&self) -> Option<&str> {
        None
    }

    /// Number of terminal slots bound to a qualified receiving posture.
    /// A continuous session extends this terminal control while it waits.
    fn support_tail_slots(&self) -> Option<std::num::NonZeroU32> {
        None
    }

    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()>;
}
