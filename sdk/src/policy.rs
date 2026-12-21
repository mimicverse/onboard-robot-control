// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation policy observation, state, inference mailbox tag, and step-control types.

use crate::skill::SkillInput;
#[cfg(feature = "json-rpc")]
use serde::{Deserialize, Serialize};
use std::{fmt, io, num::NonZeroU32, time::Duration};

/// Compact zero-allocation error classification for 50 Hz RT policy stepping paths
/// (`PolicyState::advance`, entry-gate qualification, tracking guards, and completion settling).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolicyStepError {
    MissingObservation = 1,
    SnapshotWidthMismatch = 2,
    JointCountMismatch = 3,
    JointLayoutMismatch = 4,
    InvalidGravity = 5,
    InvalidAngularVelocity = 6,
    EntryPoseOutsideWindow = 7,
    TrackingAngularVelocityExceeded = 8,
    TrackingOutsideWindow = 9,
    SequenceOutOfOrder = 10,
    MissingPreviousAction = 11,
    FeedbackOutOfSequence = 12,
    GridDidNotAdvance = 13,
    EndpointHoldOrientationFault = 14,
    EndpointSettlingTimeout = 15,
    InvalidCommandInput = 16,
}

impl PolicyStepError {
    /// Returns a static diagnostic message with zero heap allocations.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MissingObservation => "required policy observation or feedback sample is missing",
            Self::SnapshotWidthMismatch => "policy observation snapshot buffer width mismatch",
            Self::JointCountMismatch => "joint feedback count differs from bound policy layout",
            Self::JointLayoutMismatch => "joint feedback differs from bound HAL assembly layout",
            Self::InvalidGravity => "projected gravity vector must be finite and non-zero",
            Self::InvalidAngularVelocity => "body angular velocity must be finite",
            Self::EntryPoseOutsideWindow => {
                "program entry pose or orientation is outside the qualified window"
            }
            Self::TrackingAngularVelocityExceeded => {
                "program body angular velocity exceeded tracking limit"
            }
            Self::TrackingOutsideWindow => "program body feedback is outside the qualified window",
            Self::SequenceOutOfOrder => "policy observation sequence is out of order",
            Self::MissingPreviousAction => "missing or mismatched previous policy action slice",
            Self::FeedbackOutOfSequence => "program feedback timestamp is out of sequence",
            Self::GridDidNotAdvance => "program feedback did not advance the motion grid",
            Self::EndpointHoldOrientationFault => {
                "endpoint hold orientation guard stopped the action"
            }
            Self::EndpointSettlingTimeout => "program did not settle at its endpoint",
            Self::InvalidCommandInput => "skill input channel missing or out of bounds",
        }
    }

    /// Converts this zero-allocation RT error into an owned [`io::Error`] strictly off-RT.
    pub fn into_io_error(self) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, self.as_str())
    }
}

impl fmt::Display for PolicyStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for PolicyStepError {}

/// Single-flight inference mailbox tag separating generations, slots, and deadlines.
///
/// Any inference result whose tag does not match the active RT execution tag or whose
/// deadline has passed is permanently discarded and never applied or written into history.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct InferenceTag {
    pub generation: u64,
    pub policy_idx: u32,
    pub slot: u64,
    pub submit_deadline_ns: u64,
}

/// One qualified joint sample on the unified `CLOCK_MONOTONIC` nanosecond domain.
#[derive(Clone, Copy, Debug)]
pub struct Sample<'a> {
    pub joint: &'a str,
    pub position_rad: f64,
    pub velocity_rad_per_s: Option<f64>,
    pub first_observed_ns: u64,
    pub last_observed_ns: u64,
}

/// Read-only view of a qualified body joint batch in assembly order.
pub trait JointFeedback {
    fn sample(&self, index: usize) -> Option<Sample<'_>>;
    fn joint_count(&self) -> usize;
}

/// Hardware- and skill-agnostic reference supplied to a policy on each 50 Hz cycle.
#[derive(Clone, Copy)]
pub enum PolicyReference<'a> {
    SkillInput(&'a SkillInput),
    TimedPolicy { elapsed: Duration },
}

/// Complete control grid required by a loaded finite timed policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedPolicySchedule {
    pub period: Duration,
    pub slots: NonZeroU32,
}

/// Calibrated inertial data in the body frame on unified `CLOCK_MONOTONIC` nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct BodyObservation {
    pub angular_velocity_rad_per_s: [f64; 3],
    pub projected_gravity: [f64; 3],
    pub orientation_wxyz: Option<[f64; 4]>,
    pub first_observed_ns: u64,
    pub last_observed_ns: u64,
}

/// Per-cycle immutable policy observation view.
#[derive(Clone, Copy)]
pub struct PolicyObservation<'a> {
    pub sequence: u64,
    pub reference: PolicyReference<'a>,
    pub feedback: &'a dyn JointFeedback,
    pub body: Option<BodyObservation>,
    pub previous_action: Option<&'a [f64]>,
    pub previous_targets_rad: &'a [f64],
    pub cutoff_ns: u64,
    pub deadline_ns: u64,
}

/// Stateful per-execution policy history builder (pre-allocated once off-RT, zero-alloc in `advance`).
pub trait PolicyState: Send {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        snapshot: &mut [f64],
    ) -> Result<MotionStage, PolicyStepError>;

    /// Binds an optional pre-resolved `source_policy_idx` for a source-bound receiver handoff
    /// start. Zero heap allocations on the 50 Hz RT thread.
    fn set_handoff_source_rt(&mut self, _source_policy_idx: Option<usize>) {}
}

/// Stage reported by `PolicyState::advance`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MotionStage {
    #[default]
    Actor,
    HoldingEndpoint,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProgramProgress {
    #[default]
    InProgress,
    Complete,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepControl {
    pub progress: ProgramProgress,
}
