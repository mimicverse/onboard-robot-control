// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_robot_control_core::{
    BodyFeedback as CoreBodyFeedback, PolicyMode, ReferenceInput, TransitionInput, WalkInput,
};
use onboard_robot_control_sdk::{BodyObservation, ControlPolicy, PolicyState};
use std::{
    collections::BTreeMap, io, num::NonZeroUsize, ops::RangeInclusive, sync::Arc, time::Duration,
};

pub use onboard_robot_control_core::{
    JointPositionCondition, MissingCandidate, PlaybackJoint, PrefixEvidence, WalkAcceleration,
};

/// A publisher for the body observations shared by the bound locomotion modes.
#[derive(Clone)]
pub struct BodyFeedback(Arc<CoreBodyFeedback>);

impl BodyFeedback {
    pub fn new(gravity_norm_tolerance: f64) -> io::Result<Self> {
        CoreBodyFeedback::new(gravity_norm_tolerance).map(|body| Self(Arc::new(body)))
    }

    /// Publish an observation from the assembled source, or withdraw it on loss.
    pub fn publish(&self, sample: Option<BodyObservation>) -> io::Result<()> {
        self.0.publish(sample)
    }

    /// Report whether a published body observation is currently available within the window.
    pub fn available(&self, max_age: Duration, max_span: Duration) -> bool {
        self.0.available(max_age, max_span)
    }

    pub(crate) fn into_core(self) -> Arc<CoreBodyFeedback> {
        self.0
    }
}

/// The loaded evaluator and the storage it requires for one policy instance.
pub struct PolicyEvaluation {
    pub evaluator: Arc<dyn ControlPolicy>,
    pub new_state: Option<Box<dyn Fn() -> Box<dyn PolicyState> + Send + Sync>>,
    pub snapshot_words: usize,
    pub action_words: usize,
}

/// The reference family and velocity bounds selected by the locomotion profile.
pub enum LocomotionReference {
    Walk {
        forward_m_per_s: RangeInclusive<f64>,
        lateral_m_per_s: RangeInclusive<f64>,
        yaw_rad_per_s: RangeInclusive<f64>,
    },
    Transition,
}

/// Time limits on the observation and the interval shared with joint feedback.
pub struct BodyObservationLimits {
    pub max_age: Duration,
    pub max_span: Duration,
}

/// A prepared tracking mode for the managed Body entry point.
pub struct BodyPolicy(pub(crate) PolicyMode);

impl BodyPolicy {
    /// Bind a Walk or Transition evaluator to the normal locomotion protection.
    pub fn locomotion(
        evaluation: PolicyEvaluation,
        reference: LocomotionReference,
        body: &BodyFeedback,
        limits: BodyObservationLimits,
        submission_budget: Duration,
    ) -> Self {
        let body = Arc::clone(&body.0);
        let BodyObservationLimits { max_age, max_span } = limits;
        let input = match reference {
            LocomotionReference::Walk {
                forward_m_per_s,
                lateral_m_per_s,
                yaw_rad_per_s,
            } => ReferenceInput::Walk(WalkInput {
                forward_m_per_s,
                lateral_m_per_s,
                yaw_rad_per_s,
                manual_acceleration: None,
                body,
                max_observation_age: max_age,
                max_observation_span: max_span,
            }),
            LocomotionReference::Transition => ReferenceInput::Transition(TransitionInput {
                body,
                max_observation_age: max_age,
                max_observation_span: max_span,
            }),
        };
        Self::protected(input, evaluation, submission_budget)
    }

    /// Apply the assembled acceleration limit to nonzero manual Walk input.
    pub fn with_manual_walk_acceleration(
        mut self,
        acceleration: WalkAcceleration,
    ) -> io::Result<Self> {
        let ReferenceInput::Walk(walk) = &mut self.0.input else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "acceleration requires a Walk mode",
            ));
        };
        walk.manual_acceleration = Some(acceleration);
        Ok(self)
    }

    /// Bind a stateless playback evaluator to the configured joint limits.
    pub fn playback(
        evaluator: impl ControlPolicy + 'static,
        joints: BTreeMap<String, PlaybackJoint>,
        submission_budget: Duration,
    ) -> Self {
        Self::protected(
            ReferenceInput::Playback(joints),
            PolicyEvaluation {
                evaluator: Arc::new(evaluator),
                new_state: None,
                snapshot_words: 0,
                action_words: 0,
            },
            submission_budget,
        )
    }

    /// Bind a position reference with its explicitly qualified execution shape.
    pub fn positions(
        evaluation: PolicyEvaluation,
        horizon: NonZeroUsize,
        workers: NonZeroUsize,
        prefix_evidence: PrefixEvidence,
        missing: MissingCandidate,
        submission_budget: Duration,
    ) -> Self {
        Self(PolicyMode {
            input: ReferenceInput::Positions,
            evaluator: evaluation.evaluator,
            new_state: evaluation.new_state,
            snapshot_words: evaluation.snapshot_words,
            action_words: evaluation.action_words,
            horizon,
            workers,
            submission_budget,
            prefix_evidence,
            missing,
        })
    }

    fn protected(
        input: ReferenceInput,
        evaluation: PolicyEvaluation,
        submission_budget: Duration,
    ) -> Self {
        Self(PolicyMode {
            input,
            evaluator: evaluation.evaluator,
            new_state: evaluation.new_state,
            snapshot_words: evaluation.snapshot_words,
            action_words: evaluation.action_words,
            horizon: NonZeroUsize::MIN,
            workers: NonZeroUsize::MIN,
            submission_budget,
            prefix_evidence: PrefixEvidence::Adoption,
            missing: MissingCandidate::Protect,
        })
    }
}
