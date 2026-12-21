// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation observation history ring, per-term delay caches, and
//! `PolicyState::advance` snapshot builder.

use super::{program::ProgramMotion, receiver};
use crate::{
    admission::{Axis, MatchedEntryPose, QualifiedEntryGate, SettlingLimits},
    contract::{ActionHistoryReset, HistoryLayout, ObservationTerm, ResolvedObservationLayout},
};
use onboard_robot_control_sdk::{
    BodyObservation, MotionStage, PolicyObservation, PolicyReference, PolicyState, PolicyStepError,
    SkillInput, ticks_to_physical,
};
use std::sync::Arc;

pub(crate) struct History {
    pub(crate) entry_gate: Arc<QualifiedEntryGate>,
    pub(crate) layout: Arc<ResolvedObservationLayout>,
    pub(crate) axes: Arc<[Axis]>,
    pub(crate) command_channels: Arc<[(String, i32)]>,
    pub(crate) motion: Option<Arc<ProgramMotion>>,
    pub(crate) reset: ActionHistoryReset,
    pub(crate) previous_sequence: Option<u64>,
    pub(crate) previous_positions_rel: Vec<f64>,
    pub(crate) previous_velocities: Vec<f64>,
    pub(crate) previous_body: [f64; 6],
    pub(crate) positions_rel_scratch: Vec<f64>,
    pub(crate) velocities_scratch: Vec<f64>,
    pub(crate) entry_action_scratch: Vec<f64>,
    pub(crate) command_scratch: Vec<f64>,
    pub(crate) step_ring: Vec<f64>,
    pub(crate) completion: Option<SettlingLimits>,
    pub(crate) completion_state: receiver::CompletionState,
    pub(crate) handoff_source_policy_idx: Option<usize>,
}

pub(crate) struct HistoryInit {
    pub(crate) entry_gate: Arc<QualifiedEntryGate>,
    pub(crate) layout: Arc<ResolvedObservationLayout>,
    pub(crate) axes: Arc<[Axis]>,
    pub(crate) command_channels: Arc<[(String, i32)]>,
    pub(crate) motion: Option<Arc<ProgramMotion>>,
    pub(crate) reset: ActionHistoryReset,
    pub(crate) completion: Option<SettlingLimits>,
}

impl History {
    /// Pre-allocates RT observation buffers ONCE off-RT.
    pub(crate) fn new(init: HistoryInit) -> Self {
        let count = init.axes.len();
        let ring_len = init.layout.step_width * init.layout.history_steps;
        let command_width = init.layout.command_width;
        Self {
            entry_gate: init.entry_gate,
            layout: init.layout,
            axes: init.axes,
            command_channels: init.command_channels,
            motion: init.motion,
            reset: init.reset,
            previous_sequence: None,
            previous_positions_rel: vec![0.0; count],
            previous_velocities: vec![0.0; count],
            previous_body: [0.0; 6],
            positions_rel_scratch: vec![0.0; count],
            velocities_scratch: vec![0.0; count],
            entry_action_scratch: vec![0.0; count],
            command_scratch: vec![0.0; command_width],
            step_ring: vec![0.0; ring_len],
            completion: init.completion,
            completion_state: receiver::CompletionState::default(),
            handoff_source_policy_idx: None,
        }
    }
}

pub(super) fn extract_channel_command(
    input: &SkillInput,
    channels: &[(String, i32)],
    out: &mut [f64],
) -> Result<(), PolicyStepError> {
    if out.len() != channels.len() {
        return Err(PolicyStepError::InvalidCommandInput);
    }
    for (dst, (channel_id, scale_exp)) in out.iter_mut().zip(channels) {
        let ticks = input
            .channels
            .iter()
            .find(|c| c.channel_id == *channel_id)
            .map(|c| c.value_ticks)
            .ok_or(PolicyStepError::InvalidCommandInput)?;
        *dst = ticks_to_physical(ticks, *scale_exp)
            .map_err(|_| PolicyStepError::InvalidCommandInput)?;
    }
    Ok(())
}

impl History {
    #[inline]
    fn prepare_command_rt(
        &mut self,
        observation: &PolicyObservation<'_>,
        body: BodyObservation,
        first: bool,
    ) -> Result<MatchedEntryPose, PolicyStepError> {
        match (&self.motion, observation.reference) {
            (None, PolicyReference::SkillInput(input)) => {
                extract_channel_command(input, &self.command_channels, &mut self.command_scratch)?;
                Ok(MatchedEntryPose::Direct(0))
            }
            (Some(motion), PolicyReference::TimedPolicy { elapsed }) => {
                let pitch_rad = motion.write_command_rt(elapsed, &mut self.command_scratch)?;
                let matched_pose = if first {
                    let Some(matched) = self.entry_gate.qualify_ready_with_handoff_rt(
                        &self.axes,
                        observation.feedback,
                        body,
                        self.handoff_source_policy_idx,
                    )?
                    else {
                        return Err(PolicyStepError::EntryPoseOutsideWindow);
                    };
                    matched
                } else {
                    motion.check_tracking_rt(body, pitch_rad)?;
                    MatchedEntryPose::Direct(0)
                };
                Ok(matched_pose)
            }
            _ => Err(PolicyStepError::MissingObservation),
        }
    }

    #[inline]
    fn ingest_feedback_rt(
        &mut self,
        observation: &PolicyObservation<'_>,
        body: BodyObservation,
        first: bool,
        matched_pose: MatchedEntryPose,
    ) -> Result<[f64; 6], PolicyStepError> {
        if observation.feedback.joint_count() != self.axes.len() {
            return Err(PolicyStepError::JointCountMismatch);
        }
        let mut actor_body = [0.0; 6];
        actor_body[..3].copy_from_slice(&body.angular_velocity_rad_per_s);
        actor_body[3..].copy_from_slice(&body.projected_gravity);

        self.entry_action_scratch.fill(0.0);
        let reset_targets = if first
            && self.reset == ActionHistoryReset::EntryPosition
            && self.completion.is_some()
        {
            self.entry_gate.reset_targets(matched_pose)
        } else {
            None
        };

        for axis in self.axes.iter() {
            let sample = observation
                .feedback
                .sample(axis.hal_index)
                .ok_or(PolicyStepError::MissingObservation)?;
            if sample.joint != axis.body {
                return Err(PolicyStepError::JointLayoutMismatch);
            }
            self.positions_rel_scratch[axis.position] = axis.relative_position(sample.position_rad);
            self.velocities_scratch[axis.velocity] = sample
                .velocity_rad_per_s
                .ok_or(PolicyStepError::MissingObservation)?;
            if first && self.reset == ActionHistoryReset::EntryPosition {
                let entry_target = reset_targets.map_or(sample.position_rad, |t| t[axis.hal_index]);
                self.entry_action_scratch[axis.action] = axis.invert_action(entry_target);
            }
        }

        match self.previous_sequence {
            None if first => {}
            Some(prior) if prior.checked_add(1) == Some(observation.sequence) => {}
            _ => return Err(PolicyStepError::SequenceOutOfOrder),
        }
        Ok(actor_body)
    }
}

#[inline]
fn select_previous_action_rt<'a>(
    previous_action: Option<&'a [f64]>,
    entry_action_scratch: &'a [f64],
    axis_count: usize,
    reset: ActionHistoryReset,
    first: bool,
) -> Result<&'a [f64], PolicyStepError> {
    match previous_action {
        Some(action) if action.len() == axis_count => Ok(action),
        Some(_) => Err(PolicyStepError::MissingPreviousAction),
        None if reset == ActionHistoryReset::ZeroAction || first => Ok(entry_action_scratch),
        None => Err(PolicyStepError::MissingPreviousAction),
    }
}

#[inline]
pub(super) fn write_history_rt(
    layout: &ResolvedObservationLayout,
    step_ring: &mut [f64],
    initialized: bool,
    inputs: StepVectorInputs<'_>,
    obs_snapshot: &mut [f64],
) {
    let step_w = layout.step_width;
    let h_steps = layout.history_steps;
    let newest_start = (h_steps - 1) * step_w;
    if initialized && h_steps > 1 {
        step_ring.copy_within(step_w.., 0);
    }
    fill_step_vector(
        layout,
        &mut step_ring[newest_start..newest_start + step_w],
        inputs,
    );
    if !initialized {
        for s in 0..(h_steps - 1) {
            step_ring.copy_within(newest_start..newest_start + step_w, s * step_w);
        }
    }

    match layout.history_layout {
        HistoryLayout::SingleStep | HistoryLayout::StepMajor { .. } => {
            obs_snapshot.copy_from_slice(step_ring);
        }
        HistoryLayout::TermMajor { .. } => {
            let mut cursor = 0usize;
            for (_, offset, width) in &layout.terms {
                for s in 0..h_steps {
                    let src_start = s * step_w + *offset;
                    obs_snapshot[cursor..cursor + *width]
                        .copy_from_slice(&step_ring[src_start..src_start + *width]);
                    cursor += *width;
                }
            }
        }
    }
}

impl PolicyState for History {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        snapshot: &mut [f64],
    ) -> Result<MotionStage, PolicyStepError> {
        let obs_width = self.layout.total_width;
        let axis_count = self.axes.len();
        if snapshot.len() != obs_width {
            return Err(PolicyStepError::SnapshotWidthMismatch);
        }
        let body = observation
            .body
            .ok_or(PolicyStepError::MissingObservation)?;
        let first = observation.sequence == 0;

        let matched_pose = self.prepare_command_rt(&observation, body, first)?;
        let actor_body = self.ingest_feedback_rt(&observation, body, first, matched_pose)?;
        let action_slice = select_previous_action_rt(
            observation.previous_action,
            &self.entry_action_scratch,
            axis_count,
            self.reset,
            first,
        )?;

        let completion_stage =
            if let (Some(limits), Some(motion), PolicyReference::TimedPolicy { elapsed }) =
                (self.completion, &self.motion, observation.reference)
            {
                Some(self.completion_state.advance(
                    limits,
                    motion,
                    receiver::ProgramFrame {
                        elapsed,
                        observation,
                        axes: &self.axes,
                        velocities: &self.velocities_scratch,
                    },
                )?)
            } else {
                None
            };

        let (prev_pos_for_step, prev_vel_for_step, prev_body_for_step) =
            if self.previous_sequence.is_none() {
                (
                    self.positions_rel_scratch.as_slice(),
                    self.velocities_scratch.as_slice(),
                    &actor_body,
                )
            } else {
                (
                    self.previous_positions_rel.as_slice(),
                    self.previous_velocities.as_slice(),
                    &self.previous_body,
                )
            };

        write_history_rt(
            &self.layout,
            &mut self.step_ring,
            self.previous_sequence.is_some(),
            StepVectorInputs {
                actor_body: &actor_body,
                previous_body: prev_body_for_step,
                positions_rel: &self.positions_rel_scratch,
                previous_positions_rel: prev_pos_for_step,
                velocities: &self.velocities_scratch,
                previous_velocities: prev_vel_for_step,
                actions: action_slice,
                command: &self.command_scratch,
            },
            snapshot,
        );

        self.previous_sequence = Some(observation.sequence);
        self.previous_positions_rel
            .copy_from_slice(&self.positions_rel_scratch);
        self.previous_velocities
            .copy_from_slice(&self.velocities_scratch);
        self.previous_body = actor_body;

        Ok(completion_stage.unwrap_or(MotionStage::Actor))
    }

    fn set_handoff_source_rt(&mut self, source_policy_idx: Option<usize>) {
        self.handoff_source_policy_idx = source_policy_idx;
    }
}

pub(super) struct StepVectorInputs<'a> {
    pub(super) actor_body: &'a [f64; 6],
    pub(super) previous_body: &'a [f64; 6],
    pub(super) positions_rel: &'a [f64],
    pub(super) previous_positions_rel: &'a [f64],
    pub(super) velocities: &'a [f64],
    pub(super) previous_velocities: &'a [f64],
    pub(super) actions: &'a [f64],
    pub(super) command: &'a [f64],
}

#[inline]
fn fill_step_vector(
    layout: &ResolvedObservationLayout,
    dst: &mut [f64],
    inputs: StepVectorInputs<'_>,
) {
    for (term, offset, width) in &layout.terms {
        let delayed = term.delay_ticks() == 1;
        let src: &[f64] = match term {
            ObservationTerm::BaseAngularVelocity { .. } => {
                if delayed {
                    &inputs.previous_body[..3]
                } else {
                    &inputs.actor_body[..3]
                }
            }
            ObservationTerm::ProjectedGravity { .. } => {
                if delayed {
                    &inputs.previous_body[3..6]
                } else {
                    &inputs.actor_body[3..6]
                }
            }
            ObservationTerm::JointPositions { .. } => {
                if delayed {
                    inputs.previous_positions_rel
                } else {
                    inputs.positions_rel
                }
            }
            ObservationTerm::JointVelocities { .. } => {
                if delayed {
                    inputs.previous_velocities
                } else {
                    inputs.velocities
                }
            }
            ObservationTerm::PreviousActions => inputs.actions,
            ObservationTerm::Command { .. } => inputs.command,
        };
        dst[*offset..*offset + *width].copy_from_slice(src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        contract::{PolicyIoContract, TensorSpec},
        execution::program::SelfContainedProgram,
    };
    use onboard_robot_control_sdk::{JointFeedback, Sample};
    use std::time::Duration;

    struct SingleJointFb;
    impl JointFeedback for SingleJointFb {
        fn joint_count(&self) -> usize {
            1
        }
        fn sample(&self, index: usize) -> Option<Sample<'_>> {
            (index == 0).then_some(Sample {
                joint: "j0",
                position_rad: 0.0,
                velocity_rad_per_s: Some(0.0),
                first_observed_ns: 1,
                last_observed_ns: 1,
            })
        }
    }

    #[test]
    fn timed_history_rejects_command_dimension_mismatch_instead_of_truncating_or_padding() {
        let make_layout = |command_width: usize| {
            let contract = PolicyIoContract {
                contract_version: 2,
                model_version: "cmd-parity-test".into(),
                sha256: "a".repeat(64),
                input: TensorSpec {
                    name: "obs".into(),
                    dtype: "float32".into(),
                    shape: [1, 3 + 1 + command_width],
                },
                output: TensorSpec {
                    name: "act".into(),
                    dtype: "float32".into(),
                    shape: [1, 1],
                },
                observation_terms: vec![
                    ObservationTerm::ProjectedGravity { delay_ticks: 0 },
                    ObservationTerm::JointPositions { delay_ticks: 0 },
                    ObservationTerm::Command {
                        width: command_width,
                        channel_ids: Vec::new(),
                    },
                ],
                history_layout: HistoryLayout::SingleStep,
                command_semantics: "normalized_phase".into(),
                position_joints: vec!["j0".into()],
                velocity_joints: vec!["j0".into()],
                action_joints: vec!["j0".into()],
                action_history_reset: ActionHistoryReset::ZeroAction,
            };
            contract.resolve_layout().unwrap()
        };

        let axes = Arc::from(vec![Axis {
            hal_index: 0,
            body: "j0".into(),
            position: 0,
            velocity: 0,
            action: 0,
            home: 0.0,
            offset: 0.0,
            scale: 1.0,
            bounds: None,
            handoff_target: None,
        }]);
        let gate = Arc::new(
            QualifiedEntryGate::from_single([0.0, 0.0, -1.0], vec![0.0], None, 0.5, 0.5, None)
                .unwrap(),
        );
        // Program built for width=3, but History layout expects width=2 -> MUST fail closed!
        let motion = Arc::new(
            ProgramMotion::self_contained(
                SelfContainedProgram {
                    period: Duration::from_millis(20),
                    tracking_angular_speed_rad_per_s: 5.0,
                    target_projected_gravity: Some([0.0, 0.0, -1.0]),
                    phase_ramp_duration: Some(Duration::from_millis(200)),
                },
                None,
                3,
            )
            .unwrap(),
        );
        let layout_mismatch = Arc::new(make_layout(2));
        let mut hist = History::new(HistoryInit {
            entry_gate: Arc::clone(&gate),
            layout: Arc::clone(&layout_mismatch),
            axes: Arc::clone(&axes),
            command_channels: Arc::from(Vec::new()),
            motion: Some(Arc::clone(&motion)),
            reset: ActionHistoryReset::ZeroAction,
            completion: None,
        });
        let mut snap = vec![0.0; layout_mismatch.total_width];
        let err = hist
            .advance(
                PolicyObservation {
                    sequence: 0,
                    reference: PolicyReference::TimedPolicy {
                        elapsed: Duration::from_millis(20),
                    },
                    feedback: &SingleJointFb,
                    body: Some(BodyObservation {
                        angular_velocity_rad_per_s: [0.0; 3],
                        projected_gravity: [0.0, 0.0, -1.0],
                        orientation_wxyz: None,
                        first_observed_ns: 1,
                        last_observed_ns: 1,
                    }),
                    previous_action: None,
                    previous_targets_rad: &[0.0],
                    cutoff_ns: 0,
                    deadline_ns: 0,
                },
                &mut snap,
            )
            .unwrap_err();
        assert_eq!(err, PolicyStepError::InvalidCommandInput);

        // Matching width=3 succeeds with exact phase ramp value in slot 0.
        let layout_ok = Arc::new(make_layout(3));
        let mut hist_ok = History::new(HistoryInit {
            entry_gate: gate,
            layout: Arc::clone(&layout_ok),
            axes,
            command_channels: Arc::from(Vec::new()),
            motion: Some(motion),
            reset: ActionHistoryReset::ZeroAction,
            completion: None,
        });
        let mut snap_ok = vec![0.0; layout_ok.total_width];
        hist_ok
            .advance(
                PolicyObservation {
                    sequence: 0,
                    reference: PolicyReference::TimedPolicy {
                        elapsed: Duration::from_millis(100),
                    },
                    feedback: &SingleJointFb,
                    body: Some(BodyObservation {
                        angular_velocity_rad_per_s: [0.0; 3],
                        projected_gravity: [0.0, 0.0, -1.0],
                        orientation_wxyz: None,
                        first_observed_ns: 1,
                        last_observed_ns: 1,
                    }),
                    previous_action: None,
                    previous_targets_rad: &[0.0],
                    cutoff_ns: 0,
                    deadline_ns: 0,
                },
                &mut snap_ok,
            )
            .unwrap();
        assert!((snap_ok[4] - 0.5).abs() < 1e-12);
        assert_eq!(snap_ok[5], 0.0);
        assert_eq!(snap_ok[6], 0.0);

        // ReferenceMotion (width=3) MUST fail closed on width=2 or width=4 instead of truncating/padding!
        let ref_motion = Arc::new(ProgramMotion::synthetic_reference_for_test(
            Duration::from_millis(20),
            std::num::NonZeroU32::new(10).unwrap(),
            0.25,
            5.0,
        ));
        for bad_width in [2usize, 4usize] {
            let bad_layout = Arc::new(make_layout(bad_width));
            let mut ref_hist = History::new(HistoryInit {
                entry_gate: Arc::new(
                    QualifiedEntryGate::from_single(
                        [0.0, 0.0, -1.0],
                        vec![0.0],
                        None,
                        0.5,
                        0.5,
                        None,
                    )
                    .unwrap(),
                ),
                layout: Arc::clone(&bad_layout),
                axes: Arc::from(vec![Axis {
                    hal_index: 0,
                    body: "j0".into(),
                    position: 0,
                    velocity: 0,
                    action: 0,
                    home: 0.0,
                    offset: 0.0,
                    scale: 1.0,
                    bounds: None,
                    handoff_target: None,
                }]),
                command_channels: Arc::from(Vec::new()),
                motion: Some(Arc::clone(&ref_motion)),
                reset: ActionHistoryReset::ZeroAction,
                completion: None,
            });
            let mut bad_snap = vec![0.0; bad_layout.total_width];
            let ref_err = ref_hist
                .advance(
                    PolicyObservation {
                        sequence: 0,
                        reference: PolicyReference::TimedPolicy {
                            elapsed: Duration::ZERO,
                        },
                        feedback: &SingleJointFb,
                        body: Some(BodyObservation {
                            angular_velocity_rad_per_s: [0.0; 3],
                            projected_gravity: [0.0, 0.0, -1.0],
                            orientation_wxyz: None,
                            first_observed_ns: 1,
                            last_observed_ns: 1,
                        }),
                        previous_action: None,
                        previous_targets_rad: &[0.0],
                        cutoff_ns: 0,
                        deadline_ns: 0,
                    },
                    &mut bad_snap,
                )
                .unwrap_err();
            assert_eq!(ref_err, PolicyStepError::InvalidCommandInput);
        }
    }
}
