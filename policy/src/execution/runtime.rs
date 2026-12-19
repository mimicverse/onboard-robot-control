// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Process-wide pinned ONNX Runtime setup, single-read verified `SkillPolicy` loading
//! from ORT-free [`CompiledSkillPlan`], and zero-allocation 50 Hz RT policy evaluation
//! (`evaluate_direct`).

pub use super::compiled::{CompiledSkillPlan, VerifiedOnnxModel};
use super::{
    compiled::{CompiledChannelPlan, CompiledReferencePlan, CompiledSelfContainedPlan},
    engine::{self, Engine, EntrySource, EvaluationFailureKind, QualifiedModel},
    observation::{History, HistoryInit},
    program::{ProgramMotion, ReferenceProgramSource, SelfContainedProgram},
};
use crate::{
    admission::{Axis, EntryGate, Joint, JointGoalRange, QualifiedEntryGate, SettlingLimits},
    contract::{
        ActionHistoryReset, ObservationTerm, PolicyIoContract, ResolvedObservationLayout,
        ValidatedPolicyContract, intersect_finite_intervals, invalid, validate_finite_interval,
    },
};
use onboard_robot_control_sdk::{
    BodyObservation, JointFeedback, PolicyState, PolicyStepError, SkillChannelSpec,
    TimedPolicySchedule, ValidatedSkillChannels, monotonic_ns,
};
use std::{
    io,
    num::NonZeroUsize,
    path::Path,
    sync::{Arc, Mutex},
};

/// Process-wide pinned ONNX Runtime library handle.
pub struct Runtime {
    _installed: (),
}

impl Runtime {
    /// Initialize the process with the pinned ONNX Runtime shared library before loading any models.
    pub fn open(library: &Path) -> io::Result<Self> {
        engine::install_runtime(library)?;
        Ok(Self { _installed: () })
    }

    /// Loads and warms a policy directly from an already-compiled ORT-free [`CompiledSkillPlan`]
    /// (`intra_threads = 1`), performing zero duplicate parsing, validation, or disk reads.
    pub fn load_compiled_policy(
        &self,
        model: &VerifiedOnnxModel,
        validated: &ValidatedPolicyContract,
        compiled: CompiledSkillPlan,
        joints: &[Joint<'_>],
    ) -> io::Result<SkillPolicy> {
        load_compiled_inner(
            model,
            validated.contract(),
            validated.layout().clone(),
            compiled,
            joints,
            NonZeroUsize::MIN,
        )
    }

    /// Load and warm a channel-driven policy from already-verified ONNX bytes and parsed
    /// `PolicyIoContract` (`intra_threads = 1`), performing zero duplicate disk reads or parses.
    pub fn load_channel_policy_verified(
        &self,
        model: &VerifiedOnnxModel,
        contract: &PolicyIoContract,
        entry: EntryGate,
        channels: &[SkillChannelSpec],
        joints: &[Joint<'_>],
    ) -> io::Result<SkillPolicy> {
        let validated = ValidatedPolicyContract::new(contract.clone())?;
        let validated_channels = ValidatedSkillChannels::new(channels.to_vec()).map_err(invalid)?;
        let body_joints: Vec<String> = joints.iter().map(|j| j.body_joint.to_owned()).collect();
        let compiled = CompiledSkillPlan::compile_channel_driven(
            model,
            &validated,
            validated_channels,
            entry,
            &body_joints,
            None,
        )?;
        self.load_compiled_policy(model, &validated, compiled, joints)
    }

    /// Load and warm a reference-guided timed program from already-verified ONNX bytes, parsed
    /// `PolicyIoContract`, and optional pre-read reference JSON bytes (`intra_threads = 1`).
    pub fn load_reference_program_verified(
        &self,
        model: &VerifiedOnnxModel,
        contract: &PolicyIoContract,
        source: ReferenceProgramSource<'_>,
        reference_bytes: Option<&[u8]>,
        joints: &[Joint<'_>],
    ) -> io::Result<SkillPolicy> {
        let validated = ValidatedPolicyContract::new(contract.clone())?;
        let compiled = CompiledSkillPlan::compile_reference_program(
            model,
            &validated,
            source,
            reference_bytes,
            None,
            None,
        )?;
        self.load_compiled_policy(model, &validated, compiled, joints)
    }

    /// Load and warm a self-contained timed program from already-verified ONNX bytes and parsed
    /// `PolicyIoContract` (`intra_threads = 1`), performing zero duplicate disk reads or parses.
    pub fn load_self_contained_program_verified(
        &self,
        model: &VerifiedOnnxModel,
        contract: &PolicyIoContract,
        source: SelfContainedProgram,
        entry: EntryGate,
        joints: &[Joint<'_>],
    ) -> io::Result<SkillPolicy> {
        let validated = ValidatedPolicyContract::new(contract.clone())?;
        let body_joints: Vec<String> = joints.iter().map(|j| j.body_joint.to_owned()).collect();
        let compiled = CompiledSkillPlan::compile_self_contained_program(
            model,
            &validated,
            source,
            entry,
            None,
            &body_joints,
            None,
        )?;
        self.load_compiled_policy(model, &validated, compiled, joints)
    }
}

/// Loaded ONNX policy and its qualified dynamic axis projection for one assembled skill.
pub struct SkillPolicy {
    layout: Arc<ResolvedObservationLayout>,
    axes: Arc<[Axis]>,
    command_channels: Arc<[(String, i32)]>,
    motion: Option<Arc<ProgramMotion>>,
    entry: Arc<QualifiedEntryGate>,
    reset: ActionHistoryReset,
    completion: Option<SettlingLimits>,
    engine: Mutex<Engine>,
}

impl SkillPolicy {
    /// Reads an ONNX model file ONCE, verifies `contract`, checks raw SHA-256 against
    /// `contract.sha256`, and qualifies inline protobuf metadata without initializing ORT.
    pub fn verify_onnx_file(
        model_path: &Path,
        contract: &PolicyIoContract,
    ) -> io::Result<VerifiedOnnxModel> {
        contract.validate()?;
        VerifiedOnnxModel::verify_inner(model_path, contract)
    }

    /// Reads an ONNX model file ONCE against an already-validated [`ValidatedPolicyContract`],
    /// avoiding redundant layout resolution while enforcing SHA-256 and inline metadata checks.
    pub fn verify_onnx_file_validated(
        model_path: &Path,
        validated: &ValidatedPolicyContract,
    ) -> io::Result<VerifiedOnnxModel> {
        VerifiedOnnxModel::verify_inner(model_path, validated.contract())
    }

    /// Zero-allocation structured inference entry point returning exact [`EvaluationFailureKind`].
    pub fn evaluate_direct(
        &self,
        state_snapshot: &[f64],
        cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        let obs_width = self.layout.total_width;
        let axis_count = self.axes.len();
        if state_snapshot.len() != obs_width
            || out_positions.len() != axis_count
            || out_raw_action.len() != axis_count
        {
            return Err(EvaluationFailureKind::InvalidObservationDim);
        }
        if cutoff_ns != 0 && monotonic_ns() >= cutoff_ns {
            return Err(EvaluationFailureKind::RuntimeError);
        }

        let mut primary_engine = self
            .engine
            .try_lock()
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        let action = primary_engine.run_f64(state_snapshot)?;
        for (i, &v) in action.iter().enumerate() {
            out_raw_action[i] = f64::from(v);
        }
        for axis in self.axes.iter() {
            let target = action[axis.action] * axis.scale + axis.offset;
            if !target.is_finite() {
                return Err(EvaluationFailureKind::NonFiniteOutput);
            }
            let target = f64::from(target);
            if let Some([low, high]) = axis.bounds {
                if !low.is_finite() || !high.is_finite() || low > high {
                    return Err(EvaluationFailureKind::ActionBoundsViolation);
                }
                out_positions[axis.hal_index] = target.clamp(low, high);
            } else {
                out_positions[axis.hal_index] = target;
            }
        }
        drop(primary_engine);

        if self.reset == ActionHistoryReset::EntryPosition {
            for axis in self.axes.iter() {
                let raw = axis.invert_action(out_positions[axis.hal_index]);
                if !raw.is_finite() {
                    return Err(EvaluationFailureKind::NonFiniteOutput);
                }
                out_raw_action[axis.action] = raw;
            }
        }
        Ok(())
    }

    pub fn action_width(&self) -> usize {
        self.axes.len()
    }

    pub fn timed_policy_schedule(&self) -> Option<TimedPolicySchedule> {
        self.motion.as_ref().and_then(|motion| motion.schedule())
    }

    pub fn snapshot_words(&self) -> usize {
        self.layout.total_width
    }

    /// Returns whether endpoint-hold completion tracking is enabled for this policy.
    pub fn has_completion(&self) -> bool {
        self.completion.is_some()
    }

    /// Primary entry pose joint positions in bound HAL assembly order.
    pub fn primary_entry_positions(&self) -> &[f64] {
        self.entry.primary_positions()
    }

    /// Primary entry pose projected gravity unit vector in body frame.
    pub fn primary_entry_gravity(&self) -> [f64; 3] {
        self.entry.primary_gravity()
    }

    /// Maximum allowed per-joint error (rad) for entry admission.
    pub fn entry_max_joint_error_rad(&self) -> f64 {
        self.entry.max_joint_error_rad()
    }

    /// Maximum allowed body gravity tilt error (rad) for entry admission.
    pub fn entry_gravity_error_rad(&self) -> f64 {
        self.entry.gravity_error_rad()
    }

    /// Optional maximum allowed body angular speed (rad/s) for entry admission.
    pub fn entry_angular_speed_rad_per_s(&self) -> Option<f64> {
        self.entry.angular_speed_rad_per_s()
    }

    /// Resolves source-bound `handoff_poses` `source_skill_id` names to precompiled catalog
    /// policy slot indices off-RT before sharing `SkillPolicy`.
    pub fn bind_handoff_sources(
        &mut self,
        resolve: impl Fn(&str) -> Option<usize>,
    ) -> io::Result<()> {
        let entry = Arc::get_mut(&mut self.entry)
            .ok_or_else(|| invalid("bind_handoff_sources requires an unbound SkillPolicy"))?;
        entry.bind_handoff_sources(resolve);
        Ok(())
    }

    /// Clears simulated 1-tick sensor observation delays off-RT (before sharing `SkillPolicy`)
    /// so real hardware deployments do not stack a software delay on top of physical bus/IMU latency.
    pub fn clear_sensor_delays(&mut self) -> io::Result<()> {
        let layout = Arc::get_mut(&mut self.layout)
            .ok_or_else(|| invalid("clear_sensor_delays requires an unbound SkillPolicy"))?;
        for (term, _, _) in &mut layout.terms {
            match term {
                ObservationTerm::BaseAngularVelocity { delay_ticks }
                | ObservationTerm::ProjectedGravity { delay_ticks }
                | ObservationTerm::JointPositions { delay_ticks }
                | ObservationTerm::JointVelocities { delay_ticks } => *delay_ticks = 0,
                ObservationTerm::PreviousActions | ObservationTerm::Command { .. } => {}
            }
        }
        Ok(())
    }

    /// Zero-allocation RT admission check of the bound entry gate against live feedback.
    ///
    /// Direct starts (`completed_source_policy_idx == None`) check `entry_gate.poses` ONLY;
    /// handoff starts (`Some(src_idx)`) ALSO admit matching source-bound `handoff_poses`.
    pub fn check_entry_ready_with_handoff_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
        completed_source_policy_idx: Option<usize>,
    ) -> Result<bool, PolicyStepError> {
        Ok(self
            .entry
            .qualify_ready_with_handoff_rt(&self.axes, feedback, body, completed_source_policy_idx)?
            .is_some())
    }

    /// Zero-allocation RT direct admission check (canonical `entry_gate.poses` ONLY).
    pub fn check_entry_ready_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Result<bool, PolicyStepError> {
        self.check_entry_ready_with_handoff_rt(feedback, body, None)
    }

    /// Zero-allocation RT diagnosis of the primary entry-pose mismatch after rejection.
    pub fn diagnose_entry_mismatch_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Option<crate::admission::EntryGateMismatch> {
        self.entry.diagnose_mismatch_rt(&self.axes, feedback, body)
    }

    pub fn bind_endpoint_hold(&mut self, limits: SettlingLimits) -> io::Result<()> {
        let motion = self
            .motion
            .as_mut()
            .and_then(Arc::get_mut)
            .ok_or_else(|| invalid("Endpoint hold requires an unbound timed program"))?;
        let limits = motion.configure_endpoint_hold(limits)?;
        self.completion = Some(limits);
        Ok(())
    }

    /// Tightens each bound axis's position target clamp range by intersecting it with
    /// authoritative platform physical limits (`[min_rad, max_rad]`), matching the
    /// training/evaluation contract (`eval_adapter.py`) so 50 Hz policy outputs never
    /// violate HAL physical joint stops.
    ///
    /// Must be called off-RT before sharing `SkillPolicy` (`Arc::get_mut`).
    pub fn tighten_goal_limits(&mut self, ranges: &[JointGoalRange<'_>]) -> io::Result<()> {
        let axes = Arc::get_mut(&mut self.axes)
            .ok_or_else(|| invalid("tighten_goal_limits requires an unbound SkillPolicy"))?;
        if ranges.len() != axes.len() {
            return Err(invalid(
                "platform goal limits count differs from bound policy axis count",
            ));
        }
        let mut next_bounds: Vec<Option<[f64; 2]>> = vec![None; axes.len()];
        for range in ranges {
            let Some(plat_range) = validate_finite_interval(range.limits_rad) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid platform goal limits for {}", range.body_joint),
                ));
            };
            let Some(pos) = axes.iter().position(|axis| axis.body == range.body_joint) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "platform goal limits reference unknown bound joint {}",
                        range.body_joint
                    ),
                ));
            };
            if next_bounds[pos].is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("duplicate platform goal limits for {}", range.body_joint),
                ));
            }
            let axis = &axes[pos];
            let intersected = match axis.bounds {
                Some(existing) => intersect_finite_intervals(existing, plat_range),
                None => Some(plat_range),
            }
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "intersected physical and policy position target limits for {} are empty",
                        axis.body
                    ),
                )
            })?;
            next_bounds[pos] = Some(intersected);
        }
        for (axis, bounds) in axes.iter_mut().zip(next_bounds) {
            axis.bounds = bounds;
        }
        Ok(())
    }

    /// Returns the effective position target clamp range `[low_rad, high_rad]` bound to
    /// `body_joint`, if any.
    pub fn axis_goal_bounds(&self, body_joint: &str) -> Option<[f64; 2]> {
        self.axes
            .iter()
            .find(|axis| axis.body == body_joint)
            .and_then(|axis| axis.bounds)
    }

    /// Reset policy observation history for a new activation (allocates once off-RT).
    pub fn new_state(&self) -> Box<dyn PolicyState> {
        Box::new(History::new(HistoryInit {
            entry_gate: Arc::clone(&self.entry),
            layout: Arc::clone(&self.layout),
            axes: Arc::clone(&self.axes),
            command_channels: Arc::clone(&self.command_channels),
            motion: self.motion.clone(),
            reset: self.reset,
            completion: self.completion,
        }))
    }
}

fn load_compiled_inner(
    model: &VerifiedOnnxModel,
    contract: &PolicyIoContract,
    layout: ResolvedObservationLayout,
    compiled: CompiledSkillPlan,
    joints: &[Joint<'_>],
    inference_threads: NonZeroUsize,
) -> io::Result<SkillPolicy> {
    if contract.sha256 != model.sha256 {
        return Err(invalid(
            "policy model SHA-256 differs from PolicyIoContract",
        ));
    }
    let (entry_source, warmup_command) = match &compiled {
        CompiledSkillPlan::ChannelDriven(plan) => (
            EntrySource::Gate(&plan.entry_gate),
            plan.warmup_command.as_slice(),
        ),
        CompiledSkillPlan::ReferenceProgram(plan) => (
            EntrySource::Reference(&plan.material),
            plan.warmup_command.as_slice(),
        ),
        CompiledSkillPlan::SelfContainedProgram(plan) => (
            EntrySource::Gate(&plan.entry_gate),
            plan.warmup_command.as_slice(),
        ),
    };
    let (engine, axes, entry_gate) = Engine::load(
        QualifiedModel {
            bytes: &model.bytes,
            metadata: &model.metadata,
            contract,
            layout: &layout,
        },
        joints,
        inference_threads,
        entry_source,
        warmup_command,
    )?;
    let (motion, command_channels, completion) = match compiled {
        CompiledSkillPlan::ChannelDriven(CompiledChannelPlan {
            command_channels, ..
        }) => (None, command_channels, None),
        CompiledSkillPlan::ReferenceProgram(CompiledReferencePlan {
            material, settling, ..
        }) => (
            Some(Arc::new(ProgramMotion::Reference(material.motion))),
            Vec::new(),
            settling,
        ),
        CompiledSkillPlan::SelfContainedProgram(CompiledSelfContainedPlan {
            motion,
            settling,
            ..
        }) => (Some(Arc::new(motion)), Vec::new(), settling),
    };
    Ok(SkillPolicy {
        layout: Arc::new(layout),
        axes: Arc::from(axes),
        command_channels: Arc::from(command_channels),
        motion,
        entry: Arc::new(entry_gate),
        reset: contract.action_history_reset,
        completion,
        engine: Mutex::new(engine),
    })
}
