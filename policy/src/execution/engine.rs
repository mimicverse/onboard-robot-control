// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Inline ONNX protobuf qualification and pre-allocated ONNX Runtime session engine
//! (`intra_threads = 1`, zero heap allocations on 50 Hz RT inference).

use super::{
    observation::{StepVectorInputs, write_history_rt},
    program::ReferenceMaterial,
};
use crate::{
    admission::{Axis, EntryGate, Joint, MatchedEntryPose, QualifiedEntryGate, bind_axes},
    contract::{
        ActionHistoryReset, Metadata, OnnxInspection, PolicyIoContract, ResolvedObservationLayout,
        TensorSpec, invalid, parse_csv_strings,
    },
};
use libloading::Library;
use ort::{
    memory::Allocator,
    session::{HasSelectedOutputs, ModelMetadata, OutputSelector, RunOptions, Session},
    sys::{ORT_API_VERSION, OrtApiBase},
    value::{Outlet, Tensor, TensorElementType, ValueType},
};
use std::{
    io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

pub(super) fn install_runtime(library: &Path) -> io::Result<()> {
    static INSTALL_LOCK: Mutex<()> = Mutex::new(());
    static LOADED: OnceLock<(PathBuf, Library)> = OnceLock::new();
    let canonical = library.canonicalize()?;
    let _guard = INSTALL_LOCK
        .lock()
        .map_err(|_| io::Error::other("ONNX Runtime install lock poisoned"))?;
    if let Some((installed_path, _)) = LOADED.get() {
        if installed_path == &canonical {
            return Ok(());
        }
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "ONNX Runtime API is already installed from a different library",
        ));
    }
    // SAFETY: The assembly pins and verifies this native ONNX Runtime shared library
    // path before launch; the library is retained for the life of the process in LOADED.
    let loaded = unsafe { Library::new(&canonical) }.map_err(io::Error::other)?;
    // SAFETY: `OrtGetApiBase` is the versioned C entry point exported by the pinned
    // ONNX Runtime library, and `loaded` remains loaded in `LOADED` for the process lifetime.
    let api = unsafe {
        let entry = loaded
            .get::<unsafe extern "system" fn() -> *const OrtApiBase>(b"OrtGetApiBase")
            .map_err(io::Error::other)?;
        let base = entry()
            .as_ref()
            .ok_or_else(|| invalid("ONNX Runtime API entry point returned null"))?;
        (base.GetApi)(ORT_API_VERSION)
            .as_ref()
            .ok_or_else(|| invalid("ONNX Runtime does not support the required C API"))?
            .clone()
    };
    if !ort::set_api(api) {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "ONNX Runtime API is already installed",
        ));
    }
    let _ = LOADED.set((canonical, loaded));
    Ok(())
}

/// Structured, fixed-size, zero-allocation policy evaluation failure category carried lock-free
/// across the worker boundary into off-RT diagnostics.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EvaluationFailureKind {
    #[default]
    None = 0,
    InvalidObservationDim = 1,
    NonFiniteInput = 2,
    RuntimeError = 3,
    NonFiniteOutput = 4,
    ActionBoundsViolation = 5,
}

impl EvaluationFailureKind {
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::InvalidObservationDim,
            2 => Self::NonFiniteInput,
            3 => Self::RuntimeError,
            4 => Self::NonFiniteOutput,
            5 => Self::ActionBoundsViolation,
            _ => Self::None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::InvalidObservationDim => "invalid_observation_dim",
            Self::NonFiniteInput => "non_finite_input",
            Self::RuntimeError => "runtime_error",
            Self::NonFiniteOutput => "non_finite_output",
            Self::ActionBoundsViolation => "action_bounds_violation",
        }
    }
}

/// Pre-allocated ONNX session and RT scratch buffers (one independent instance per primary/receiver policy).
pub(super) struct Engine {
    session: Session,
    input: Tensor<f32>,
    run: RunOptions<HasSelectedOutputs>,
    obs_width: usize,
    action_width: usize,
    action_scratch: Vec<f32>,
}

pub(super) struct QualifiedModel<'a> {
    pub bytes: &'a [u8],
    pub metadata: &'a Metadata,
    pub contract: &'a PolicyIoContract,
    pub layout: &'a ResolvedObservationLayout,
}

pub(super) enum EntrySource<'a> {
    Reference(&'a ReferenceMaterial),
    Gate(&'a EntryGate),
}

impl Engine {
    pub fn load(
        model: QualifiedModel<'_>,
        joints: &[Joint<'_>],
        threads: NonZeroUsize,
        entry_source: EntrySource<'_>,
        warmup_command: &[f64],
    ) -> io::Result<(Self, Vec<Axis>, QualifiedEntryGate)> {
        let contract = model.contract;
        let layout = model.layout;
        let session = build_ort_session(model.bytes, threads)?;
        let metadata = verify_session_contract(&session, &model)?;
        let mut axes = bind_axes(contract, joints, &metadata)?;
        let qualified_entry = match entry_source {
            EntrySource::Reference(material) => {
                material.bind(&contract.action_joints, &mut axes)?
            }
            EntrySource::Gate(spec) => QualifiedEntryGate::from_spec(spec, &axes)?,
        };
        drop(metadata);

        let mut prepared = allocate_engine_buffers(session, layout, &contract.output.name)?;
        let warmup_full = build_warmup_input(
            layout,
            &axes,
            &qualified_entry,
            contract.action_history_reset,
            warmup_command,
        )?;
        prepared
            .run_f64(&warmup_full)
            .map_err(|kind| io::Error::new(io::ErrorKind::InvalidData, kind.as_str()))?;
        Ok((prepared, axes, qualified_entry))
    }

    /// Run inference writing validated inputs directly into the pre-allocated ORT input tensor,
    /// returning a structured zero-alloc [`EvaluationFailureKind`] on error so worker diagnostics
    /// preserve the exact failure cause.
    pub fn run_f64(&mut self, input: &[f64]) -> Result<&[f32], EvaluationFailureKind> {
        if input.len() != self.obs_width {
            return Err(EvaluationFailureKind::InvalidObservationDim);
        }
        {
            let (_, dst_slice) = self.input.extract_tensor_mut();
            if dst_slice.len() != self.obs_width {
                return Err(EvaluationFailureKind::InvalidObservationDim);
            }
            for (dst, &src) in dst_slice.iter_mut().zip(input) {
                let v = src as f32;
                if !v.is_finite() {
                    return Err(EvaluationFailureKind::NonFiniteInput);
                }
                *dst = v;
            }
        }
        let outputs = self
            .session
            .run_with_options(ort::inputs![&self.input], &self.run)
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        let (shape, values) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        if shape[..] != [1, self.action_width as i64] || values.len() != self.action_width {
            return Err(EvaluationFailureKind::RuntimeError);
        }
        if !values.iter().all(|value| value.is_finite()) {
            return Err(EvaluationFailureKind::NonFiniteOutput);
        }
        self.action_scratch.copy_from_slice(values);
        Ok(&self.action_scratch)
    }
}

pub(super) fn build_ort_session(bytes: &[u8], threads: NonZeroUsize) -> io::Result<Session> {
    Session::builder()
        .map_err(io::Error::other)?
        .with_no_environment_execution_providers()
        .map_err(|error| io::Error::other(error.to_string()))?
        .with_independent_thread_pool()
        .map_err(|error| io::Error::other(error.to_string()))?
        .with_intra_threads(threads.get())
        .map_err(|error| io::Error::other(error.to_string()))?
        .with_intra_op_spinning(false)
        .map_err(|error| io::Error::other(error.to_string()))?
        .commit_from_memory(bytes)
        .map_err(io::Error::other)
}

fn verify_session_contract<'a>(
    session: &'a Session,
    model: &QualifiedModel<'_>,
) -> io::Result<ModelMetadata<'a>> {
    let actual_input = inspect_tensor(session.inputs(), model.layout.total_width)?;
    let actual_output = inspect_tensor(session.outputs(), model.layout.axis_count)?;
    let metadata = session.metadata().map_err(io::Error::other)?;

    let observe = |key: &str| {
        metadata.custom(key).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid or missing policy ONNX metadata {key}"),
            )
        })
    };
    let split_joints =
        |key: &str| -> io::Result<Vec<String>> { parse_csv_strings(&observe(key)?, key) };
    let onnx_obs_names = observe("observation_names")?;
    let onnx_pos = split_joints("joint_pos_names")?;
    let onnx_vel = split_joints("joint_vel_names")?;
    let onnx_act = split_joints("joint_names")?;
    let declared_body_delay = model.metadata.optional_bool("delay_actor_body_one_tick")?;
    let declared_vel_delay = model
        .metadata
        .optional_bool("delay_joint_velocity_one_tick")?;

    model.contract.verify_against_onnx(&OnnxInspection {
        input: &actual_input,
        output: &actual_output,
        obs_names: &onnx_obs_names,
        pos_joints: &onnx_pos,
        vel_joints: &onnx_vel,
        act_joints: &onnx_act,
        declared_body_delay,
        declared_vel_delay,
    })?;
    Ok(metadata)
}

fn allocate_engine_buffers(
    session: Session,
    layout: &ResolvedObservationLayout,
    output_name: &str,
) -> io::Result<Engine> {
    let allocator = Allocator::default();
    let input = Tensor::new(&allocator, [1, layout.total_width]).map_err(io::Error::other)?;
    let output =
        Tensor::<f32>::new(&allocator, [1, layout.axis_count]).map_err(io::Error::other)?;
    let run = RunOptions::new()
        .map_err(io::Error::other)?
        .with_outputs(OutputSelector::default().preallocate(output_name, output));
    Ok(Engine {
        session,
        input,
        run,
        obs_width: layout.total_width,
        action_width: layout.axis_count,
        action_scratch: vec![0.0; layout.axis_count],
    })
}

pub(super) fn build_warmup_input(
    layout: &ResolvedObservationLayout,
    axes: &[Axis],
    gate: &QualifiedEntryGate,
    reset: ActionHistoryReset,
    warmup_command: &[f64],
) -> io::Result<Vec<f64>> {
    if warmup_command.len() != layout.command_width {
        return Err(invalid(
            "warmup command width differs from PolicyIoContract Command width",
        ));
    }
    if !warmup_command.iter().all(|v| v.is_finite()) {
        return Err(invalid("warmup command must be finite"));
    }
    let mut actor_body = [0.0f64; 6];
    actor_body[3..6].copy_from_slice(&gate.primary_gravity());
    let positions = gate.primary_positions();
    let reset_targets = (reset == ActionHistoryReset::EntryPosition)
        .then(|| gate.reset_targets(MatchedEntryPose::Direct(0)))
        .flatten();
    let mut positions_rel = vec![0.0f64; axes.len()];
    let mut actions = vec![0.0f64; axes.len()];
    let velocities = vec![0.0f64; axes.len()];
    for axis in axes {
        positions_rel[axis.position] = axis.relative_position(positions[axis.hal_index]);
        if reset == ActionHistoryReset::EntryPosition {
            let entry_target =
                reset_targets.map_or(positions[axis.hal_index], |t| t[axis.hal_index]);
            actions[axis.action] = axis.invert_action(entry_target);
        }
    }
    let mut step_ring = vec![0.0f64; layout.step_width * layout.history_steps];
    let mut warmup_full = vec![0.0f64; layout.total_width];
    write_history_rt(
        layout,
        &mut step_ring,
        false,
        StepVectorInputs {
            actor_body: &actor_body,
            previous_body: &actor_body,
            positions_rel: &positions_rel,
            previous_positions_rel: &positions_rel,
            velocities: &velocities,
            previous_velocities: &velocities,
            actions: &actions,
            command: warmup_command,
        },
        &mut warmup_full,
    );
    Ok(warmup_full)
}

fn inspect_tensor(actual: &[Outlet], width: usize) -> io::Result<TensorSpec> {
    if let [value] = actual
        && let ValueType::Tensor { ty, shape, .. } = value.dtype()
        && *ty == TensorElementType::Float32
        && shape[..] == [1, width as i64]
        && !value.name().trim().is_empty()
    {
        return Ok(TensorSpec {
            name: value.name().into(),
            dtype: "float32".into(),
            shape: [1, width],
        });
    }
    Err(invalid(
        "policy ONNX tensor contract differs from the required name, type or shape",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        contract::{HistoryLayout, ObservationTerm},
        execution::observation::{History, HistoryInit},
    };
    use onboard_robot_control_sdk::{
        BodyObservation, JointFeedback, PolicyObservation, PolicyReference, PolicyState, Sample,
        SkillInput,
    };
    use std::sync::Arc;

    struct StaticFeedback {
        names: [String; 2],
        pos: [f64; 2],
    }

    impl JointFeedback for StaticFeedback {
        fn joint_count(&self) -> usize {
            2
        }
        fn sample(&self, index: usize) -> Option<Sample<'_>> {
            Some(Sample {
                joint: self.names.get(index)?.as_str(),
                position_rad: self.pos[index],
                velocity_rad_per_s: Some(0.0),
                first_observed_ns: 1,
                last_observed_ns: 1,
            })
        }
    }

    #[test]
    fn term_major_warmup_matches_rt_history_tick_zero_layout() {
        let contract = PolicyIoContract {
            contract_version: 2,
            model_version: "term-major-test".into(),
            sha256: "a".repeat(64),
            input: TensorSpec {
                name: "obs".into(),
                dtype: "float32".into(),
                shape: [1, (3 + 2) * 2],
            },
            output: TensorSpec {
                name: "act".into(),
                dtype: "float32".into(),
                shape: [1, 2],
            },
            observation_terms: vec![
                ObservationTerm::ProjectedGravity { delay_ticks: 0 },
                ObservationTerm::JointPositions { delay_ticks: 0 },
            ],
            history_layout: HistoryLayout::TermMajor {
                steps: NonZeroUsize::new(2).unwrap(),
            },
            command_semantics: "velocity".into(),
            position_joints: vec!["j0".into(), "j1".into()],
            velocity_joints: vec!["j0".into(), "j1".into()],
            action_joints: vec!["j0".into(), "j1".into()],
            action_history_reset: ActionHistoryReset::ZeroAction,
        };
        let layout = contract.resolve_layout().unwrap();
        let axes = vec![
            Axis {
                hal_index: 0,
                body: "j0".into(),
                position: 0,
                velocity: 0,
                action: 0,
                home: 0.1,
                offset: 0.0,
                scale: 1.0,
                bounds: None,
                handoff_target: None,
            },
            Axis {
                hal_index: 1,
                body: "j1".into(),
                position: 1,
                velocity: 1,
                action: 1,
                home: -0.2,
                offset: 0.0,
                scale: 1.0,
                bounds: None,
                handoff_target: None,
            },
        ];
        let gate =
            QualifiedEntryGate::from_single([0.0, 0.0, -1.0], vec![0.4, 0.5], None, 0.5, 0.5, None)
                .unwrap();
        let warmup =
            build_warmup_input(&layout, &axes, &gate, ActionHistoryReset::ZeroAction, &[]).unwrap();
        // TermMajor(2): [grav_t0(3), grav_t1(3), pos_t0(2), pos_t1(2)], NOT [grav, pos, grav, pos]!
        assert_eq!(&warmup[0..3], &[0.0, 0.0, -1.0]);
        assert_eq!(&warmup[3..6], &[0.0, 0.0, -1.0]);
        assert!((warmup[6] - (0.4 - f64::from(0.1f32))).abs() < 1e-12);
        assert!((warmup[7] - (0.5 - f64::from(-0.2f32))).abs() < 1e-12);
        assert_eq!(&warmup[6..8], &warmup[8..10]);

        let mut rt_history = History::new(HistoryInit {
            entry_gate: Arc::new(gate),
            layout: Arc::new(layout.clone()),
            axes: Arc::from(axes),
            command_channels: Arc::from(Vec::new()),
            motion: None,
            reset: ActionHistoryReset::ZeroAction,
            completion: None,
        });
        let fb = StaticFeedback {
            names: ["j0".into(), "j1".into()],
            pos: [0.4, 0.5],
        };
        let input = SkillInput::default();
        let mut rt_snap = vec![0.0; layout.total_width];
        rt_history
            .advance(
                PolicyObservation {
                    sequence: 0,
                    reference: PolicyReference::SkillInput(&input),
                    feedback: &fb,
                    body: Some(BodyObservation {
                        angular_velocity_rad_per_s: [0.0; 3],
                        projected_gravity: [0.0, 0.0, -1.0],
                        orientation_wxyz: None,
                        first_observed_ns: 1,
                        last_observed_ns: 1,
                    }),
                    previous_action: None,
                    previous_targets_rad: &[0.0, 0.0],
                    cutoff_ns: 0,
                    deadline_ns: 0,
                },
                &mut rt_snap,
            )
            .unwrap();
        assert_eq!(warmup, rt_snap);
    }

    #[test]
    fn channel_warmup_uses_default_input_in_contract_order_and_rejects_width_mismatch() {
        use super::super::observation::extract_channel_command;
        use onboard_robot_control_sdk::{
            ChannelDynamics, SkillChannelSpec, ValidatedSkillChannels,
        };

        let contract = PolicyIoContract {
            contract_version: 2,
            model_version: "channel-warmup-test".into(),
            sha256: "b".repeat(64),
            input: TensorSpec {
                name: "obs".into(),
                dtype: "float32".into(),
                shape: [1, 3 + 2 + 2],
            },
            output: TensorSpec {
                name: "act".into(),
                dtype: "float32".into(),
                shape: [1, 2],
            },
            observation_terms: vec![
                ObservationTerm::ProjectedGravity { delay_ticks: 0 },
                ObservationTerm::JointPositions { delay_ticks: 0 },
                ObservationTerm::Command {
                    width: 2,
                    channel_ids: vec!["wz".into(), "vx".into()],
                },
            ],
            history_layout: HistoryLayout::SingleStep,
            command_semantics: "wz,vx".into(),
            position_joints: vec!["j0".into(), "j1".into()],
            velocity_joints: vec!["j0".into(), "j1".into()],
            action_joints: vec!["j0".into(), "j1".into()],
            action_history_reset: ActionHistoryReset::ZeroAction,
        };
        let layout = contract.resolve_layout().unwrap();
        let axes = vec![
            Axis {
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
            },
            Axis {
                hal_index: 1,
                body: "j1".into(),
                position: 1,
                velocity: 1,
                action: 1,
                home: 0.0,
                offset: 0.0,
                scale: 1.0,
                bounds: None,
                handoff_target: None,
            },
        ];
        let gate =
            QualifiedEntryGate::from_single([0.0, 0.0, -1.0], vec![0.0, 0.0], None, 0.5, 0.5, None)
                .unwrap();

        // Non-zero default_ticks (0 is outside [100, 500] for vx!) + reversed channel order.
        let validated = ValidatedSkillChannels::new(vec![
            SkillChannelSpec {
                id: "vx".into(),
                scale_exp: -3,
                min_ticks: 100,
                max_ticks: 500,
                origin_ticks: 0,
                step_ticks: 10,
                default_ticks: 250,
                dynamics: ChannelDynamics::Target,
                unit: "m/s".into(),
                reference_frame: "body".into(),
            },
            SkillChannelSpec {
                id: "wz".into(),
                scale_exp: -2,
                min_ticks: -100,
                max_ticks: 100,
                origin_ticks: 0,
                step_ticks: 5,
                default_ticks: -35,
                dynamics: ChannelDynamics::Rate,
                unit: "rad/s".into(),
                reference_frame: "body".into(),
            },
        ])
        .unwrap();
        let default_input = validated.default_input().unwrap();
        let command_channels = vec![("wz".to_owned(), -2), ("vx".to_owned(), -3)];
        let mut warmup_cmd = vec![0.0; layout.command_width];
        extract_channel_command(&default_input, &command_channels, &mut warmup_cmd).unwrap();
        assert!((warmup_cmd[0] - (-0.35)).abs() < 1e-12);
        assert!((warmup_cmd[1] - 0.25).abs() < 1e-12);

        let warmup = build_warmup_input(
            &layout,
            &axes,
            &gate,
            ActionHistoryReset::ZeroAction,
            &warmup_cmd,
        )
        .unwrap();
        assert!((warmup[5] - (-0.35)).abs() < 1e-12);
        assert!((warmup[6] - 0.25).abs() < 1e-12);

        // Warmup MUST reject mismatched command widths instead of truncating or zero-padding!
        for bad_cmd in [&[][..], &[0.1][..], &[0.1, 0.2, 0.3][..]] {
            let err = build_warmup_input(
                &layout,
                &axes,
                &gate,
                ActionHistoryReset::ZeroAction,
                bad_cmd,
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }
}
