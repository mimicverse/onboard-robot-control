// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    ACTIONS, Axis, COMMAND, Contract, HISTORY, Joint, Manifest, OBSERVATIONS, POSITION, TensorSpec,
    entry::{EntryGate, QualifiedEntryGate},
    invalid,
    transition::Material,
};
use libloading::Library;
use ort::{
    memory::Allocator,
    session::{HasSelectedOutputs, OutputSelector, RunOptions, Session},
    sys::{ORT_API_VERSION, OrtApiBase},
    value::{Outlet, Tensor, TensorElementType, ValueType},
};
use std::{
    io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::Duration,
};

pub(super) fn install_runtime(library: &Path) -> io::Result<()> {
    // Every session uses the process-wide native API. Serialize installation and
    // retain the loaded provider library for the lifetime of the process.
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

pub(super) struct Engine {
    session: Session,
    input: Tensor<f32>,
    run: RunOptions<HasSelectedOutputs>,
}

pub(super) struct QualifiedModel<'a> {
    pub bytes: &'a [u8],
    pub digest: String,
    pub metadata: &'a crate::onnx::Metadata,
    pub contract: Contract,
}

impl Engine {
    pub fn load(
        model: QualifiedModel<'_>,
        model_version: &str,
        expected: Option<&Manifest>,
        joints: &[Joint<'_>; ACTIONS],
        threads: NonZeroUsize,
        transition: Option<&Material>,
        entry: Option<&EntryGate>,
    ) -> io::Result<(Self, [Axis; ACTIONS], Manifest, Option<QualifiedEntryGate>)> {
        let contract = model.contract;
        let session = Session::builder()
            .map_err(io::Error::other)?
            .with_no_environment_execution_providers()
            .map_err(|error| io::Error::other(error.to_string()))?
            .with_independent_thread_pool()
            .map_err(|error| io::Error::other(error.to_string()))?
            .with_intra_threads(threads.get())
            .map_err(|error| io::Error::other(error.to_string()))?
            .with_intra_op_spinning(false)
            .map_err(|error| io::Error::other(error.to_string()))?
            .commit_from_memory(model.bytes)
            .map_err(io::Error::other)?;
        let input_spec = tensor_spec(session.inputs(), OBSERVATIONS)?;
        let output_spec = tensor_spec(session.outputs(), ACTIONS)?;
        let metadata = session.metadata().map_err(io::Error::other)?;
        let (inspected, declared_delays) = Manifest::inspect(
            model_version,
            model.digest,
            input_spec,
            output_spec,
            &metadata,
            model.metadata,
            contract,
        )?;
        let manifest = if let Some(expected) = expected {
            expected.match_model(&inspected, declared_delays)?;
            expected.clone()
        } else {
            if declared_delays[0].is_none() || declared_delays[1].is_none() {
                return Err(invalid(
                    "Exporting a Walk manifest requires explicit ONNX delay_actor_body_one_tick and delay_joint_velocity_one_tick metadata",
                ));
            }
            inspected.validate(contract)?;
            inspected
        };
        let mut axes = manifest.bind(joints, &metadata)?;
        let qualified_entry = match (transition, entry) {
            (Some(material), None) => Some(material.bind(&manifest.action_joints, &mut axes)?),
            (None, Some(spec)) => Some(QualifiedEntryGate::from_spec(spec, &axes)?),
            (None, None) => None,
            (Some(_), Some(_)) => {
                return Err(invalid(
                    "trajectory transition defines its own entry gate from reference",
                ));
            }
        };
        drop(metadata);
        let allocator = Allocator::default();
        let input = Tensor::new(&allocator, [1, OBSERVATIONS]).map_err(io::Error::other)?;
        let output = Tensor::<f32>::new(&allocator, [1, ACTIONS]).map_err(io::Error::other)?;
        let run = RunOptions::new()
            .map_err(io::Error::other)?
            .with_outputs(OutputSelector::default().preallocate(&manifest.output.name, output));
        let mut prepared = Self {
            session,
            input,
            run,
        };
        let mut warmup = [0.0; OBSERVATIONS];
        warmup[5] = -1.0;
        if let Some(gate) = &qualified_entry {
            let g = gate.primary_gravity();
            warmup[3] = g[0] as f32;
            warmup[4] = g[1] as f32;
            warmup[5] = g[2] as f32;
            let positions = gate.primary_positions();
            for (index, axis) in axes.iter().enumerate() {
                let pos = positions[index] as f32;
                warmup[POSITION + axis.position] = pos - axis.home;
                if matches!(
                    contract,
                    Contract::TrajectoryTransition | Contract::SelfContainedTransition
                ) {
                    warmup[HISTORY + axis.action] = (pos - axis.offset) / axis.scale;
                }
            }
        }
        if let Some(transition) = transition {
            warmup[COMMAND..].copy_from_slice(&transition.motion.command(Duration::ZERO));
        }
        prepared.run(&warmup)?;
        Ok((prepared, axes, manifest, qualified_entry))
    }

    pub fn run(&mut self, input: &[f32; OBSERVATIONS]) -> io::Result<[f32; ACTIONS]> {
        self.input.extract_tensor_mut().1.copy_from_slice(input);
        let outputs = self
            .session
            .run_with_options(ort::inputs![&self.input], &self.run)
            .map_err(io::Error::other)?;
        let (shape, values) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(io::Error::other)?;
        if shape[..] != [1, ACTIONS as i64] || !values.iter().all(|value| value.is_finite()) {
            return Err(invalid("Walk inference produced an invalid action row"));
        }
        values
            .try_into()
            .map_err(|_| invalid("Walk action width changed during inference"))
    }
}

fn tensor_spec(actual: &[Outlet], width: usize) -> io::Result<TensorSpec> {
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
        "Walk ONNX tensor contract differs from the required name, type or shape",
    ))
}
