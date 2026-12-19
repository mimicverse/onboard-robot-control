// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Declarative safety-reflex policy specification, dynamic name-bound ONNX loader,
//! and pre-allocated zero-allocation warmed ORT inference evaluator.
//!
//! Zero hardcoded joint counts, axis names, tensor shapes, or control periods: every tensor
//! dimension, joint binding, sensor scale, and intersected physical limit is derived strictly
//! from the bound ONNX metadata, platform topology, and verified `ReflexSpec`.

pub use super::reflex_spec::{
    BoundReflexAxes, BoundReflexAxis, ReflexArmingSpec, ReflexAxisTarget, ReflexLayout,
    ReflexSettleSpec, ReflexSpec, ReflexTimingSpec, ReflexTriggerSpec,
};
use super::{
    engine::{EvaluationFailureKind, build_ort_session},
    reflex_spec::{ReflexAxisMetadata, bind_reflex_axes},
    runtime::Runtime,
};
use crate::contract::{
    MAX_MAILBOX_ACTION_WORDS, REFLEX_SIGNAL_LAYOUT, ReflexFrameLayout, SafetyReflexIoContract,
    invalid, parse_csv_f64, parse_csv_strings, qualify_inline, verify_raw_sha256_hex,
};
use ort::{
    memory::Allocator,
    session::{HasSelectedOutputs, OutputSelector, RunOptions, Session},
    value::{Tensor, TensorElementType, ValueType},
};
use std::{collections::BTreeMap, fs, io, num::NonZeroUsize, path::Path, sync::Mutex};

struct ReflexEngine {
    session: Session,
    input: Tensor<f32>,
    run: RunOptions<HasSelectedOutputs>,
    total_input_words: usize,
    axis_count: usize,
}

impl ReflexEngine {
    fn run_loaded(
        &mut self,
        axes: &[BoundReflexAxis],
        out_targets: &mut [f32],
    ) -> Result<(), EvaluationFailureKind> {
        if out_targets.len() != self.axis_count {
            return Err(EvaluationFailureKind::InvalidObservationDim);
        }
        let outputs = self
            .session
            .run_with_options(ort::inputs![&self.input], &self.run)
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        let (shape, values) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        if shape[..] != [1, self.axis_count as i64] || values.len() != self.axis_count {
            return Err(EvaluationFailureKind::RuntimeError);
        }
        for ((dst, &val), axis) in out_targets.iter_mut().zip(values).zip(axes) {
            if !val.is_finite() {
                return Err(EvaluationFailureKind::NonFiniteOutput);
            }
            *dst = val.clamp(axis.target_lo, axis.target_hi);
        }
        Ok(())
    }
}

/// Pre-verified safety-reflex ONNX binary and parsed metadata (single disk read, single
/// SHA-256 digest, single protobuf qualification shared by `--check-config` and ORT preload).
pub struct VerifiedReflexModel {
    bytes: Vec<u8>,
    sha256: String,
    period_ns: u64,
    gyro_scale_rad_s: f64,
    velocity_scale_rad_s: f64,
    frame_layout: ReflexFrameLayout,
    joint_names: Vec<String>,
    phys_lo: Vec<f64>,
    phys_hi: Vec<f64>,
    tgt_lo: Vec<f64>,
    tgt_hi: Vec<f64>,
}

impl VerifiedReflexModel {
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub const fn period_ns(&self) -> u64 {
        self.period_ns
    }

    pub const fn frame_layout(&self) -> ReflexFrameLayout {
        self.frame_layout
    }

    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Validates axis bindings (honoring optional non-empty `joint_mapping`: `model_joint ->
    /// platform_joint`, falling back to exact name match only when omitted/empty), physical limit
    /// intersections, and `stand_reference_rad` / `unmeasured_velocity_joints` off-RT without
    /// opening ORT (shared by cold check & preload).
    pub fn bind_axes(
        &self,
        spec: &ReflexSpec,
        body_joints: &[String],
        body_limits: &[[f64; 2]],
        gimbal_joints: &[Option<String>],
        gimbal_limits: &[Option<[f64; 2]>],
        joint_mapping: Option<&BTreeMap<String, String>>,
    ) -> io::Result<BoundReflexAxes> {
        bind_reflex_axes(
            ReflexAxisMetadata {
                joint_names: &self.joint_names,
                phys_lo: &self.phys_lo,
                phys_hi: &self.phys_hi,
                tgt_lo: &self.tgt_lo,
                tgt_hi: &self.tgt_hi,
            },
            spec,
            body_joints,
            body_limits,
            gimbal_joints,
            gimbal_limits,
            joint_mapping,
        )
    }
}

/// Preloaded, warmed safety-reflex ONNX evaluator with dynamic name-bound body/gimbal mapping.
pub struct ReflexPolicy {
    layout: ReflexLayout,
    axes: BoundReflexAxes,
    engine: Mutex<ReflexEngine>,
}

fn parse_reflex_shapes(
    session: &Session,
    contract: &SafetyReflexIoContract,
) -> io::Result<(usize, usize, String)> {
    let [input] = session.inputs() else {
        return Err(invalid("reflex ONNX must declare exactly 1 input tensor"));
    };
    let [output] = session.outputs() else {
        return Err(invalid("reflex ONNX must declare exactly 1 output tensor"));
    };
    if input.name() != contract.input.name {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "reflex ONNX input tensor '{}' differs from SafetyReflexIoContract '{}'",
                input.name(),
                contract.input.name
            ),
        ));
    }
    let expected_in_shape = [
        contract.input.shape[0] as i64,
        contract.input.shape[1] as i64,
        contract.input.shape[2] as i64,
    ];
    let in_ok = matches!(
        input.dtype(),
        ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32 && shape[..] == expected_in_shape
    );
    if !in_ok {
        return Err(invalid(
            "reflex ONNX input dtype/shape differs from SafetyReflexIoContract",
        ));
    }
    if output.name() != contract.output.name {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "reflex ONNX output tensor '{}' differs from SafetyReflexIoContract '{}'",
                output.name(),
                contract.output.name
            ),
        ));
    }
    let expected_out_shape = [
        contract.output.shape[0] as i64,
        contract.output.shape[1] as i64,
    ];
    let out_ok = matches!(
        output.dtype(),
        ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32 && shape[..] == expected_out_shape
    );
    if !out_ok {
        return Err(invalid(
            "reflex ONNX output dtype/shape differs from SafetyReflexIoContract",
        ));
    }
    Ok((
        contract.input.shape[1],
        contract.input.shape[2],
        output.name().to_owned(),
    ))
}

fn parse_remaining_slot_flag(frame_layout_meta: &str, max_slots: u32) -> io::Result<bool> {
    let Some(rest) = frame_layout_meta.split("remaining_slots/").nth(1) else {
        return Ok(false);
    };
    let slots_str = rest.split(',').next().unwrap_or("").trim();
    let slots = slots_str
        .parse::<u32>()
        .map_err(|_| invalid("reflex ONNX remaining_slots metadata invalid"))?;
    if slots != max_slots {
        return Err(invalid(
            "reflex ONNX remaining_slots differs from spec.timing.max_slots",
        ));
    }
    Ok(true)
}

impl ReflexPolicy {
    /// Reads, hashes once, qualifies inline tensors once, and cross-verifies ONNX metadata against
    /// `SafetyReflexIoContract` v2 and `ReflexSpec` strictly off-RT without opening ORT.
    pub fn verify_onnx_file(
        path: &Path,
        contract: &SafetyReflexIoContract,
        spec: &ReflexSpec,
    ) -> io::Result<VerifiedReflexModel> {
        let bytes = fs::read(path)?;
        Self::verify_onnx_bytes(bytes, contract, spec)
    }

    /// Single-pass SHA-256 + inline protobuf qualification + contract/spec metadata verification.
    pub fn verify_onnx_bytes(
        bytes: Vec<u8>,
        contract: &SafetyReflexIoContract,
        spec: &ReflexSpec,
    ) -> io::Result<VerifiedReflexModel> {
        spec.validate()?;
        contract.validate()?;
        if contract.protocol != spec.protocol {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "safety_reflex contract protocol ({}) differs from spec ({})",
                    contract.protocol, spec.protocol
                ),
            ));
        }
        let actual_sha = verify_raw_sha256_hex(
            &bytes,
            &contract.sha256,
            io::ErrorKind::PermissionDenied,
            "reflex model",
        )?;
        let meta = qualify_inline(&bytes)?;
        if meta.get("protocol")? != contract.protocol {
            return Err(invalid("reflex ONNX protocol differs from contract"));
        }
        if meta.get("history_order")? != "oldest_first" {
            return Err(invalid(
                "reflex ONNX requires history_order == oldest_first",
            ));
        }
        if meta.get("signal_layout")? != REFLEX_SIGNAL_LAYOUT {
            return Err(invalid("reflex ONNX signal_layout unsupported"));
        }
        let period_ns = meta
            .get("period_ns")?
            .parse::<u64>()
            .map_err(|_| invalid("reflex ONNX period_ns invalid"))?;
        let gyro_scale = meta
            .get("gyro_scale_rad_s")?
            .parse::<f64>()
            .map_err(|_| invalid("reflex ONNX gyro_scale_rad_s invalid"))?;
        let vel_scale = meta
            .get("velocity_scale_rad_s")?
            .parse::<f64>()
            .map_err(|_| invalid("reflex ONNX velocity_scale_rad_s invalid"))?;
        if period_ns == 0
            || !gyro_scale.is_finite()
            || gyro_scale <= 0.0
            || !vel_scale.is_finite()
            || vel_scale <= 0.0
        {
            return Err(invalid(
                "reflex ONNX timing/scale metadata must be positive",
            ));
        }
        let joint_names = parse_csv_strings(meta.get("joint_names")?, "joint_names")?;
        if joint_names != contract.action_joints {
            return Err(invalid(
                "reflex ONNX joint_names order differs from SafetyReflexIoContract action_joints",
            ));
        }
        let axis_count = joint_names.len();
        let parse_axis_values = |key| parse_csv_f64(meta.get(key)?, axis_count, false, key);
        let phys_lo = parse_axis_values("physical_lower_rad")?;
        let phys_hi = parse_axis_values("physical_upper_rad")?;
        let tgt_lo = parse_axis_values("target_lower_rad")?;
        let tgt_hi = parse_axis_values("target_upper_rad")?;

        let has_remaining_slot =
            parse_remaining_slot_flag(meta.get("frame_layout")?, spec.timing.max_slots)?;
        let frame_layout = ReflexFrameLayout::new(axis_count, has_remaining_slot)?;
        if contract.frame_dim() != frame_layout.frame_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "reflex contract frame_dim {} != expected {}",
                    contract.frame_dim(),
                    frame_layout.frame_dim
                ),
            ));
        }
        Ok(VerifiedReflexModel {
            bytes,
            sha256: actual_sha,
            period_ns,
            gyro_scale_rad_s: gyro_scale,
            velocity_scale_rad_s: vel_scale,
            frame_layout,
            joint_names,
            phys_lo,
            phys_hi,
            tgt_lo,
            tgt_hi,
        })
    }

    /// Loads, binds, allocates, and warms a pre-verified safety-reflex ONNX policy strictly off-RT
    /// without redundant SHA-256 hashing or duplicate protobuf metadata parsing.
    #[allow(clippy::too_many_arguments)]
    pub fn load_verified(
        runtime: &Runtime,
        verified: &VerifiedReflexModel,
        contract: &SafetyReflexIoContract,
        spec: &ReflexSpec,
        body_joints: &[String],
        body_limits: &[[f64; 2]],
        gimbal_joints: &[Option<String>],
        gimbal_limits: &[Option<[f64; 2]>],
        joint_mapping: Option<&BTreeMap<String, String>>,
    ) -> io::Result<Self> {
        let axes = verified.bind_axes(
            spec,
            body_joints,
            body_limits,
            gimbal_joints,
            gimbal_limits,
            joint_mapping,
        )?;
        Self::load_verified_with_axes(runtime, verified, contract, axes)
    }

    /// Loads, allocates, and warms a pre-verified safety-reflex ONNX policy strictly off-RT
    /// using pre-bound axes from [`VerifiedReflexModel::bind_axes`].
    pub fn load_verified_with_axes(
        _runtime: &Runtime,
        verified: &VerifiedReflexModel,
        contract: &SafetyReflexIoContract,
        axes: BoundReflexAxes,
    ) -> io::Result<Self> {
        let axis_count = verified.joint_names.len();
        if axes.len() != axis_count {
            return Err(invalid(
                "pre-bound reflex axes count differs from verified model joint_names",
            ));
        }
        if verified.sha256 != contract.sha256 {
            return Err(invalid(
                "reflex model SHA-256 differs from SafetyReflexIoContract",
            ));
        }
        let session = build_ort_session(&verified.bytes, NonZeroUsize::MIN)?;
        let (history_len, frame_dim, output_name) = parse_reflex_shapes(&session, contract)?;
        let total_input_words = history_len
            .checked_mul(frame_dim)
            .ok_or_else(|| invalid("reflex input dimension overflow"))?;
        let allocator = Allocator::default();
        let mut input =
            Tensor::new(&allocator, [1, history_len, frame_dim]).map_err(io::Error::other)?;
        input.extract_tensor_mut().1.fill(0.0);
        let output = Tensor::<f32>::new(&allocator, [1, axis_count]).map_err(io::Error::other)?;
        let run = RunOptions::new()
            .map_err(io::Error::other)?
            .with_outputs(OutputSelector::default().preallocate(output_name, output));

        let mut engine = ReflexEngine {
            session,
            input,
            run,
            total_input_words,
            axis_count,
        };
        let mut warmup_out = vec![0.0f32; axis_count];
        engine
            .run_loaded(axes.as_slice(), &mut warmup_out)
            .map_err(|k| io::Error::new(io::ErrorKind::InvalidData, k.as_str()))?;

        Ok(Self {
            layout: ReflexLayout {
                history_len,
                frame_dim,
                axis_count,
                frame_layout: verified.frame_layout,
                period_ns: verified.period_ns,
                gyro_scale_rad_s: verified.gyro_scale_rad_s as f32,
                velocity_scale_rad_s: verified.velocity_scale_rad_s as f32,
                has_remaining_slot: verified.frame_layout.remaining_slot_offset.is_some(),
            },
            axes,
            engine: Mutex::new(engine),
        })
    }

    pub const fn layout(&self) -> ReflexLayout {
        self.layout
    }

    pub fn axes(&self) -> &[BoundReflexAxis] {
        self.axes.as_slice()
    }

    pub fn bound_axes(&self) -> &BoundReflexAxes {
        &self.axes
    }

    pub const fn snapshot_words(&self) -> usize {
        self.layout.history_len * self.layout.frame_dim
    }

    pub const fn action_words(&self) -> usize {
        self.layout.axis_count
    }

    /// Zero-allocation f32 inference path returning targets clamped to intersected limits.
    pub fn evaluate_direct_f32(
        &self,
        history_flat: &[f32],
        out_targets: &mut [f32],
    ) -> Result<(), EvaluationFailureKind> {
        let mut engine = self
            .engine
            .lock()
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        let total_input_words = engine.total_input_words;
        if history_flat.len() != total_input_words || out_targets.len() != engine.axis_count {
            return Err(EvaluationFailureKind::InvalidObservationDim);
        }
        {
            let (_, dst_slice) = engine.input.extract_tensor_mut();
            if dst_slice.len() != total_input_words {
                return Err(EvaluationFailureKind::InvalidObservationDim);
            }
            for (dst, &src) in dst_slice.iter_mut().zip(history_flat) {
                if !src.is_finite() {
                    return Err(EvaluationFailureKind::NonFiniteInput);
                }
                *dst = src;
            }
        }
        engine.run_loaded(self.axes.as_slice(), out_targets)
    }

    /// Zero-allocation `f64` mailbox bridge evaluator for [`crate::worker::PreloadedPolicySlot`].
    pub fn evaluate_direct(
        &self,
        snapshot: &[f64],
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        let mut engine = self
            .engine
            .lock()
            .map_err(|_| EvaluationFailureKind::RuntimeError)?;
        let total_input_words = engine.total_input_words;
        let axis_count = engine.axis_count;
        if snapshot.len() != total_input_words
            || out_positions.len() != axis_count
            || out_raw_action.len() != axis_count
            || axis_count > MAX_MAILBOX_ACTION_WORDS
        {
            return Err(EvaluationFailureKind::InvalidObservationDim);
        }
        {
            let (_, dst_slice) = engine.input.extract_tensor_mut();
            if dst_slice.len() != total_input_words {
                return Err(EvaluationFailureKind::InvalidObservationDim);
            }
            for (dst, &src) in dst_slice.iter_mut().zip(snapshot) {
                let v = src as f32;
                if !v.is_finite() {
                    return Err(EvaluationFailureKind::NonFiniteInput);
                }
                *dst = v;
            }
        }
        let mut clamped = [0.0f32; MAX_MAILBOX_ACTION_WORDS];
        engine.run_loaded(self.axes.as_slice(), &mut clamped[..axis_count])?;
        for i in 0..axis_count {
            let v = f64::from(clamped[i]);
            out_positions[i] = v;
            out_raw_action[i] = v;
        }
        Ok(())
    }
}
