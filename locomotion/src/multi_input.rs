// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Multi-input Rank-N ONNX policy runtime executor.
//!
//! Supports named `float32` input tensors of arbitrary static rank (e.g. `[1, N]`, `[1, T, D]`,
//! `[1, C, H, W]`) bound by exact ONNX graph input name regardless of graph declaration order.

use crate::invalid;
use ort::{
    memory::Allocator,
    session::{HasSelectedOutputs, OutputSelector, RunOptions, Session, SessionInputValue},
    value::{Tensor, TensorElementType, ValueType},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    num::NonZeroUsize,
};

/// One named `float32` ONNX input tensor contract of arbitrary positive static rank.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NamedTensorInput {
    pub name: String,
    pub shape: Vec<usize>,
}

impl NamedTensorInput {
    pub fn element_count(&self) -> io::Result<usize> {
        if self.name.trim().is_empty() || self.shape.is_empty() {
            return Err(invalid(
                "multi-input ONNX tensor requires non-empty name and rank >= 1",
            ));
        }
        let mut total = 1usize;
        for &dim in &self.shape {
            if dim == 0 {
                return Err(invalid(
                    "multi-input ONNX tensor dimension must be positive",
                ));
            }
            total = total
                .checked_mul(dim)
                .ok_or_else(|| invalid("multi-input ONNX tensor element count overflow"))?;
        }
        Ok(total)
    }
}

/// Maximum number of named ONNX input tensors kept inline on the stack (matches ORT `STACK_SESSION_INPUTS`).
pub const MAX_MULTI_INPUTS: usize = 6;

/// Maximum total NUL-terminated tensor-name bytes kept inline on the stack (matches ORT `STACK_CSTR_ARRAY_MAX_TOTAL`).
const MAX_STACK_NAME_BYTES: usize = 768;

/// Complete multi-input / single-output ONNX tensor contract for Rank-N policies.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MultiInputContract {
    pub inputs: Vec<NamedTensorInput>,
    pub output_name: String,
    pub output_shape: Vec<usize>,
}

impl MultiInputContract {
    pub fn validate(&self) -> io::Result<(usize, usize)> {
        if self.inputs.is_empty()
            || self.inputs.len() > MAX_MULTI_INPUTS
            || self.output_name.trim().is_empty()
            || self.output_shape.is_empty()
        {
            return Err(invalid("invalid multi-input ONNX contract"));
        }
        let mut seen = BTreeSet::new();
        let mut total_inputs = 0usize;
        let mut total_input_name_bytes = 0usize;
        for spec in &self.inputs {
            if !seen.insert(spec.name.as_str()) {
                return Err(invalid("duplicate ONNX input tensor name in contract"));
            }
            total_input_name_bytes = total_input_name_bytes
                .checked_add(spec.name.len() + 1)
                .ok_or_else(|| invalid("ONNX input name length overflow"))?;
            total_inputs = total_inputs
                .checked_add(spec.element_count()?)
                .ok_or_else(|| invalid("total multi-input element count overflow"))?;
        }
        if total_input_name_bytes >= MAX_STACK_NAME_BYTES
            || self.output_name.len() + 1 >= MAX_STACK_NAME_BYTES
        {
            return Err(invalid(
                "ONNX tensor names exceed zero-allocation stack limit",
            ));
        }
        let mut total_output = 1usize;
        for &dim in &self.output_shape {
            if dim == 0 {
                return Err(invalid("ONNX output tensor dimension must be positive"));
            }
            total_output = total_output
                .checked_mul(dim)
                .ok_or_else(|| invalid("ONNX output element count overflow"))?;
        }
        Ok((total_inputs, total_output))
    }
}

/// Verify a graph tensor shape matches a contracted static batch-1 shape,
/// permitting a dynamic batch dimension (`-1`) on axis 0 when contracted batch is `1`.
pub(crate) fn shape_matches(actual: &[i64], expected: &[i64]) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    actual
        .iter()
        .zip(expected)
        .enumerate()
        .all(|(axis, (&a, &e))| a == e || (axis == 0 && e == 1 && a < 0))
}

/// Reusable, pre-allocated CPU-only Rank-N multi-input ONNX Runtime executor.
pub struct MultiInputEngine {
    session: Session,
    contract: MultiInputContract,
    /// `(flat_offset, element_count)` per tensor in ONNX graph declaration order.
    input_slices: Vec<(usize, usize)>,
    total_input_elements: usize,
    inputs: Vec<Tensor<f32>>,
    expected_out_i64: Vec<i64>,
    output_size: usize,
    run: RunOptions<HasSelectedOutputs>,
}

impl MultiInputEngine {
    /// Load and validate a multi-input ONNX model from verified bytes (rejecting external data).
    pub fn load(
        model_bytes: &[u8],
        contract: MultiInputContract,
        threads: NonZeroUsize,
    ) -> io::Result<Self> {
        let (total_input_elements, output_size) = contract.validate()?;
        crate::onnx::qualify_inline(model_bytes)?;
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
            .commit_from_memory(model_bytes)
            .map_err(io::Error::other)?;

        // Map every contracted input name to its `(flat_offset, element_count, shape)`.
        let mut contract_inputs: BTreeMap<&str, (usize, usize, &[usize])> = BTreeMap::new();
        let mut flat_offset = 0usize;
        for spec in &contract.inputs {
            let count = spec.element_count()?;
            contract_inputs.insert(
                spec.name.as_str(),
                (flat_offset, count, spec.shape.as_slice()),
            );
            flat_offset += count;
        }
        if session.inputs().len() != contract_inputs.len() {
            return Err(invalid(
                "multi-input ONNX graph input count differs from contract",
            ));
        }

        // Bind tensors in graph declaration order after exact name + dtype + shape verification,
        // enabling zero-allocation positional slice dispatch in `execute()`.
        let allocator = Allocator::default();
        let mut input_slices = Vec::with_capacity(contract.inputs.len());
        let mut inputs = Vec::with_capacity(contract.inputs.len());
        let mut matched = BTreeSet::new();
        for outlet in session.inputs() {
            let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
                return Err(invalid("multi-input ONNX graph contains non-tensor input"));
            };
            if *ty != TensorElementType::Float32 {
                return Err(invalid("multi-input ONNX graph input must be float32"));
            }
            let Some(&(offset, count, expected_shape)) = contract_inputs.get(outlet.name()) else {
                return Err(invalid(
                    "unexpected ONNX input name not present in contract",
                ));
            };
            if !matched.insert(outlet.name()) {
                return Err(invalid("duplicate ONNX input name in graph"));
            }
            let expected_i64: Vec<i64> = expected_shape
                .iter()
                .map(|&d| i64::try_from(d).map_err(|_| invalid("ONNX dim overflow")))
                .collect::<io::Result<_>>()?;
            if !shape_matches(shape.as_ref(), expected_i64.as_slice()) {
                return Err(invalid("multi-input ONNX tensor shape mismatch"));
            }
            let tensor =
                Tensor::<f32>::new(&allocator, expected_shape).map_err(io::Error::other)?;
            input_slices.push((offset, count));
            inputs.push(tensor);
        }
        if matched.len() != contract_inputs.len() {
            return Err(invalid("contracted ONNX input name missing from graph"));
        }

        if session.outputs().len() != 1 {
            return Err(invalid(
                "multi-input ONNX graph must expose exactly one output",
            ));
        }
        let output_outlet = &session.outputs()[0];
        if output_outlet.name() != contract.output_name {
            return Err(invalid("contracted ONNX output name missing from graph"));
        }
        let ValueType::Tensor {
            ty: out_ty,
            shape: out_shape,
            ..
        } = output_outlet.dtype()
        else {
            return Err(invalid("ONNX output is not a tensor"));
        };
        let expected_out_i64: Vec<i64> = contract
            .output_shape
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| invalid("ONNX dim overflow")))
            .collect::<io::Result<_>>()?;
        if *out_ty != TensorElementType::Float32
            || !shape_matches(out_shape.as_ref(), expected_out_i64.as_slice())
        {
            return Err(invalid("multi-input ONNX output dtype or shape mismatch"));
        }

        let output = Tensor::<f32>::new(&allocator, contract.output_shape.as_slice())
            .map_err(io::Error::other)?;
        let run = RunOptions::new()
            .map_err(io::Error::other)?
            .with_outputs(OutputSelector::default().preallocate(&contract.output_name, output));

        Ok(Self {
            session,
            contract,
            input_slices,
            total_input_elements,
            inputs,
            expected_out_i64,
            output_size,
            run,
        })
    }

    pub fn contract(&self) -> &MultiInputContract {
        &self.contract
    }

    /// Execute one batch-1 inference from a flat concatenated input slice matching contract order.
    /// Clears `output` to `0.0` on any error or non-finite value.
    pub fn execute(&mut self, flat_input: &[f32], output: &mut [f32]) -> io::Result<()> {
        if flat_input.len() != self.total_input_elements || output.len() != self.output_size {
            output.fill(0.0);
            return Err(invalid("multi-input ONNX slice size mismatch"));
        }
        if !flat_input.iter().all(|v| v.is_finite()) {
            output.fill(0.0);
            return Err(invalid("multi-input ONNX input contains non-finite value"));
        }
        for (tensor, &(offset, size)) in self.inputs.iter_mut().zip(&self.input_slices) {
            tensor
                .extract_tensor_mut()
                .1
                .copy_from_slice(&flat_input[offset..offset + size]);
        }
        macro_rules! run_stack_inputs {
            ($($n:literal),+ $(,)?) => {
                match self.inputs.len() {
                    $($n => {
                        let values: [SessionInputValue<'_>; $n] =
                            std::array::from_fn(|i| SessionInputValue::from(&self.inputs[i]));
                        self.session.run_with_options(values, &self.run)
                    })+
                    _ => unreachable!("validated MultiInputContract has 1..=MAX_MULTI_INPUTS inputs"),
                }
            };
        }
        let run_result = run_stack_inputs!(1, 2, 3, 4, 5, 6);
        let outputs = match run_result {
            Ok(outputs) => outputs,
            Err(error) => {
                output.fill(0.0);
                return Err(io::Error::other(error));
            }
        };
        let Some(selected) = outputs.get(self.contract.output_name.as_str()) else {
            output.fill(0.0);
            return Err(invalid("multi-input ONNX missing contracted output"));
        };
        let (shape, values) = match selected.try_extract_tensor::<f32>() {
            Ok(extracted) => extracted,
            Err(error) => {
                output.fill(0.0);
                return Err(io::Error::other(error));
            }
        };
        if shape.as_ref() != self.expected_out_i64.as_slice()
            || values.len() != self.output_size
            || !values.iter().all(|v| v.is_finite())
        {
            output.fill(0.0);
            return Err(invalid(
                "multi-input ONNX produced invalid or non-finite output",
            ));
        }
        output.copy_from_slice(values);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_input_contract_validates_rank_n_shapes_and_rejects_duplicates() {
        let ok = MultiInputContract {
            inputs: vec![
                NamedTensorInput {
                    name: "obs".into(),
                    shape: vec![1, 78],
                },
                NamedTensorInput {
                    name: "motion_ref".into(),
                    shape: vec![1, 8, 23],
                },
                NamedTensorInput {
                    name: "phase".into(),
                    shape: vec![1, 2],
                },
            ],
            output_name: "actions".into(),
            output_shape: vec![1, 23],
        };
        let (total_in, total_out) = ok.validate().unwrap();
        assert_eq!(total_in, 78 + 8 * 23 + 2);
        assert_eq!(total_out, 23);

        let dup = MultiInputContract {
            inputs: vec![
                NamedTensorInput {
                    name: "obs".into(),
                    shape: vec![1, 4],
                },
                NamedTensorInput {
                    name: "obs".into(),
                    shape: vec![1, 4],
                },
            ],
            output_name: "actions".into(),
            output_shape: vec![1, 23],
        };
        assert!(dup.validate().is_err());

        let zero_dim = MultiInputContract {
            inputs: vec![NamedTensorInput {
                name: "obs".into(),
                shape: vec![1, 0, 4],
            }],
            output_name: "actions".into(),
            output_shape: vec![1, 23],
        };
        assert!(zero_dim.validate().is_err());
    }

    #[test]
    fn shape_matches_permits_dynamic_batch_only_on_axis_zero() {
        assert!(shape_matches(&[1, 78], &[1, 78]));
        assert!(shape_matches(&[-1, 78], &[1, 78]));
        assert!(shape_matches(&[-1, 8, 23], &[1, 8, 23]));
        assert!(!shape_matches(&[1, -1], &[1, 78]));
        assert!(!shape_matches(&[-1, 78], &[2, 78]));
        assert!(!shape_matches(&[1, 78], &[1, 79]));
        assert!(!shape_matches(&[78], &[1, 78]));
    }

    #[test]
    fn multi_input_contract_enforces_ort_zero_alloc_stack_bounds() {
        let make_inputs = |n: usize| {
            (0..n)
                .map(|i| NamedTensorInput {
                    name: format!("in_{i}"),
                    shape: vec![1, 4],
                })
                .collect()
        };
        let six = MultiInputContract {
            inputs: make_inputs(MAX_MULTI_INPUTS),
            output_name: "actions".into(),
            output_shape: vec![1, 4],
        };
        assert_eq!(six.validate().unwrap(), (MAX_MULTI_INPUTS * 4, 4));

        let seven = MultiInputContract {
            inputs: make_inputs(MAX_MULTI_INPUTS + 1),
            output_name: "actions".into(),
            output_shape: vec![1, 4],
        };
        assert!(seven.validate().is_err());

        let long_name = MultiInputContract {
            inputs: vec![NamedTensorInput {
                name: "x".repeat(MAX_STACK_NAME_BYTES),
                shape: vec![1, 4],
            }],
            output_name: "actions".into(),
            output_shape: vec![1, 4],
        };
        assert!(long_name.validate().is_err());
    }
}
