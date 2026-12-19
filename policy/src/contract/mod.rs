// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Layer-0 policy model & I/O contracts (`PolicyIoContract`, tensor specs, and inline ONNX
//! protobuf metadata qualification).

pub mod io_contract;
pub mod onnx_metadata;

pub use io_contract::{
    ActionHistoryReset, CONTRACT_VERSION, HistoryLayout, MAX_MAILBOX_ACTION_WORDS,
    MAX_MAILBOX_SNAPSHOT_WORDS, ObservationTerm, OnnxInspection, PolicyIoContract,
    REFLEX_COMMAND_SEMANTICS, REFLEX_SIGNAL_LAYOUT, ReflexFrameLayout, ResolvedObservationLayout,
    SafetyReflexIoContract, Tensor3DSpec, TensorSpec, ValidatedPolicyContract, digest_raw_bytes,
    digest_raw_hex, intersect_finite_intervals, validate_finite_interval,
    validate_finite_interval_f32, verify_raw_sha256_hex,
};
pub(crate) use io_contract::{gravity_aligned, invalid, squared_norm};
pub use onnx_metadata::{
    Metadata, parse_csv_f32, parse_csv_f64, parse_csv_strings, qualify, qualify_inline,
};
