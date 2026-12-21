// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Declarative ONNX skill policies (`PolicyIoContract`) and opt-in fall-protection safety
//! reflex (`SafetyReflexIoContract`) with dynamic axis counts, single-SSOT per-term observation
//! delays (including per-term delay overrides), zero-alloc 50 Hz RT evaluation (`SkillPolicy`,
//! `FallReflexRuntime` / `ProtectingEpisode`), and non-blocking single-flight inference worker
//! exchange.
//!
//! Strictly 4-layer acyclic internal architecture (`worker -> execution -> admission -> contract`):
//! - [`contract`]: Model I/O contracts (`PolicyIoContract`, `SafetyReflexIoContract`) and inline ONNX protobuf metadata qualification.
//! - [`admission`]: Dynamic-axis joint binding, entry gates, settling limits.
//! - [`execution`]: Timed/reference programs, ORT session engine, observation ring, endpoint hold, `SkillPolicy`, and zero-alloc opt-in `FallReflexRuntime` / `ProtectingEpisode`.
//! - [`worker`]: Lock-free-protocol single-flight warmed inference worker thread.

pub mod admission;
pub mod contract;
pub mod execution;
#[cfg(feature = "test-support")]
pub mod test_fixtures;
pub mod worker;

pub use admission::{
    CompiledEntryGate, EntryGate, EntryGateMismatch, EntryPoseSpec, EntryPosesFile,
    HandoffEntryPose, Joint, JointGoalRange, SettlingLimits,
};
pub use contract::{
    ActionHistoryReset, CONTRACT_VERSION, HistoryLayout, MAX_MAILBOX_ACTION_WORDS,
    MAX_MAILBOX_SNAPSHOT_WORDS, Metadata, ObservationTerm, OnnxInspection, PolicyIoContract,
    REFLEX_COMMAND_SEMANTICS, REFLEX_SIGNAL_LAYOUT, ReflexFrameLayout, ResolvedObservationLayout,
    SafetyReflexIoContract, Tensor3DSpec, TensorSpec, ValidatedPolicyContract, digest_raw_bytes,
    digest_raw_hex, intersect_finite_intervals, parse_csv_f32, parse_csv_f64, parse_csv_strings,
    qualify, qualify_inline, validate_finite_interval, validate_finite_interval_f32,
    verify_raw_sha256_hex,
};
pub use execution::{
    BoundReflexAxes, BoundReflexAxis, CompiledSkillPlan, DeviceJointFeedbackView,
    EvaluationFailureKind, FallReflexRuntime, PolicySlotId, PreloadedSafetyReflex,
    ProtectingEpisode, ReferenceCommandField, ReferenceCommandLayout, ReferenceProgramLimits,
    ReferenceProgramSource, ReferenceTraversal, ReflexArmingSpec, ReflexAxisTarget, ReflexConfig,
    ReflexGimbalOverride, ReflexLayout, ReflexLifecycle, ReflexObservationBuffer, ReflexPolicy,
    ReflexSettleSpec, ReflexSpec, ReflexStepDecision, ReflexStepOutcome, ReflexTimingSpec,
    ReflexTriggerSpec, Runtime, SelfContainedProgram, SkillPolicy, ValidatedSelfContainedProgram,
    VerifiedOnnxModel, VerifiedReflexModel, body_observation_from_device,
    is_self_contained_command_semantics, parse_reference_command_layout,
    qualify_self_contained_endpoint_hold, validate_reference_bank_json,
    validate_reference_bank_reset_validation, validate_self_contained_command_semantics,
    validate_self_contained_program,
};
pub use onboard_robot_control_sdk::{
    BodyObservation, JointFeedback, MotionStage, PolicyObservation, PolicyReference, PolicyState,
    PolicyStepError, Sample, SkillChannelSpec, SkillChannelValue, SkillInput, TimedPolicySchedule,
};
pub use worker::{
    InferenceWorker, NICE_FALLBACK_PRIORITY, ORT_WORKER_FIFO_PRIORITY, PreloadedPolicySlot,
    RT_LOOP_FIFO_PRIORITY, RtPriorityOutcome, WorkerError, WorkerMissDiagnostics,
    WorkerSnapshotInput, WorkerStepOutput, boost_current_thread_rt_priority,
};
