// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Layer-2 policy execution: timed/reference programs, ONNX Runtime session engine,
//! feedback-driven endpoint hold, observation ring, safety-reflex runtime, HAL device adapters,
//! and `SkillPolicy` runtime facade.

mod compiled;
pub mod device_adapter;
mod engine;
mod observation;
pub mod program;
mod program_spec;
mod receiver;
pub mod reflex;
mod reflex_config;
pub mod reflex_runtime;
mod reflex_spec;
pub mod runtime;

pub use device_adapter::{DeviceJointFeedbackView, body_observation_from_device};
pub use engine::EvaluationFailureKind;
#[cfg(feature = "test-support")]
pub(crate) use observation::{History, HistoryInit};
#[cfg(feature = "test-support")]
pub(crate) use program::ProgramMotion;
pub use program::{
    ReferenceCommandField, ReferenceCommandLayout, ReferenceProgramLimits, ReferenceProgramSource,
    ReferenceTraversal, SelfContainedProgram, ValidatedSelfContainedProgram,
    is_self_contained_command_semantics, parse_reference_command_layout,
    qualify_self_contained_endpoint_hold, validate_reference_bank_json,
    validate_reference_bank_reset_validation, validate_self_contained_command_semantics,
    validate_self_contained_program,
};
pub use reflex::{
    BoundReflexAxes, BoundReflexAxis, ReflexArmingSpec, ReflexAxisTarget, ReflexLayout,
    ReflexPolicy, ReflexSettleSpec, ReflexSpec, ReflexTimingSpec, ReflexTriggerSpec,
    VerifiedReflexModel,
};
pub use reflex_runtime::{
    FallReflexRuntime, PolicySlotId, PreloadedSafetyReflex, ProtectingEpisode, ReflexConfig,
    ReflexGimbalOverride, ReflexLifecycle, ReflexObservationBuffer, ReflexStepDecision,
    ReflexStepOutcome,
};
pub use runtime::{CompiledSkillPlan, Runtime, SkillPolicy, VerifiedOnnxModel};
