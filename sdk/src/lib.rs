// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pure `v0.6.0` `onboard-robot-control-sdk` wire contracts, CAS ownership anchors,
//! skill channel lattice, policy observation traits, and optional (`config-schema` / `json-rpc`)
//! canonical configuration & topology loaders.
//!
//! A client connection never supplies its own privilege identity; `robot-core` enforces
//! authorized peer UIDs via kernel `SO_PEERCRED`.

#![forbid(unsafe_code)]

pub mod authority;
#[cfg(feature = "config-schema")]
pub mod config;
pub mod policy;
#[cfg(feature = "config-schema")]
pub mod policy_schema;
pub mod protocol;
pub mod skill;
#[cfg(feature = "config-schema")]
pub mod topology;
pub mod transport;

pub use authority::{ResourceMask, StartIntent};
#[cfg(feature = "config-schema")]
pub use config::{
    CONTROL_PERIOD_NS, CheckConfigReport, CoreConfig, DEFAULT_ADOPT_BUDGET_NS,
    DEFAULT_INFERENCE_BUDGET_NS, DEFAULT_SETTLE_CONSECUTIVE_SLOTS, DEFAULT_SETTLE_TIMEOUT_MS,
    DEFAULT_SETTLE_VELOCITY_RAD_PER_S, DefaultActuationConfig, KernelTimingConfig,
    PolicyConfigEntry, SafetyReflexConfig, TargetDomain, ValidatedPolicySummary, VerifiedDigests,
    compute_approval_digest_v1, pack_body_limits_f32, resolve_os_user_uid,
    resolve_os_user_uid_from_passwd_str, resolve_peer_uid, topology_body_mask,
    validate_joint_names,
};
pub use onboard_hardware_sdk::clock::{self, monotonic_ns};
pub use onboard_hardware_sdk::hex::{format_hex_32, parse_hex_32};
pub use onboard_hardware_sdk::transport::is_forbidden_unix_socket_path;
#[cfg(unix)]
pub use onboard_hardware_sdk::transport::{SeqPacketListener, SeqPacketStream};
pub use policy::{
    BodyObservation, InferenceTag, JointFeedback, MotionStage, PolicyObservation, PolicyReference,
    PolicyState, PolicyStepError, ProgramProgress, Sample, StepControl, TimedPolicySchedule,
};
#[cfg(feature = "config-schema")]
pub use policy_schema::{
    EntryGate, EntryPoseSpec, EntryPosesFile, HandoffEntryPose, ReferenceProgramLimits,
    ReferenceTraversal, ReflexArmingSpec, ReflexSettleSpec, ReflexSpec, ReflexTimingSpec,
    ReflexTriggerSpec, SettlingLimits,
};
pub use protocol::{
    ActiveRelease, BodyElectricalSnapshot, CONTROL_PROTOCOL_VERSION, ControlErrorCode,
    ControlRequest, ControlResponse, DeviceGuardSnapshot, ExitAction,
    GIMBAL_FAULT_INITIALIZATION_LOCKED, GimbalAxis, GimbalCmdOutcome, GimbalCommandKind,
    GimbalControlSpec, GimbalFeedback, GimbalRunState, HAL_CAP_BODY_JOINTS,
    HAL_CAP_EMERGENCY_DIRECT, HAL_CAP_GIMBAL, HAL_CAP_IMU, HAL_CAP_PRESSURE, HAL_CAP_SIMULATION,
    HAL_CAP_TOUCH, InhibitReason, MAX_BODY_JOINTS, MAX_CONTROL_FRAME_BYTES, MAX_GIMBAL_AXES,
    MAX_PLAYBACK_WAYPOINTS, ManualTarget, MotionMode, MotionPhase, MotionSnapshot, PlatformInfo,
    PlatformJointInfo, PlatformPolicyInfo, PlaybackWaypoint, PolicyLaunchSpec, PressureSnapshot,
    REJECT_CODE_NONE, RejectCode, RtTimingSnapshot, TerminationReason, TouchSnapshot,
    VALID_ALL_AXES_MASK, VALID_BODY_JOINT_MASK, VALID_GIMBAL_AXIS_MASK,
    deg_limit_to_inward_rad_f32, gimbal_axis_is_command_only, gimbal_axis_known_angle_rad,
    intersect_finite_intervals, reject_code_label, validate_finite_interval,
    validate_finite_interval_f32,
};
pub use skill::{
    AuthorizedStopBehavior, ChannelDynamics, DENOM, MAX_SKILL_CHANNELS, SAFE_TICK_MAX,
    SAFE_TICK_MIN, SCALE_EXP_MAX, SCALE_EXP_MIN, SkillChannelSpec, SkillChannelValue, SkillInput,
    StopRamp, ValidatedSkillChannels, ticks_to_physical,
};
#[cfg(feature = "config-schema")]
pub use topology::{
    DEFAULT_CONTROL_HZ, LIMIT_BINDING_EPS, ResolvedBodyJoint, ResolvedElectricalLimits,
    ResolvedGimbalAxis, ResolvedGimbalConfig, ResolvedPlatformTopology, TopologyLoadOptions,
    apply_limits_bytes, load_topology_file, load_verified_topology_and_limits,
    parse_topology_bytes,
};
#[cfg(feature = "json-rpc")]
pub use transport::{
    CONTROL_FRAME_HEADER_BYTES, CONTROL_FRAME_MAGIC, ControlClient, decode_frame_header,
    encode_json_frame_into, read_frame, read_json_frame_with_buf, write_frame,
    write_json_frame_with_buf,
};
pub use transport::{PeerIdentity, connect_verified_stream, peer_identity};
