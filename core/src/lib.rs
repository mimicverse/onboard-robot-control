// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pure 50 Hz hard real-time safety and policy microkernel (`robot-core`).
//!
//! - Zero simulation code (`0` lines of MuJoCo, `0` `#[cfg(feature = "simulation")]`)
//! - Zero `/dev/*` direct hardware device access (talks exclusively to the HAL daemon via `hal_rt`)
//! - Zero SQLite or database dependencies
//! - `#![forbid(unsafe_code)]` across the entire library crate

#![forbid(unsafe_code)]

pub mod authority;
pub mod command_prep;
pub mod config;
pub mod control_server;
pub mod hal_client;
pub mod playback;
pub mod preload;
pub mod rt_bridge;
pub mod rt_loop;
pub mod settling;

pub use authority::{
    AdmissionRelease, AuthorityLedger, AuthorityRejection, AuthorityTakeover, GimbalAuthority,
    SequenceWatermark,
};
pub use command_prep::{
    ActiveGimbalCmd, CommandPrepError, ControlQuery, NormalizedControlRequest,
    OrdinaryWriteCommand, PolicyPrepEntry, PolicyPrepTable, PreparedGimbalControl,
    PreparedPolicyInput, PreparedPolicyStart, PreparedRtAction, RtCommandReply, RtRetiredResources,
    normalize_control_request_off_rt, prepare_control_request_off_rt,
};
pub use config::{
    CONTROL_PERIOD_NS, CheckConfigReport, CoreConfig, DEFAULT_ADOPT_BUDGET_NS,
    DEFAULT_INFERENCE_BUDGET_NS, DefaultActuationConfig, KernelTimingConfig, PolicyConfigEntry,
    RateDecelChannelSpec, RateRamp, SafetyReflexConfig, SettlePlan, StopPlan, TargetDomain,
    ValidatedBaseConfig, VerifiedDigests, cold_check_config, compute_approval_digest_v1,
    compute_rate_channel_mask, compute_rate_decel_specs, load_and_validate_base_config,
    pack_body_limits_f32, resolve_named_joints, resolve_os_user_uid,
    resolve_os_user_uid_from_passwd_str, resolve_peer_uid, topology_body_mask,
};
pub use control_server::{
    ControlPeerPolicy, ControlServerPool, DEFAULT_CONTROL_FRAME_DEADLINE,
    DEFAULT_CONTROL_IDLE_TIMEOUT, MAX_CONTROL_CLIENTS, bind_control_socket,
    unlink_control_socket_if_owned,
};
pub use hal_client::{
    HalHandshakeIdentity, HalSessionBinding, SeqPacketListener, SeqPacketStream,
    connect_hal_verified, connect_hal_verified_with_retry, perform_hal_hello,
    perform_hal_hello_raw, verify_hello_resp,
};
pub use playback::{
    MAX_PLAYBACK_HANDLES, PlaybackBank, PlaybackReleaseBinding, PlaybackTrajectory,
};
pub use preload::{
    KernelPolicyCatalog, NO_GIMBAL_JOINTS, NO_GIMBAL_LIMITS, PolicyPreloadOptions, PolicySlotId,
    PreloadOutcome, PreloadRequest, PreloadedSafetyReflex, RegisteredPolicy, RegisteredPolicyKind,
    preload_policies,
};
pub use rt_bridge::{BridgeSlotCmd, CancelPendingOutcome, RtSharedBridge, WorkerErrorReport};
pub use rt_loop::{
    KernelIdentity, RobotKernel, RtConsistentSnapshot, RtTickOutcome,
    build_motion_snapshot_from_rt, is_ready_off,
};
pub use settling::{
    DEFAULT_SETTLE_CONSECUTIVE_SLOTS, DEFAULT_SETTLE_TIMEOUT_MS, DEFAULT_SETTLE_VELOCITY_RAD_PER_S,
    PhysicalSettlingTracker, SettlingBudget, SettlingConfig, SettlingPhase, SettlingStatus,
};
