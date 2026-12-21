// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pure `v0.6.0` `control.sock` request, response, and live motion snapshot wire contracts.

use crate::{authority::StartIntent, skill::SkillInput};
pub use onboard_hardware_sdk::{
    hal_rt::{
        DeviceGuardSnapshot, GIMBAL_FAULT_INITIALIZATION_LOCKED, GimbalAxis, GimbalCmdOutcome,
        GimbalFeedback, GimbalRunState, HAL_CAP_BODY_JOINTS, HAL_CAP_EMERGENCY_DIRECT,
        HAL_CAP_GIMBAL, HAL_CAP_IMU, HAL_CAP_PRESSURE, HAL_CAP_SIMULATION, HAL_CAP_TOUCH,
        InhibitReason, MAX_BODY_JOINTS, MAX_GIMBAL_AXES, REJECT_CODE_NONE, RejectCode,
        VALID_ALL_AXES_MASK, VALID_BODY_JOINT_MASK, VALID_GIMBAL_AXIS_MASK,
        deg_limit_to_inward_rad_f32, reject_code_label,
    },
    release::ActiveRelease,
};
#[cfg(feature = "json-rpc")]
use serde::{Deserialize, Serialize};

/// Protocol version on `control.sock`. Incompatible versions fail closed.
pub const CONTROL_PROTOCOL_VERSION: u16 = 1;

/// Maximum serialized payload bytes for any single `control.sock` frame (`2 MiB`).
///
/// Sized above the worst-case JSON serialization of [`MAX_PLAYBACK_WAYPOINTS`] (`4096` waypoints
/// with full-precision scientific-notation `f32` values, ~1.7 MiB) so `PreparePlayback` always
/// round-trips cleanly within the framing ceiling.
pub const MAX_CONTROL_FRAME_BYTES: usize = 2 * 1024 * 1024;

/// Maximum waypoints permitted in a single `PreparePlayback` request.
pub const MAX_PLAYBACK_WAYPOINTS: usize = 4096;

/// Validates that `[lo, hi]` is a finite, strictly non-empty physical interval (`lo < hi`)
/// whose bounds also remain finite and strictly ordered (`lo_f32 < hi_f32`) after `f32` cast.
#[inline]
pub fn validate_finite_interval(bounds: [f64; 2]) -> Option<[f64; 2]> {
    let [lo, hi] = bounds;
    let lo_f32 = lo as f32;
    let hi_f32 = hi as f32;
    if lo.is_finite()
        && hi.is_finite()
        && lo < hi
        && lo_f32.is_finite()
        && hi_f32.is_finite()
        && lo_f32 < hi_f32
    {
        Some([lo, hi])
    } else {
        None
    }
}

/// Validates both intervals and returns their strictly non-empty intersection (`lo < hi`, verified
/// both in `f64` and after `f32` cast), rejecting degenerate `[x, x]` or inverted intervals.
#[inline]
pub fn intersect_finite_intervals(a: [f64; 2], b: [f64; 2]) -> Option<[f64; 2]> {
    let [a_lo, a_hi] = validate_finite_interval(a)?;
    let [b_lo, b_hi] = validate_finite_interval(b)?;
    validate_finite_interval([a_lo.max(b_lo), a_hi.min(b_hi)])
}

/// Validates `[lo, hi]` via [`validate_finite_interval`] and converts it to `[f32; 2]`.
#[inline]
pub fn validate_finite_interval_f32(bounds: [f64; 2]) -> Option<[f32; 2]> {
    let [lo, hi] = validate_finite_interval(bounds)?;
    Some([lo as f32, hi as f32])
}

/// Returns `true` when gimbal axis `slot` carries open-loop command-only state on the frozen
/// `hal_rt` v1 wire contract (e.g. an open-loop PWM pitch axis where `valid_mask` bit `slot` is
/// `0`, `commanded_rad[slot]` is finite, and `uncertainty_rad[slot]` is strictly positive and
/// finite).
#[inline]
pub fn gimbal_axis_is_command_only(gimbal: &GimbalFeedback, slot: usize) -> bool {
    slot < MAX_GIMBAL_AXES
        && ((gimbal.valid_mask >> slot) & 1) == 0
        && gimbal.commanded_rad[slot].is_finite()
        && gimbal.uncertainty_rad[slot].is_finite()
        && gimbal.uncertainty_rad[slot] > 0.0
}

/// Resolves the best known finite angle in radians for gimbal axis `slot`:
/// - `Some(position_rad[slot])` when encoder-measured (`valid_mask` bit set and finite),
/// - `Some(commanded_rad[slot])` when open-loop command-only (`uncertainty_rad[slot] > 0.0`),
/// - `None` when genuinely unknown/uncalibrated/invalid.
#[inline]
pub fn gimbal_axis_known_angle_rad(gimbal: &GimbalFeedback, slot: usize) -> Option<f32> {
    if slot >= MAX_GIMBAL_AXES {
        return None;
    }
    if ((gimbal.valid_mask >> slot) & 1) != 0 && gimbal.position_rad[slot].is_finite() {
        Some(gimbal.position_rad[slot])
    } else if gimbal_axis_is_command_only(gimbal, slot) {
        Some(gimbal.commanded_rad[slot])
    } else {
        None
    }
}

/// Single authoritative body motion mode owned by `robot-core`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum MotionMode {
    #[default]
    Standby,
    Manual,
    Policy,
    Playback,
}

/// Lifecycle phase of the active motion execution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum MotionPhase {
    #[default]
    Idle,
    Active,
    Stopping,
    HoldSettled,
    Completed,
    Faulted,
}

/// Explicit reason for ending or inhibiting motion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum TerminationReason {
    #[default]
    None,
    Completed,
    Stopped,
    Released,
    SafetyFault,
    EStop,
    InferenceMissed,
    FallProtected,
}

/// Manual target command for bounded joint-space positioning.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct ManualTarget {
    pub joint_mask: u32,
    pub target_rad: [f32; MAX_BODY_JOINTS],
    pub kp_scale: [f32; MAX_BODY_JOINTS],
    pub kd_scale: [f32; MAX_BODY_JOINTS],
}

impl ManualTarget {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.joint_mask == 0 || (self.joint_mask & !VALID_BODY_JOINT_MASK) != 0 {
            return Err("manual target joint mask is invalid");
        }
        if self.target_rad.iter().any(|v| !v.is_finite())
            || self.kp_scale.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.kd_scale.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("manual target contains non-finite or negative values");
        }
        Ok(())
    }
}

/// Launch specification submitted alongside `StartIntent` in `ControlRequest::StartPolicy`.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct PolicyLaunchSpec {
    pub policy_id: String,
    pub entry_digest: [u8; 32],
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub initial_input: Option<SkillInput>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub deadman_ttl_ms: Option<u32>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "std::ops::Not::not")
    )]
    pub arm_safety_reflex: bool,
}

/// Pre-validated playback trajectory waypoint loaded off the RT thread via `PreparePlayback`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct PlaybackWaypoint {
    pub elapsed_ms: u32,
    pub joint_mask: u32,
    pub positions_rad: [f32; MAX_BODY_JOINTS],
}

impl PlaybackWaypoint {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.joint_mask == 0 || (self.joint_mask & !VALID_BODY_JOINT_MASK) != 0 {
            return Err("playback waypoint joint mask is invalid");
        }
        if self.positions_rad.iter().any(|v| !v.is_finite()) {
            return Err("playback waypoint positions must be finite");
        }
        Ok(())
    }
}

/// Independent gimbal command opcode (hardware quirks such as body binding stay inside HAL).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum GimbalCommandKind {
    Stop,
    Home,
    Calibrate,
    Move,
}

/// Independent gimbal control command (separate generation from body motion).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct GimbalControlSpec {
    pub expected_boot_id: u128,
    pub expected_gimbal_generation: u64,
    pub sequence: u64,
    pub cmd: GimbalCommandKind,
    pub target_rad: [f32; MAX_GIMBAL_AXES],
}

impl GimbalControlSpec {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.target_rad.iter().any(|v| !v.is_finite()) {
            return Err("gimbal target angles must be finite");
        }
        Ok(())
    }
}

/// Authoritative body joint entry exported by `robot-core` from verified startup topology and
/// physical joint limits.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct PlatformJointInfo {
    pub assembly_index: u16,
    pub name: String,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub min_rad: Option<f64>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_rad: Option<f64>,
}

/// Preloaded policy entry-pose & actuation metadata exported by `robot-core` (SSOT).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct PlatformPolicyInfo {
    pub policy_id: String,
    pub active_mask: u32,
    pub default_kp_scale: f32,
    pub default_kd_scale: f32,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub entry_joint_positions_rad: Option<[f32; MAX_BODY_JOINTS]>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub entry_projected_gravity: Option<[f64; 3]>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub entry_max_joint_error_rad: Option<f64>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub entry_gravity_error_rad: Option<f64>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub entry_angular_speed_rad_per_s: Option<f64>,
}

/// Immutable startup platform identity, HAL capabilities, verified release/config digests, timing,
/// body joint table, and preloaded policy metadata (`policies: Vec<PlatformPolicyInfo>`) served
/// strictly off-RT by `ControlRequest::GetPlatformInfo`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct PlatformInfo {
    pub boot_id: u128,
    pub hal_boot_id: u128,
    pub hal_capabilities: u64,
    pub active_release: ActiveRelease,
    pub topology_sha256: [u8; 32],
    pub calibration_sha256: [u8; 32],
    pub resolved_limits_sha256: [u8; 32],
    pub control_period_ns: u64,
    pub body_joints: Vec<PlatformJointInfo>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub policies: Vec<PlatformPolicyInfo>,
}

/// Targeted exit action paired atomically with [`ControlRequest::TakeAuthorityAndExit`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum ExitAction {
    Stop,
    Release,
}

/// Pure `v0.6.0` requests sent over `control.sock`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum ControlRequest {
    GetSnapshot,
    GetPlatformInfo,
    EmergencyStop {
        trip_id: u64,
        reason_code: u16,
    },
    StartManual {
        intent: StartIntent,
        target: ManualTarget,
    },
    UpdateManual {
        expected_boot_id: u128,
        generation: u64,
        sequence: u64,
        target: ManualTarget,
    },
    StartPolicy {
        intent: StartIntent,
        spec: PolicyLaunchSpec,
    },
    UpdatePolicyInput {
        expected_boot_id: u128,
        generation: u64,
        sequence: u64,
        input: SkillInput,
    },
    PreparePlayback {
        platform_digest: [u8; 32],
        approval_digest: [u8; 32],
        catalog_generation: u64,
        waypoints: Vec<PlaybackWaypoint>,
        #[cfg_attr(
            feature = "json-rpc",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        kp_scale: Option<f32>,
        #[cfg_attr(
            feature = "json-rpc",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        kd_scale: Option<f32>,
    },
    StartPlayback {
        intent: StartIntent,
        handle_id: u64,
        expected_trajectory_digest: String,
    },
    GimbalControl(GimbalControlSpec),
    /// Graceful deceleration and physical settling to `HoldSettled`.
    Stop {
        expected_generation: Option<u64>,
    },
    /// Immediate torque-off revocation to `Standby`/`Idle`.
    Release {
        expected_generation: Option<u64>,
    },
    ClearEStop {
        expected_estop_epoch: u64,
    },
    /// Advances `robot-core`'s RT `authority_epoch` to fence stale ordinary writes at physical commit.
    TakeAuthority {
        expected_boot_id: u128,
    },
    /// Atomically verifies pre-takeover `expected_generation` (and `expected_boot_id` when non-zero),
    /// advances `authority_epoch`, body `generation`, and gimbal `generation` (resetting sequence
    /// watermarks), and executes the targeted `Stop` or `Release` in ONE RT commit.
    TakeAuthorityAndExit {
        expected_boot_id: u128,
        action: ExitAction,
        expected_generation: Option<u64>,
    },
    /// Wraps an ordinary mutating request with a strict RT `expected_authority_epoch` fence.
    Fenced {
        expected_authority_epoch: u64,
        request: Box<ControlRequest>,
    },
}

impl ControlRequest {
    /// Wraps this ordinary mutating request in [`ControlRequest::Fenced`] with the required
    /// RT `expected_authority_epoch` fence.
    pub fn fenced(self, expected_authority_epoch: u64) -> Self {
        Self::Fenced {
            expected_authority_epoch,
            request: Box::new(self),
        }
    }
}

/// Structured rejection code returned by `robot-core`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum ControlErrorCode {
    UnauthorizedRole,
    InvalidRequest,
    OutOfLimits,
    StaleGeneration,
    AuthorityEpochMismatch,
    SequenceViolation,
    HoldSettledRevival,
    StopNotAuthorized,
    SafetyInhibited,
    PolicyNotFound,
    PlaybackHandleNotFound,
    ReleaseMismatch,
    Timeout,
    Indeterminate,
    InternalError,
}

#[cfg(feature = "json-rpc")]
mod serde_gimbal_run_state {
    use super::GimbalRunState;
    use core::fmt;
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(state: &GimbalRunState, ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(state.as_str())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<GimbalRunState, D::Error> {
        struct RunStateVisitor;

        impl de::Visitor<'_> for RunStateVisitor {
            type Value = GimbalRunState;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a snake_case GimbalRunState string")
            }

            fn visit_str<E: de::Error>(self, s: &str) -> Result<GimbalRunState, E> {
                GimbalRunState::parse_str(s)
                    .ok_or_else(|| E::unknown_variant(s, GimbalRunState::VALID_STRS))
            }
        }

        de.deserialize_str(RunStateVisitor)
    }
}

/// Low-rate pressure ADC snapshot projected off-RT from HAL `SlowSensors`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct PressureSnapshot {
    pub sample_ns: u64,
    pub raw_adc: i32,
    pub millivolts: f32,
    pub valid: bool,
}

/// Low-rate capacitive touch snapshot projected off-RT from HAL `SlowSensors`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct TouchSnapshot {
    pub sample_ns: u64,
    pub active_mask: u32,
    pub changed_mask: u32,
    pub dropped_events: u32,
    pub resync_seq: u64,
    pub valid: bool,
}

/// Off-RT electrical & thermal summary projected from physical body joint feedback.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct BodyElectricalSnapshot {
    pub min_bus_voltage_mv: u16,
    pub max_bus_voltage_mv: u16,
    pub min_voltage_joint_idx: u8,
    pub max_motor_temp_c: i16,
    pub hottest_joint_idx: u8,
    /// Sum of absolute phase current magnitudes across all valid body joints (mA).
    pub total_current_ma: u32,
    /// Peak single-joint phase current magnitude across valid body joints (mA).
    pub peak_current_ma: u16,
    /// Assembly index of the joint reporting `peak_current_ma`.
    pub peak_current_joint_idx: u8,
}

/// Zero-allocation RT control loop, sensor-age, bus-read, and ORT inference latency snapshot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct RtTimingSnapshot {
    /// Most recent 50 Hz RT tick period (`now_ns - prev_now_ns`) in microseconds.
    pub period_us: u32,
    /// Maximum RT tick period over the rolling window in microseconds.
    pub period_max_us: u32,
    /// Maximum absolute tick jitter `|period - nominal_period|` over the rolling window in microseconds.
    pub jitter_max_us: u32,
    /// Most recent `tick_rt` CPU/compute duration in microseconds.
    pub rt_compute_us: u32,
    /// Maximum `tick_rt` compute duration over the rolling window in microseconds.
    pub rt_compute_max_us: u32,
    /// Most recent active policy ORT inference duration in microseconds (`None` when inactive).
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub policy_infer_us: Option<u32>,
    /// Maximum active policy ORT inference duration over the rolling window in microseconds.
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub policy_infer_max_us: Option<u32>,
    /// HAL -> Core body feedback delivery age (`now_ns - body.sample_ns`) in microseconds.
    pub body_ipc_age_us: u32,
    /// Measured physical body bus read duration (`body.sample_ns - output.dispatched_at_ns`)
    /// in microseconds when body actuators are energized (`None` in standby).
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub body_bus_read_us: Option<u32>,
    /// Physical IMU midpoint age at RT consumption (`now_ns - midpoint(start, end)`) in microseconds.
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub imu_age_us: Option<u32>,
    /// Maximum physical IMU midpoint age over the rolling window in microseconds.
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub imu_age_max_us: Option<u32>,
    /// IMU conversion window span (`sample_end_ns - sample_start_ns`) in microseconds.
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub imu_span_us: Option<u32>,
    /// Gimbal feedback age at RT consumption (`now_ns - gimbal.sample_ns`) in microseconds.
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub gimbal_age_us: Option<u32>,
    /// Cumulative policy inference deadline misses.
    pub inference_misses: u64,
    /// Cumulative non-blocking HAL frame congestion drops.
    pub congestion_drops: u64,
}

/// Consistent live point-in-time snapshot of `robot-core` motion, ownership, and HAL safety.
///
/// Static startup metadata (`active_release`, `hal_capabilities`, config digests, joint catalog,
/// and preloaded policy metadata `policies: Vec<PlatformPolicyInfo>`) lives once on
/// [`PlatformInfo`] via `ControlRequest::GetPlatformInfo`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct MotionSnapshot {
    pub boot_id: u128,
    pub hal_boot_id: u128,
    pub connection_epoch: u64,
    pub authority_epoch: u64,
    pub generation: u64,
    pub gimbal_generation: u64,
    pub mode: MotionMode,
    pub phase: MotionPhase,
    pub termination_reason: TerminationReason,
    pub reflex_armed: bool,
    pub reflex_active: bool,
    pub reflex_trigger_seq: u64,
    pub slot: u64,
    pub sampled_at_ns: u64,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub active_policy_id: Option<String>,
    pub safety: DeviceGuardSnapshot,
    pub joint_valid_mask: u32,
    /// Bitmask of body joints reporting an out-of-range raw single-turn encoder wrap (`valid_mask` bit 0).
    pub joint_position_invalid_mask: u32,
    pub joint_torque_on_mask: u32,
    /// Live hardware fault bitmask (`DeviceState.body.fault_mask`), distinct from latched `safety.fault_mask`.
    pub joint_fault_mask: u32,
    pub joint_position_rad: [f32; MAX_BODY_JOINTS],
    pub joint_velocity_rad_per_s: [f32; MAX_BODY_JOINTS],
    /// Raw 16-bit hardware position register word per body joint (`0` when unavailable).
    pub joint_raw_position_word: [u16; MAX_BODY_JOINTS],
    pub gimbal_position_rad: [f32; MAX_GIMBAL_AXES],
    pub gimbal_commanded_rad: [f32; MAX_GIMBAL_AXES],
    pub gimbal_uncertainty_rad: [f32; MAX_GIMBAL_AXES],
    #[cfg_attr(feature = "json-rpc", serde(with = "serde_gimbal_run_state"))]
    pub gimbal_run_state: GimbalRunState,
    pub gimbal_stop_confirmed: bool,
    pub gimbal_sample_ns: u64,
    pub gimbal_valid_mask: u8,
    pub gimbal_fault_code: u16,
    pub gimbal_calibrated_mask: u8,
    pub imu_valid: bool,
    pub imu_projected_gravity: [f64; 3],
    pub imu_angular_velocity_rad_per_s: [f64; 3],
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub imu_orientation_wxyz: Option<[f64; 4]>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub pressure: Option<PressureSnapshot>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub touch: Option<TouchSnapshot>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub rt_timing: Option<RtTimingSnapshot>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub body_electrical: Option<BodyElectricalSnapshot>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub joint_bus_voltage_mv: Vec<u16>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub joint_temperature_c: Vec<i16>,
    #[cfg_attr(
        feature = "json-rpc",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub joint_current_ma: Vec<i16>,
    pub ready_off: bool,
}

impl MotionSnapshot {
    /// Returns true when the gimbal is in [`GimbalRunState::Stopped`] (zero wire duplication).
    pub const fn gimbal_stopped(&self) -> bool {
        self.gimbal_run_state.is_stopped()
    }

    /// Returns true when HAL safety guard currently allows energization.
    pub const fn motion_allowed(&self) -> bool {
        self.safety.allows_energization()
    }

    /// Returns the highest-priority HAL safety inhibit reason.
    pub const fn inhibit_reason(&self) -> InhibitReason {
        self.safety.inhibit_reason()
    }

    /// Returns true when an active HAL inhibit latch requires an explicit `ClearEStop`.
    pub const fn clear_required(&self) -> bool {
        self.safety.needs_clear()
    }

    /// Returns true when `ClearEStop` preconditions are met on the HAL safety guard.
    ///
    /// Checks live `joint_fault_mask == 0` (not latched `safety.fault_mask`) so recovered
    /// transient hardware faults can be cleared via `ClearEStop`, and allows unconfirmed axes
    /// so HAL's `ClearVerify` probe can run.
    pub const fn clear_allowed(&self) -> bool {
        self.safety.needs_clear() && self.safety.estop_epoch != 0 && self.joint_fault_mask == 0
    }
}

/// Pure `v0.6.0` responses emitted over `control.sock`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(rename_all = "snake_case"))]
pub enum ControlResponse {
    Snapshot(Box<MotionSnapshot>),
    PlatformInfo(Box<PlatformInfo>),
    Accepted {
        generation: u64,
    },
    PlaybackPrepared {
        boot_id: u128,
        handle_id: u64,
        waypoint_count: usize,
        trajectory_digest: String,
    },
    GimbalAccepted {
        gimbal_generation: u64,
    },
    AuthorityTaken {
        authority_epoch: u64,
        generation: u64,
        gimbal_generation: u64,
    },
    Rejected {
        code: ControlErrorCode,
        message: String,
        current_generation: u64,
    },
}
