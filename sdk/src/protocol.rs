// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use rustix::time::{ClockId, clock_gettime};
use serde::{Deserialize, Serialize};
use std::{io, time::Duration};

/// Absolute nanoseconds on this Linux boot's CLOCK_MONOTONIC.
pub fn monotonic_ns() -> u64 {
    let t = clock_gettime(ClockId::Monotonic);
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

/// Boot-scoped monotonic timestamp identifying one deadline or observation instant.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BootTime {
    pub boot: String,
    pub ns: u64,
}

/// Execution scope supplied by a trusted Skill Runtime on its dedicated socket.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionBinding {
    pub run_binding: String,
    pub execution: String,
    pub step: String,
    pub target_revision: u64,
    pub modes: std::collections::BTreeSet<String>,
    pub until: BootTime,
}

/// Commands accepted by the separate local management endpoint.
#[derive(Debug, Deserialize, Serialize)]
pub enum Management {
    Status,
    Drain,
    RevokeObservation { endpoint: std::path::PathBuf },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationResetTarget {
    pub mode: String,
    pub pose_sha256: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationReset {
    pub binding: String,
    pub number: u64,
    pub until: BootTime,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<SimulationResetTarget>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub enum SimulationResetOutcome {
    Pending,
    Verified,
    NotFound,
    Conflict,
    Denied { reason: String },
    Unconfirmed { reason: String },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SimulationResetReport {
    pub binding: String,
    pub number: u64,
    pub outcome: SimulationResetOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<SimulationResetTarget>,
}

/// Lifecycle state reported by the local control management endpoint.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub enum ManagedState {
    Standby,
    Controlling,
    NeedsSettlement,
    Draining,
    Drained,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ManagementReport {
    pub binding: String,
    pub state: ManagedState,
    /// Whether this status read confirmed the bound locomotion modes' body observations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_feedback_available: Option<bool>,
}

impl BootTime {
    pub fn after(duration: Duration) -> io::Result<Self> {
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
        let ns = monotonic_ns()
            .checked_add(u64::try_from(duration.as_nanos()).map_err(io::Error::other)?)
            .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(Self {
            boot: boot.trim().into(),
            ns,
        })
    }
}

/// Kind of idempotent control operation referenced by [`Operation`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OperationKind {
    Acquire,
    Submit,
    Release,
    /// Query a zero-based slot of the original reference submission.
    Slot(u32),
}

/// Stable identifier of an idempotent control operation within a client session.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub kind: OperationKind,
    pub number: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointPosition {
    pub joint: String,
    pub position_rad: f64,
}

/// One sample of a teaching trajectory, timed from the start of the recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointWaypoint {
    pub elapsed_ns: u64,
    pub positions: Vec<JointPosition>,
}

/// Planar velocity in the assembled body frame. Positive axes are forward,
/// left and right-hand yaw about the up axis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodyVelocity {
    pub forward_m_per_s: f64,
    pub lateral_m_per_s: f64,
    pub yaw_rad_per_s: f64,
}

/// A continuous Walk plan holds each velocity for its declared slot count.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WalkSegment {
    pub slots: std::num::NonZeroU32,
    pub velocity: BodyVelocity,
}

/// Board-authorized commands for the assembled gimbal calibration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum GimbalCommand {
    Stop,
    Calibrate,
    Home,
    Relative {
        yaw_deg: f32,
        pitch_deg: f32,
    },
    /// Bind the current qualified board attitude source on this grant.
    BindBody,
    /// Set one body-relative axis, preserving the other device targets.
    BodyJoint {
        target: GimbalJointTarget,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GimbalJointTarget {
    Yaw(f32),
    Pitch(f32),
    Roll(f32),
}

/// Device or motion command submitted under an active control grant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Command {
    HoldAndEnable,
    Gimbal(GimbalCommand),
    Positions(Vec<JointPosition>),
    /// Ordered target for the policy instance activated by this grant.
    Reference {
        sequence: u64,
        slots: std::num::NonZeroU32,
        positions: Vec<JointPosition>,
    },
    /// A bounded teaching activation. Core determines the admitted slot count.
    Playback {
        sequence: u64,
        waypoints: Vec<JointWaypoint>,
    },
    Walk {
        sequence: u64,
        slots: std::num::NonZeroU32,
        velocity: BodyVelocity,
    },
    /// A bounded plan on one Walk activation, with handoff after its last slot.
    WalkPlan {
        sequence: u64,
        segments: Vec<WalkSegment>,
    },
    /// Run the complete posture transition selected by the active mode.
    Transition {
        sequence: u64,
    },
    /// Start or update the Walk bound to the original manual grant.
    WalkVelocity {
        mode: String,
        velocity: BodyVelocity,
    },
    /// Start the posture transition bound to the original manual grant.
    SelectTransition {
        mode: String,
    },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ReleaseTarget {
    Application(u64),
    Grant(u64),
    /// Explicit cancellation of the original manual Skill grant. A simulated
    /// provider may return to its initial posture after confirmed handback.
    CancelLocomotion(u64),
}

/// Select a visible disposition of an original Skill operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum WaitCondition {
    /// The original Submit or Release receipt, including the first visible finite grid.
    Receipt,
    /// The original finite plan Submit's final disposition.
    WalkFinished,
    /// The original manual transition's terminal support or interruption.
    TransitionFinished,
    /// The original Acquire's confirmed handback or denial.
    Handback,
    /// The original Acquire's settled outcome (granted, transferred, closed, or denied).
    AcquireSettled,
}

/// Client request framed over the local Robot Control Unix socket.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Request {
    /// Reserve an idle simulation reset as an independent joint operator.
    ResetSimulation(SimulationReset),
    /// Read a reset by its original world and request number.
    QuerySimulationReset {
        binding: String,
        number: u64,
    },
    Acquire {
        number: u64,
        binding: String,
        mode: String,
        resources: Vec<String>,
        until: BootTime,
    },
    /// Open one manual locomotion writer on the authenticated owner connection.
    /// Supply exactly one selected mode. The deadline bounds opening the writer.
    AcquireManualLocomotion {
        number: u64,
        binding: String,
        modes: Vec<String>,
        resources: Vec<String>,
        until: BootTime,
    },
    /// Prepare and acquire the successor of the named powered locomotion writer.
    AcquireManualLocomotionHandoff {
        number: u64,
        binding: String,
        modes: Vec<String>,
        resources: Vec<String>,
        until: BootTime,
        predecessor: LocomotionPredecessor,
    },
    /// Refresh the original manual grant on its owning authenticated connection.
    RenewManualLocomotion {
        grant: u64,
        claim: ExecutionBinding,
    },
    Submit {
        number: u64,
        grant: u64,
        command: Command,
        until: BootTime,
    },
    Release {
        number: u64,
        target: ReleaseTarget,
    },
    Query(Operation),
    /// The only request on a fresh, authenticated Skill readback connection.
    Wait {
        operation: Operation,
        condition: WaitCondition,
        until: BootTime,
    },
    /// Read the live manual action by original Acquire number.
    QueryLocomotion {
        number: u64,
    },
    /// Read the original Acquire, with a board-clock sample if it is absent.
    QueryAcquire {
        number: u64,
    },
    /// Read authorized mode configuration without taking a grant.
    QueryMode {
        binding: String,
        mode: String,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocomotionPredecessor {
    pub grant: u64,
    pub device_generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Transmission {
    NotSent,
    PartialOrUnknown,
    Sent,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Adoption {
    NotAdopted,
    Unknown,
    Adopted,
    AlreadySatisfied,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AxisOutcome {
    pub joint: String,
    pub axis: u8,
    pub transmission: Transmission,
    pub adoption: Adoption,
    pub observed: Option<BootTime>,
    pub evidence: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DeviceTransaction {
    pub generation: u64,
    pub request: u64,
}

/// An assembled, physically validated position range for single-joint control.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointLimit {
    pub joint: String,
    pub min_rad: f64,
    pub max_rad: f64,
}

/// Authorized joint controls and the current board-clock cutoff for a new grant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointControl {
    pub limits: Vec<JointLimit>,
    /// Pass through to Acquire unchanged. None means no grant time remains.
    pub grant_until: Option<BootTime>,
}

/// Which teaching operation the assembled mode actually accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TeachingMode {
    Capture,
    Playback,
}

/// The full joint scope and board-clock cutoff of a teaching mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeachingControl {
    pub kind: TeachingMode,
    pub resources: Vec<String>,
    /// Pass through to Acquire unchanged. None means no grant time remains.
    pub grant_until: Option<BootTime>,
}

/// The planned slot grid from the original board clock. Slot zero starts at
/// `started_at`; later slots are spaced by `period_ns`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkGrid {
    pub grant: u64,
    pub first: DeviceTransaction,
    pub slots: u32,
    pub started_at: BootTime,
    pub period_ns: u64,
}

/// How the original finite plan stopped scheduling ordinary device writes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MotionEnd {
    Completed,
    Cancelled,
    MissingSlot,
    Protected,
}

/// The authorized range and grant cutoff of one assembled gimbal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GimbalControl {
    pub resource: String,
    pub yaw_deg: [f32; 2],
    pub pitch_deg: [f32; 2],
    /// Configured range. Live support and binding are reported by GimbalFeedback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roll_deg: Option<[f32; 2]>,
    pub grant_until: Option<BootTime>,
}

/// Inclusive limits for the authorized Walk mode's three body-frame inputs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkControl {
    pub forward_m_per_s: [f64; 2],
    pub lateral_m_per_s: [f64; 2],
    pub yaw_rad_per_s: [f64; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ManualLocomotionPhase {
    AwaitingMotion,
    Walking,
    Transitioning,
    Supporting,
}

/// Actual device adoption of a manual motion command. Walk velocity is the actor
/// input used on the adopted cycle, or zero while a walk prepares its home pose.
/// Measured motion is reported by observers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManualMotionAdoption {
    pub number: u64,
    pub transaction: DeviceTransaction,
    pub adopted_at: BootTime,
    pub commanded_velocity: Option<BodyVelocity>,
}

/// First close boundary published by the interrupted transaction's scheduler.
/// A protected boundary can be the effective deadline. Physical handback is
/// measured separately by the device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManualMotionClosure {
    pub grant: u64,
    pub stopped_at: BootTime,
    pub reason: MotionEnd,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManualLocomotionStatus {
    pub grant: u64,
    pub device_generation: u64,
    pub mode: String,
    pub phase: ManualLocomotionPhase,
    /// Current same-generation powered source feedback. Admission samples it again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub powered_handoff_ready: Option<bool>,
    pub last_adoption: Option<ManualMotionAdoption>,
    pub observed_at: BootTime,
    pub authorized_until: BootTime,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Outcome {
    SimulationReset(SimulationResetReport),
    Pending,
    ManualLocomotionStatus(Box<ManualLocomotionStatus>),
    Denied(String),
    Conflict,
    NotFound,
    /// No Acquire with this number was recorded in the authenticated source.
    /// The board sampled its clock before checking the ledger.
    AcquireAbsent {
        observed_at: BootTime,
    },
    Granted {
        grant: u64,
        device_generation: u64,
        binding: String,
        resources: Vec<String>,
        mode: String,
        until: BootTime,
    },
    ManualLocomotionGranted {
        grant: u64,
        device_generation: u64,
        binding: String,
        resources: Vec<String>,
        mode: String,
    },
    /// The original writer lost authority through a verified powered transfer.
    ManualLocomotionTransferred {
        grant: u64,
        device_generation: u64,
        successor_grant: u64,
        successor_generation: u64,
    },
    ManualLocomotionRenewed {
        grant: u64,
        authorized_until: BootTime,
    },
    ManualMotionAdopted(ManualMotionAdoption),
    ManualMotionUnconfirmed {
        grant: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_adoption: Option<ManualMotionAdoption>,
    },
    ManualMotionInterrupted {
        first_adoption: Option<ManualMotionAdoption>,
        transaction: DeviceTransaction,
        axes: Vec<AxisOutcome>,
        evidence: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        closure: Option<ManualMotionClosure>,
    },
    ManualMotionEnded {
        first_adoption: Option<ManualMotionAdoption>,
        stopped_at: BootTime,
        reason: MotionEnd,
    },
    ManualTransitionFinished {
        first_adoption: ManualMotionAdoption,
        terminal_transaction: DeviceTransaction,
        completed_at: BootTime,
    },
    Scheduled {
        grant: u64,
        first: DeviceTransaction,
        slots: u32,
    },
    WalkPlanScheduled(WalkGrid),
    /// The grid was published but the provider cannot certify its closure.
    WalkPlanUnconfirmed(WalkGrid),
    WalkPlanFinished {
        grid: WalkGrid,
        adopted_slots: u32,
        /// The scheduler's close boundary on the same boot clock. Later
        /// measurements belong to the handoff or to a different activation.
        ended_at: BootTime,
        reason: MotionEnd,
    },
    /// The original slot range is durable and its publication result is unavailable.
    ReferenceUnconfirmed {
        grant: u64,
        first: DeviceTransaction,
        slots: u32,
    },
    /// The original historical slot has no sealed outcome.
    SlotUnconfirmed {
        transaction: DeviceTransaction,
    },
    /// Original per-axis transmission, adoption and evidence.
    Submitted {
        transaction: DeviceTransaction,
        axes: Vec<AxisOutcome>,
    },
    GimbalSubmitted {
        transaction: DeviceTransaction,
        transmission: Transmission,
        adoption: Adoption,
        observed: Option<BootTime>,
        evidence: String,
    },
    Closed {
        grant: u64,
        device_generation: Option<u64>,
        handed_back: bool,
        /// Confirmed simulation reset back to the configured initial pose.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        world_reset_verified: bool,
        evidence: String,
    },
    Mode {
        binding: String,
        mode: String,
        model_sha256: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        joint_control: Option<JointControl>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gimbal_control: Option<GimbalControl>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        walk_control: Option<WalkControl>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        teaching_control: Option<Box<TeachingControl>>,
    },
}

/// One frame from the separately authorized local observation endpoint.
/// Track sequence coverage from `Started` independently for each connection.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub enum Observation {
    Started {
        binding: String,
        started_at: BootTime,
        next_sequence: u64,
    },
    Feedback {
        sequence: u64,
        transaction: DeviceTransaction,
        started_at: BootTime,
        finished_at: BootTime,
        synchronized: bool,
        samples: Vec<(u8, Option<String>, JointObservation)>,
    },
    GimbalFeedback {
        sequence: u64,
        grant: u64,
        device_generation: u64,
        device_frame_sequence: u32,
        observed_at: BootTime,
        state: u8,
        active_axis: u8,
        calibrated_mask: u8,
        fault: u8,
        uptime_ms: u32,
        last_request_sequence: u32,
        estimate: Option<GimbalEstimate>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        body_joints_supported: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        body_joints: Option<GimbalBodyJoints>,
    },
    /// Latest body feedback from the source bound to this Body's policies.
    BodyFeedback {
        sequence: u64,
        binding: String,
        sample: Option<BodyFeedbackSample>,
    },
    /// Latest complete torque-off Body sample on an opted-in observation endpoint.
    /// `None` marks the view unavailable. A sample starts no earlier than this stream's
    /// `Started` timestamp and is valid only until `valid_until`.
    StandbyFeedback {
        sequence: u64,
        binding: String,
        sample: Option<StandbyFeedbackSample>,
    },
    /// Measured joint feedback from an authorized torque-off teaching grant.
    TeachingFeedback {
        sequence: u64,
        binding: String,
        grant: u64,
        sample_index: u64,
        started_at: BootTime,
        finished_at: BootTime,
        synchronized: bool,
        samples: Vec<(u8, Option<String>, JointObservation)>,
    },
    /// Capture coverage at the original grant's close boundary.
    TeachingEnded {
        sequence: u64,
        binding: String,
        grant: u64,
        ended_at: BootTime,
        required_samples: u64,
    },
    Receipt {
        sequence: u64,
        source: String,
        operation: Operation,
        reported_at: BootTime,
        outcome: Outcome,
    },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct StandbyFeedbackSample {
    pub started_at: BootTime,
    pub finished_at: BootTime,
    pub valid_until: BootTime,
    pub synchronized: bool,
    pub samples: Vec<(u8, Option<String>, JointObservation)>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyFeedbackSample {
    pub first_observed_at: BootTime,
    pub last_observed_at: BootTime,
    pub valid_until: BootTime,
    pub angular_velocity_rad_per_s: [f64; 3],
    pub projected_gravity: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation_wxyz: Option<[f64; 4]>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct GimbalEstimate {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub yaw_rate_deg_per_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_reference: Option<GimbalPitchReference>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum GimbalPitchReference {
    CalibrationAlignment,
    CommandCenter,
}

/// Same-frame body-relative Roll measurement and the actual device setpoints.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct GimbalBodyJoints {
    pub roll_deg: f32,
    pub roll_rate_deg_per_s: f32,
    pub yaw_target_deg: f32,
    pub pitch_target_deg: f32,
    pub roll_target_deg: f32,
    pub valid_until: BootTime,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub enum JointObservation {
    Measured {
        first_observed_at: BootTime,
        last_observed_at: BootTime,
        position_rad: Option<f64>,
        velocity_rad_per_s: Option<f64>,
        torque_enabled: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        torque_verified_at: Option<BootTime>,
        alarm: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        current_a: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        voltage_v: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        temperature_c: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status_flags: Option<u32>,
    },
    Fault {
        kind: String,
        detail: String,
    },
}
