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

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deadline {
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
    pub until: Deadline,
}

/// Commands accepted by the separate local management endpoint.
#[derive(Debug, Deserialize, Serialize)]
pub enum Management {
    Status,
    Drain,
    RevokeObservation { endpoint: std::path::PathBuf },
}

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

impl Deadline {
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

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Kind {
    Acquire,
    Submit,
    Release,
    /// Query a zero-based slot of the original reference submission.
    Slot(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub kind: Kind,
    pub number: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    pub joint: String,
    pub rad: f64,
}

/// One sample of a teaching trajectory, timed from the start of the recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointWaypoint {
    pub elapsed_ns: u64,
    pub positions: Vec<Position>,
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

/// Board-authorized commands for the assembled G474 calibration.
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Command {
    HoldAndEnable,
    Gimbal(GimbalCommand),
    Positions(Vec<Position>),
    /// Ordered target for the policy instance activated by this grant.
    Reference {
        sequence: u64,
        slots: std::num::NonZeroU32,
        positions: Vec<Position>,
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
    /// provider may return to its stand after confirmed handback.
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
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Request {
    Acquire {
        number: u64,
        binding: String,
        mode: String,
        resources: Vec<String>,
        until: Deadline,
    },
    /// Open one manual locomotion writer on the authenticated owner connection.
    /// Supply exactly one selected mode. The deadline bounds opening the writer.
    AcquireManualLocomotion {
        number: u64,
        binding: String,
        modes: Vec<String>,
        resources: Vec<String>,
        until: Deadline,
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
        until: Deadline,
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
        until: Deadline,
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
    pub observed: Option<Deadline>,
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
    pub grant_until: Option<Deadline>,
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
    pub grant_until: Option<Deadline>,
}

/// The planned slot grid from the original board clock. Slot zero starts at
/// `started_at`; later slots are spaced by `period_ns`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkGrid {
    pub grant: u64,
    pub first: DeviceTransaction,
    pub slots: u32,
    pub started_at: Deadline,
    pub period_ns: u64,
}

/// How the original finite plan stopped scheduling ordinary device writes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum WalkEnd {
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
    pub grant_until: Option<Deadline>,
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
    pub adopted_at: Deadline,
    pub commanded_velocity: Option<BodyVelocity>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManualLocomotionStatus {
    pub grant: u64,
    pub device_generation: u64,
    pub mode: String,
    pub phase: ManualLocomotionPhase,
    pub last_adoption: Option<ManualMotionAdoption>,
    pub observed_at: Deadline,
    pub authorized_until: Deadline,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Outcome {
    Pending,
    ManualLocomotionStatus(Box<ManualLocomotionStatus>),
    Denied(String),
    Conflict,
    NotFound,
    /// No Acquire with this number was recorded in the authenticated source.
    /// The board sampled its clock before checking the ledger.
    AcquireAbsent {
        observed_at: Deadline,
    },
    Granted {
        grant: u64,
        device_generation: u64,
        binding: String,
        resources: Vec<String>,
        mode: String,
        until: Deadline,
    },
    ManualLocomotionGranted {
        grant: u64,
        device_generation: u64,
        binding: String,
        resources: Vec<String>,
        mode: String,
    },
    ManualLocomotionRenewed {
        grant: u64,
        authorized_until: Deadline,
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
    },
    ManualMotionEnded {
        first_adoption: Option<ManualMotionAdoption>,
        stopped_at: Deadline,
        reason: WalkEnd,
    },
    ManualTransitionFinished {
        first_adoption: ManualMotionAdoption,
        terminal_transaction: DeviceTransaction,
        completed_at: Deadline,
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
        ended_at: Deadline,
        reason: WalkEnd,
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
        observed: Option<Deadline>,
        evidence: String,
    },
    Closed {
        grant: u64,
        device_generation: Option<u64>,
        handed_back: bool,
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
        started_at: Deadline,
        next_sequence: u64,
    },
    Feedback {
        sequence: u64,
        transaction: DeviceTransaction,
        started_at: Deadline,
        finished_at: Deadline,
        synchronized: bool,
        samples: Vec<(u8, Option<String>, JointObservation)>,
    },
    GimbalFeedback {
        sequence: u64,
        grant: u64,
        device_generation: u64,
        device_frame_sequence: u32,
        observed_at: Deadline,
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
    /// Latest body feedback from the source bound to this Fleet's policies.
    BodyFeedback {
        sequence: u64,
        binding: String,
        sample: Option<BodyFeedbackSample>,
    },
    /// Measured joint feedback from an authorized torque-off teaching grant.
    TeachingFeedback {
        sequence: u64,
        binding: String,
        grant: u64,
        sample_index: u64,
        started_at: Deadline,
        finished_at: Deadline,
        synchronized: bool,
        samples: Vec<(u8, Option<String>, JointObservation)>,
    },
    /// Capture coverage at the original grant's close boundary.
    TeachingEnded {
        sequence: u64,
        binding: String,
        grant: u64,
        ended_at: Deadline,
        required_samples: u64,
    },
    Receipt {
        sequence: u64,
        source: String,
        operation: Operation,
        reported_at: Deadline,
        outcome: Outcome,
    },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyFeedbackSample {
    pub first_observed_at: Deadline,
    pub last_observed_at: Deadline,
    pub valid_until: Deadline,
    pub angular_velocity_rad_per_s: [f64; 3],
    pub projected_gravity: [f64; 3],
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
    pub valid_until: Deadline,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub enum JointObservation {
    Measured {
        first_observed_at: Deadline,
        last_observed_at: Deadline,
        position_rad: Option<f64>,
        velocity_rad_per_s: Option<f64>,
        torque_enabled: bool,
        alarm: bool,
    },
    Fault {
        kind: String,
        detail: String,
    },
}
