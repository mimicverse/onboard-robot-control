// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Off-RT command normalization and preparation layer.
//!
//! Performs request classification, fence normalization, `ResourceMask::BODY` & physical limit
//! checks, policy lookup, `SkillInput` canonicalization, `PolicyState` construction, and
//! `PlaybackTrajectory` validation off-RT so the 50 Hz RT thread executes zero allocations/drops.

mod reply;

pub use reply::{RtCommandReply, RtRetiredResources};

use crate::{
    config::check_joint_targets_within_limits,
    playback::{PlaybackReleaseBinding, PlaybackTrajectory},
};
use onboard_hardware_sdk::{
    hal_rt::{GimbalCmdKind, MAX_GIMBAL_AXES},
    hex::parse_hex_32,
};
use onboard_robot_control_sdk::{
    ControlErrorCode, ControlRequest, ExitAction, GimbalCommandKind, MAX_BODY_JOINTS,
    MAX_SKILL_CHANNELS, ManualTarget, PlaybackWaypoint, PolicyLaunchSpec, PolicyState,
    ResourceMask, SkillInput, StartIntent, ValidatedSkillChannels,
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// Immutable off-RT metadata entry for one preloaded policy (constructed strictly off-RT at
/// startup and never accessed on the 50 Hz RT thread).
#[derive(Clone)]
pub struct PolicyPrepEntry {
    pub policy_id: String,
    pub policy_idx: usize,
    pub sorted_channels: ValidatedSkillChannels,
    pub state_factory: Option<Arc<dyn Fn() -> Box<dyn PolicyState> + Send + Sync>>,
}

/// Off-RT policy catalog mirror used by `control_server` / `rt_bridge` to validate and prepare
/// `StartPolicy` and `UpdatePolicyInput` commands before handing them to the RT thread.
#[derive(Clone, Default)]
pub struct PolicyPrepTable {
    entries: Vec<PolicyPrepEntry>,
    period_ns: u64,
    topology_body_mask: u32,
    body_limits_rad: [[f32; 2]; MAX_BODY_JOINTS],
}

impl PolicyPrepTable {
    pub fn new(
        entries: Vec<PolicyPrepEntry>,
        period_ns: u64,
        topology_body_mask: u32,
        body_limits_rad: [[f32; 2]; MAX_BODY_JOINTS],
    ) -> Self {
        Self {
            entries,
            period_ns: period_ns.max(1),
            topology_body_mask,
            body_limits_rad,
        }
    }

    pub fn policy_id(&self, idx: usize) -> Option<&str> {
        self.entries.get(idx).map(|e| e.policy_id.as_str())
    }

    pub fn get(&self, idx: usize) -> Option<&PolicyPrepEntry> {
        self.entries.get(idx)
    }

    pub fn find_by_id(&self, policy_id: &str) -> Option<&PolicyPrepEntry> {
        self.entries.iter().find(|e| e.policy_id == policy_id)
    }

    pub fn period_ns(&self) -> u64 {
        self.period_ns
    }

    pub const fn topology_body_mask(&self) -> u32 {
        self.topology_body_mask
    }

    pub const fn body_limits_rad(&self) -> &[[f32; 2]; MAX_BODY_JOINTS] {
        &self.body_limits_rad
    }
}

/// Fixed-size `Copy` pre-validated policy input update handed to the 50 Hz RT thread.
#[derive(Clone, Copy, Debug)]
pub struct PreparedPolicyInput {
    pub expected_boot_id: u128,
    pub generation: u64,
    pub sequence: u64,
    pub policy_idx: usize,
    pub channel_count: u8,
    pub value_ticks: [i64; MAX_SKILL_CHANNELS],
}

/// Pre-validated, pre-allocated policy launch payload handed to the 50 Hz RT thread.
pub struct PreparedPolicyStart {
    pub policy_idx: usize,
    pub entry_digest: [u8; 32],
    pub initial_input: SkillInput,
    pub deadman_ttl_ns: u64,
    pub arm_safety_reflex: bool,
    pub policy_state: Option<Box<dyn PolicyState>>,
}

/// Read-only control queries served strictly off-RT without touching the RT mailbox.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlQuery {
    GetSnapshot,
    GetPlatformInfo,
}

/// Non-`Stop` gimbal command carried by [`OrdinaryWriteCommand::GimbalControl`].
///
/// `GimbalCommandKind::Stop` is partitioned at ingress into [`PreparedRtAction::GimbalStop`],
/// structurally eliminating unreachable `Stop` branches on the 50 Hz RT thread.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActiveGimbalCmd {
    Home,
    Calibrate,
    Move,
}

impl ActiveGimbalCmd {
    pub const fn to_hal_cmd(self) -> GimbalCmdKind {
        match self {
            Self::Home => GimbalCmdKind::Home,
            Self::Calibrate => GimbalCmdKind::Calibrate,
            Self::Move => GimbalCmdKind::Move,
        }
    }
}

/// Fixed-size `Copy` pre-validated non-`Stop` gimbal command handed to the 50 Hz RT thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedGimbalControl {
    pub expected_boot_id: u128,
    pub expected_gimbal_generation: u64,
    pub sequence: u64,
    pub cmd: ActiveGimbalCmd,
    pub target_rad: [f32; MAX_GIMBAL_AXES],
}

/// Fencable ordinary mutating writes subject unconditionally to RT `authority_epoch` fencing.
/// Non-fencable queries, E-Stop, takeovers, and fence-exempt gimbal `Stop` are
/// structurally excluded from this type.
pub enum OrdinaryWriteCommand {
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
        start: PreparedPolicyStart,
    },
    UpdatePolicyInput(PreparedPolicyInput),
    InstallPlayback {
        trajectory: Arc<PlaybackTrajectory>,
    },
    StartPlayback {
        intent: StartIntent,
        handle_id: u64,
        expected_trajectory_digest: [u8; 32],
    },
    /// Non-`Stop` gimbal command (`Home` / `Calibrate` / `Move`).
    GimbalControl(PreparedGimbalControl),
    Stop {
        expected_generation: Option<u64>,
    },
    Release {
        expected_generation: Option<u64>,
    },
}

/// Pre-validated, pre-allocated RT action consumed directly by the 50 Hz RT thread.
///
/// Cleanly separates authority takeovers, fence-exempt gimbal `Stop`, and fencable ordinary writes
/// by type so RT requires zero fence-exemption blacklists.
#[allow(clippy::large_enum_variant)]
pub enum PreparedRtAction {
    TakeAuthority {
        expected_boot_id: u128,
    },
    TakeAuthorityAndExit {
        expected_boot_id: u128,
        action: ExitAction,
        expected_generation: Option<u64>,
    },
    GimbalStop {
        expected_gimbal_generation: u64,
    },
    FencedWrite {
        expected_authority_epoch: u64,
        write: OrdinaryWriteCommand,
    },
}

/// Inline single-flight command payload deposited into the RT mailbox (ZERO outer `Box`,
/// guaranteeing `(0, 0, 0)` heap allocations/deallocations when RT moves [`PreparedRtAction`] out).
#[allow(clippy::large_enum_variant)]
pub enum BridgeSlotCmd {
    Prepared(PreparedRtAction),
    EmergencyStop { trip_id: u64, reason_code: u16 },
    ClearEStop { expected_estop_epoch: u64 },
}

/// Complete ingress-normalized control request partitioned once off-RT.
#[allow(clippy::large_enum_variant)]
pub enum NormalizedControlRequest {
    Query(ControlQuery),
    Slot(BridgeSlotCmd),
}

/// Off-RT validation failure before any command is ever submitted to the RT thread.
#[derive(Clone, Debug)]
pub struct CommandPrepError {
    pub code: ControlErrorCode,
    pub message: String,
}

impl CommandPrepError {
    fn new(code: ControlErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

fn require_body_scope(intent: &StartIntent) -> Result<(), CommandPrepError> {
    if !intent.scope.contains(ResourceMask::BODY) {
        return Err(CommandPrepError::new(
            ControlErrorCode::InvalidRequest,
            "body start requires body resource scope",
        ));
    }
    Ok(())
}

fn validate_manual_target(
    target: &ManualTarget,
    topology_body_mask: u32,
    body_limits_rad: &[[f32; 2]; MAX_BODY_JOINTS],
) -> Result<(), CommandPrepError> {
    target
        .validate()
        .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?;
    if (target.joint_mask & !topology_body_mask) != 0 {
        return Err(CommandPrepError::new(
            ControlErrorCode::InvalidRequest,
            "manual target joint mask exceeds configured body joints",
        ));
    }
    check_joint_targets_within_limits(target.joint_mask, &target.target_rad, body_limits_rad)
        .map_err(|msg| CommandPrepError::new(ControlErrorCode::OutOfLimits, msg))?;
    Ok(())
}

/// Normalizes, classifies, validates, and pre-allocates ANY wire [`ControlRequest`] strictly
/// off the 50 Hz RT thread.
pub fn normalize_control_request_off_rt(
    request: ControlRequest,
    policy_table: &PolicyPrepTable,
    active_policy_idx: Option<u32>,
    next_playback_handle_id: &AtomicU64,
) -> Result<NormalizedControlRequest, CommandPrepError> {
    match request {
        ControlRequest::GetSnapshot => {
            Ok(NormalizedControlRequest::Query(ControlQuery::GetSnapshot))
        }
        ControlRequest::GetPlatformInfo => Ok(NormalizedControlRequest::Query(
            ControlQuery::GetPlatformInfo,
        )),
        ControlRequest::EmergencyStop {
            trip_id,
            reason_code,
        } => Ok(NormalizedControlRequest::Slot(
            BridgeSlotCmd::EmergencyStop {
                trip_id,
                reason_code,
            },
        )),
        ControlRequest::ClearEStop {
            expected_estop_epoch,
        } => Ok(NormalizedControlRequest::Slot(BridgeSlotCmd::ClearEStop {
            expected_estop_epoch,
        })),
        other => prepare_control_request_off_rt(
            other,
            policy_table,
            active_policy_idx,
            next_playback_handle_id,
        )
        .map(BridgeSlotCmd::Prepared)
        .map(NormalizedControlRequest::Slot),
    }
}

/// Validates, normalizes, and pre-allocates one RT-bound [`ControlRequest`] strictly off the
/// 50 Hz RT thread.
pub fn prepare_control_request_off_rt(
    request: ControlRequest,
    policy_table: &PolicyPrepTable,
    active_policy_idx: Option<u32>,
    next_playback_handle_id: &AtomicU64,
) -> Result<PreparedRtAction, CommandPrepError> {
    let (expected_authority_epoch, inner) = match request {
        ControlRequest::Fenced {
            expected_authority_epoch,
            request,
        } => {
            if expected_authority_epoch == 0 {
                return Err(CommandPrepError::new(
                    ControlErrorCode::InvalidRequest,
                    "fenced request requires a non-zero authority epoch",
                ));
            }
            if matches!(
                *request,
                ControlRequest::Fenced { .. }
                    | ControlRequest::TakeAuthority { .. }
                    | ControlRequest::TakeAuthorityAndExit { .. }
                    | ControlRequest::EmergencyStop { .. }
                    | ControlRequest::ClearEStop { .. }
                    | ControlRequest::GetSnapshot
                    | ControlRequest::GetPlatformInfo
            ) {
                return Err(CommandPrepError::new(
                    ControlErrorCode::InvalidRequest,
                    "fenced wrapper may only wrap an ordinary control command",
                ));
            }
            (expected_authority_epoch, *request)
        }
        ControlRequest::TakeAuthority { expected_boot_id } => {
            return Ok(PreparedRtAction::TakeAuthority { expected_boot_id });
        }
        ControlRequest::TakeAuthorityAndExit {
            expected_boot_id,
            action,
            expected_generation,
        } => {
            return Ok(PreparedRtAction::TakeAuthorityAndExit {
                expected_boot_id,
                action,
                expected_generation,
            });
        }
        ControlRequest::GimbalControl(spec) if spec.cmd == GimbalCommandKind::Stop => {
            spec.validate()
                .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?;
            return Ok(PreparedRtAction::GimbalStop {
                expected_gimbal_generation: spec.expected_gimbal_generation,
            });
        }
        ControlRequest::GetSnapshot
        | ControlRequest::GetPlatformInfo
        | ControlRequest::EmergencyStop { .. }
        | ControlRequest::ClearEStop { .. } => {
            return Err(CommandPrepError::new(
                ControlErrorCode::InternalError,
                "request misrouted to ordinary write path",
            ));
        }
        _ => {
            return Err(CommandPrepError::new(
                ControlErrorCode::AuthorityEpochMismatch,
                "command must be fenced with the current authority epoch",
            ));
        }
    };

    if let ControlRequest::GimbalControl(spec) = inner {
        spec.validate()
            .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?;
        let cmd = match spec.cmd {
            GimbalCommandKind::Stop => {
                // Gimbal Stop is safety-exempt from authority_epoch fencing whether sent bare or Fenced.
                return Ok(PreparedRtAction::GimbalStop {
                    expected_gimbal_generation: spec.expected_gimbal_generation,
                });
            }
            GimbalCommandKind::Home => ActiveGimbalCmd::Home,
            GimbalCommandKind::Calibrate => ActiveGimbalCmd::Calibrate,
            GimbalCommandKind::Move => ActiveGimbalCmd::Move,
        };
        return Ok(PreparedRtAction::FencedWrite {
            expected_authority_epoch,
            write: OrdinaryWriteCommand::GimbalControl(PreparedGimbalControl {
                expected_boot_id: spec.expected_boot_id,
                expected_gimbal_generation: spec.expected_gimbal_generation,
                sequence: spec.sequence,
                cmd,
                target_rad: spec.target_rad,
            }),
        });
    }

    let write = match inner {
        ControlRequest::StartManual { intent, target } => {
            require_body_scope(&intent)?;
            validate_manual_target(
                &target,
                policy_table.topology_body_mask(),
                policy_table.body_limits_rad(),
            )?;
            OrdinaryWriteCommand::StartManual { intent, target }
        }
        ControlRequest::UpdateManual {
            expected_boot_id,
            generation,
            sequence,
            target,
        } => {
            if expected_boot_id == 0 {
                return Err(CommandPrepError::new(
                    ControlErrorCode::StaleGeneration,
                    "manual update requires a non-zero boot id",
                ));
            }
            validate_manual_target(
                &target,
                policy_table.topology_body_mask(),
                policy_table.body_limits_rad(),
            )?;
            OrdinaryWriteCommand::UpdateManual {
                expected_boot_id,
                generation,
                sequence,
                target,
            }
        }
        ControlRequest::StartPolicy { intent, spec } => {
            require_body_scope(&intent)?;
            prepare_start_policy_off_rt(intent, spec, policy_table)?
        }
        ControlRequest::UpdatePolicyInput {
            expected_boot_id,
            generation,
            sequence,
            input,
        } => prepare_update_policy_input_off_rt(
            expected_boot_id,
            generation,
            sequence,
            input,
            policy_table,
            active_policy_idx,
        )?,
        ControlRequest::PreparePlayback {
            platform_digest,
            approval_digest,
            catalog_generation,
            waypoints,
            kp_scale,
            kd_scale,
        } => prepare_playback_off_rt(
            PlaybackReleaseBinding {
                platform_digest,
                approval_digest,
                catalog_generation,
            },
            waypoints,
            kp_scale,
            kd_scale,
            policy_table.topology_body_mask(),
            policy_table.body_limits_rad(),
            next_playback_handle_id,
        )?,
        ControlRequest::StartPlayback {
            intent,
            handle_id,
            expected_trajectory_digest,
        } => {
            require_body_scope(&intent)?;
            let expected_trajectory_digest =
                parse_hex_32(&expected_trajectory_digest).map_err(|_| {
                    CommandPrepError::new(
                        ControlErrorCode::InvalidRequest,
                        "playback start requires 64-char lowercase hex expected_trajectory_digest",
                    )
                })?;
            OrdinaryWriteCommand::StartPlayback {
                intent,
                handle_id,
                expected_trajectory_digest,
            }
        }
        ControlRequest::Stop {
            expected_generation,
        } => OrdinaryWriteCommand::Stop {
            expected_generation,
        },
        ControlRequest::Release {
            expected_generation,
        } => OrdinaryWriteCommand::Release {
            expected_generation,
        },
        ControlRequest::GetSnapshot
        | ControlRequest::GetPlatformInfo
        | ControlRequest::EmergencyStop { .. }
        | ControlRequest::ClearEStop { .. }
        | ControlRequest::TakeAuthority { .. }
        | ControlRequest::TakeAuthorityAndExit { .. }
        | ControlRequest::GimbalControl(_)
        | ControlRequest::Fenced { .. } => {
            return Err(CommandPrepError::new(
                ControlErrorCode::InternalError,
                "request misrouted to ordinary write path",
            ));
        }
    };
    Ok(PreparedRtAction::FencedWrite {
        expected_authority_epoch,
        write,
    })
}

fn prepare_start_policy_off_rt(
    intent: StartIntent,
    spec: PolicyLaunchSpec,
    policy_table: &PolicyPrepTable,
) -> Result<OrdinaryWriteCommand, CommandPrepError> {
    if spec.entry_digest == [0u8; 32] {
        return Err(CommandPrepError::new(
            ControlErrorCode::InvalidRequest,
            "policy start requires a non-zero entry digest",
        ));
    }
    let Some(entry) = policy_table.find_by_id(&spec.policy_id) else {
        return Err(CommandPrepError::new(
            ControlErrorCode::PolicyNotFound,
            format!("unknown policy '{}'", spec.policy_id),
        ));
    };
    let initial_input = match spec.initial_input {
        Some(inp) => entry
            .sorted_channels
            .validate_input(inp)
            .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?,
        None => entry
            .sorted_channels
            .default_input()
            .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?,
    };
    let policy_state = entry.state_factory.as_ref().map(|factory| factory());
    let deadman_ttl_ns = match spec.deadman_ttl_ms {
        None => 0,
        Some(0) => {
            return Err(CommandPrepError::new(
                ControlErrorCode::InvalidRequest,
                "deadman timeout must be positive when set",
            ));
        }
        Some(ms) => u64::from(ms).saturating_mul(1_000_000),
    };
    Ok(OrdinaryWriteCommand::StartPolicy {
        intent,
        start: PreparedPolicyStart {
            policy_idx: entry.policy_idx,
            entry_digest: spec.entry_digest,
            initial_input,
            deadman_ttl_ns,
            arm_safety_reflex: spec.arm_safety_reflex,
            policy_state,
        },
    })
}

fn prepare_update_policy_input_off_rt(
    expected_boot_id: u128,
    generation: u64,
    sequence: u64,
    input: SkillInput,
    policy_table: &PolicyPrepTable,
    active_policy_idx: Option<u32>,
) -> Result<OrdinaryWriteCommand, CommandPrepError> {
    if expected_boot_id == 0 {
        return Err(CommandPrepError::new(
            ControlErrorCode::StaleGeneration,
            "policy input update requires a non-zero boot id",
        ));
    }
    let Some(p_idx) = active_policy_idx.map(|i| i as usize) else {
        return Err(CommandPrepError::new(
            ControlErrorCode::StaleGeneration,
            "policy input update requires active policy mode",
        ));
    };
    let Some(entry) = policy_table.get(p_idx) else {
        return Err(CommandPrepError::new(
            ControlErrorCode::PolicyNotFound,
            "no active policy",
        ));
    };
    let canonical = entry
        .sorted_channels
        .validate_input(input)
        .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?;
    let mut value_ticks = [0i64; MAX_SKILL_CHANNELS];
    for (dst, ch) in value_ticks.iter_mut().zip(&canonical.channels) {
        *dst = ch.value_ticks;
    }
    Ok(OrdinaryWriteCommand::UpdatePolicyInput(
        PreparedPolicyInput {
            expected_boot_id,
            generation,
            sequence,
            policy_idx: p_idx,
            channel_count: canonical.channels.len() as u8,
            value_ticks,
        },
    ))
}

fn prepare_playback_off_rt(
    release: PlaybackReleaseBinding,
    waypoints: Vec<PlaybackWaypoint>,
    kp_scale: Option<f32>,
    kd_scale: Option<f32>,
    allowed_body_mask: u32,
    body_limits_rad: &[[f32; 2]; MAX_BODY_JOINTS],
    next_playback_handle_id: &AtomicU64,
) -> Result<OrdinaryWriteCommand, CommandPrepError> {
    if release.platform_digest == [0u8; 32] {
        return Err(CommandPrepError::new(
            ControlErrorCode::ReleaseMismatch,
            "playback preparation requires a non-zero platform digest",
        ));
    }
    let handle_id = next_playback_handle_id.fetch_add(1, Ordering::Relaxed);
    let trajectory = PlaybackTrajectory::prepare_off_rt(
        handle_id,
        release,
        waypoints,
        allowed_body_mask,
        kp_scale,
        kd_scale,
    )
    .map_err(|msg| CommandPrepError::new(ControlErrorCode::InvalidRequest, msg))?;
    for wp in trajectory.waypoints.iter() {
        check_joint_targets_within_limits(wp.joint_mask, &wp.positions_rad, body_limits_rad)
            .map_err(|msg| CommandPrepError::new(ControlErrorCode::OutOfLimits, msg))?;
    }
    Ok(OrdinaryWriteCommand::InstallPlayback { trajectory })
}
