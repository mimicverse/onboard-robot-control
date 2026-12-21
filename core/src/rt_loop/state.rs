// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation internal RT state primitives for [`super::RobotKernel`].
//!
//! Pure leaf submodule with zero imports from `super` to keep the crate module graph strictly
//! acyclic. Owns the single active body executor ([`BodyExecutor`]),
//! the exact algebraic gimbal lifecycle ([`GimbalOperation`]), and deferred
//! off-RT heap retirement ([`DeferredRetiredResources`]).

use crate::{command_prep::RtRetiredResources, playback::PlaybackTrajectory};
use onboard_hardware_sdk::hal_rt::{
    EmergencyTrip, GimbalCmdKind, MAX_BODY_JOINTS, MAX_GIMBAL_AXES,
};
use onboard_robot_control_policy::ProtectingEpisode;
use onboard_robot_control_sdk::{
    MAX_SKILL_CHANNELS, ManualTarget, MotionMode, MotionPhase, PolicyState, SkillInput,
};
use std::sync::Arc;

/// Active lifecycle phase for stoppable non-policy body executors (`Manual`, `Playback`),
/// where `MotionPhase::Completed` is structurally unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StoppablePhase {
    Active,
    Stopping,
    HoldSettled,
}

impl StoppablePhase {
    pub(super) const fn to_motion_phase(self) -> MotionPhase {
        match self {
            Self::Active => MotionPhase::Active,
            Self::Stopping => MotionPhase::Stopping,
            Self::HoldSettled => MotionPhase::HoldSettled,
        }
    }
}

/// Active lifecycle phase for [`ActivePolicyBody`] (`Active`, `Stopping`, `HoldSettled`, or
/// finite endpoint-hold `Completed`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PolicyPhase {
    Active,
    Stopping,
    HoldSettled,
    Completed,
}

impl PolicyPhase {
    pub(super) const fn to_motion_phase(self) -> MotionPhase {
        match self {
            Self::Active => MotionPhase::Active,
            Self::Stopping => MotionPhase::Stopping,
            Self::HoldSettled => MotionPhase::HoldSettled,
            Self::Completed => MotionPhase::Completed,
        }
    }
}

/// Active manual joint-target execution state.
pub(super) struct ActiveManualBody {
    pub target: ManualTarget,
    pub phase: StoppablePhase,
}

/// Active playback execution owning a non-evictable trajectory reference and its own
/// `t=0`-initialized target buffer.
pub(super) struct ActivePlaybackBody {
    pub trajectory: Arc<PlaybackTrajectory>,
    pub start_ns: u64,
    pub target_rad: [f32; MAX_BODY_JOINTS],
    pub phase: StoppablePhase,
}

/// Active policy execution state (`ChannelDriven`, `TimedProgram`, or upright `SafetyReflex`).
pub(super) struct ActivePolicyBody {
    pub policy_idx: usize,
    pub active_mask: u32,
    pub state: Option<Box<dyn PolicyState>>,
    pub start_ns: u64,
    pub step_seq: u64,
    pub skill_input: SkillInput,
    pub rate_decel_budget_num: [u128; MAX_SKILL_CHANNELS],
    pub safety_reflex_enabled: bool,
    pub deadman_ttl_ns: u64,
    pub last_control_activity_ns: u64,
    pub phase: PolicyPhase,
}

/// Single authoritative owner of body motion and fall-reflex protection.
///
/// `MotionMode`, `MotionPhase`, `is_fall_reflex_active()`, snapshot `reflex_active`,
/// `active_policy_idx`, and completed handoff source eligibility all derive directly from this
/// single enum. Active fall-reflex protection stores [`ProtectingEpisode`] inline as the sole
/// protection state token so body/reflex split-brain is structurally unrepresentable.
#[allow(clippy::large_enum_variant)]
pub(super) enum BodyExecutor {
    Standby,
    Manual(ActiveManualBody),
    Playback(ActivePlaybackBody),
    Policy(ActivePolicyBody),
    Protecting(ProtectingEpisode),
}

impl BodyExecutor {
    pub(super) const fn mode(&self) -> MotionMode {
        match self {
            Self::Standby => MotionMode::Standby,
            Self::Manual(_) => MotionMode::Manual,
            Self::Playback(_) => MotionMode::Playback,
            Self::Policy(_) | Self::Protecting(_) => MotionMode::Policy,
        }
    }

    pub(super) const fn phase(&self) -> MotionPhase {
        match self {
            Self::Standby => MotionPhase::Idle,
            Self::Manual(m) => m.phase.to_motion_phase(),
            Self::Playback(pb) => pb.phase.to_motion_phase(),
            Self::Policy(p) => p.phase.to_motion_phase(),
            Self::Protecting(_) => MotionPhase::Active,
        }
    }

    pub(super) const fn is_standby(&self) -> bool {
        matches!(self, Self::Standby)
    }

    pub(super) const fn is_protecting(&self) -> bool {
        matches!(self, Self::Protecting(_))
    }

    /// Returns the policy slot index ONLY when a finite policy is currently holding settled
    /// completion (`MotionPhase::Completed`), used for source-bound `handoff_poses` admission.
    /// Automatically clears whenever the robot leaves settled completion.
    pub(super) const fn completed_policy_idx(&self) -> Option<usize> {
        match self {
            Self::Policy(p) if matches!(p.phase, PolicyPhase::Completed) => Some(p.policy_idx),
            _ => None,
        }
    }

    pub(super) const fn safety_reflex_allowed(&self) -> bool {
        match self {
            Self::Protecting(_) => true,
            Self::Policy(p) => p.safety_reflex_enabled,
            Self::Standby | Self::Manual(_) | Self::Playback(_) => false,
        }
    }

    pub(super) const fn is_deadman_expired_rt(&self, now_ns: u64) -> bool {
        match self {
            Self::Policy(p) => {
                p.deadman_ttl_ns != 0
                    && matches!(p.phase, PolicyPhase::Active)
                    && now_ns.saturating_sub(p.last_control_activity_ns) >= p.deadman_ttl_ns
            }
            Self::Standby | Self::Manual(_) | Self::Playback(_) | Self::Protecting(_) => false,
        }
    }
}

/// RT-side staging slots holding heap-owning resources retired inside `tick_rt` until the next
/// IPC reply carries them off-RT via [`RtRetiredResources`], guaranteeing `(0, 0, 0)` RT drops.
#[derive(Default)]
pub(super) struct DeferredRetiredResources {
    pending: RtRetiredResources,
}

impl DeferredRetiredResources {
    /// Moves any heap-owning payload from a displaced [`BodyExecutor`] into deferred slots
    /// without invoking `Drop` on the RT thread.
    pub(super) fn stash_body(&mut self, body: BodyExecutor) {
        match body {
            BodyExecutor::Policy(p) => {
                self.pending.push_policy_state(p.state);
                if !p.skill_input.channels.is_empty() || p.skill_input.channels.capacity() > 0 {
                    self.pending.push_skill_input(Some(p.skill_input));
                }
            }
            BodyExecutor::Playback(pb) => {
                self.pending.push_playback(Some(pb.trajectory));
            }
            BodyExecutor::Standby | BodyExecutor::Manual(_) | BodyExecutor::Protecting(_) => {}
        }
    }

    /// Re-stashes retired payloads (e.g. when `reply_slot.try_lock()` contends) without invoking
    /// `Drop` on the RT thread.
    pub(super) fn stash_retired(&mut self, mut retired: RtRetiredResources) {
        retired.drain_into(&mut self.pending);
    }

    /// Drains all deferred retired resources into `out` so they drop off the RT thread.
    pub(super) fn drain_into(&mut self, out: &mut RtRetiredResources) {
        self.pending.drain_into(out);
    }
}

/// One-shot gimbal operation kind (`Home` or `Calibrate`) that transmits one command frame and
/// then streams 50 Hz `KeepAlive` until HAL acknowledges completion or rejection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GimbalOneShotKind {
    Home,
    Calibrate,
}

impl GimbalOneShotKind {
    pub(super) const fn to_hal_cmd(self) -> GimbalCmdKind {
        match self {
            Self::Home => GimbalCmdKind::Home,
            Self::Calibrate => GimbalCmdKind::Calibrate,
        }
    }
}

/// Physical de-energization readback watch triggered whenever the expected active body mask shrinks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum MaskShrinkWatch {
    #[default]
    Idle,
    PendingSend,
    AwaitingHalReadback {
        shrink_slot: u64,
    },
}

/// Exact algebraic gimbal operational & stop lifecycle:
/// - `Idle`: no active gimbal command and no unconfirmed stop.
/// - `Moving`: streaming 50 Hz `Move` targets.
/// - `KeepingAlive`: streaming 50 Hz `KeepAlive` after `Home` or running `Calibrate`.
/// - `OneShotPendingSend`: `Home`/`Calibrate` admitted and awaiting initial HAL tx.
/// - `OneShotAwaitingAck`: one-shot sent at `sent_slot`; streaming `KeepAlive` while awaiting HAL outcome.
/// - `StopPendingSend`: stop accepted/latched; guaranteed fail-closed `Stop` frame pending HAL tx.
/// - `StopAwaitingHalConfirm`: `Stop` frame sent at `sent_slot`; awaiting physical HAL confirmation
///   (`device.gimbal.is_stopped() && device.gimbal.stop_confirmed`). Both ordinary commands AND
///   fall-reflex gimbal `Move` overrides are suppressed until confirmed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum GimbalOperation {
    Idle,
    Moving {
        target_rad: [f32; MAX_GIMBAL_AXES],
        lease_generation: u64,
    },
    KeepingAlive {
        lease_generation: u64,
    },
    OneShotPendingSend {
        kind: GimbalOneShotKind,
        started_at_ns: u64,
    },
    OneShotAwaitingAck {
        kind: GimbalOneShotKind,
        sent_slot: u64,
        started_at_ns: u64,
        lease_generation: u64,
    },
    StopPendingSend {
        stop_generation: u64,
    },
    StopAwaitingHalConfirm {
        stop_generation: u64,
        sent_slot: u64,
    },
}

impl GimbalOperation {
    pub(super) const fn is_active(&self) -> bool {
        matches!(
            self,
            Self::Moving { .. }
                | Self::KeepingAlive { .. }
                | Self::OneShotPendingSend { .. }
                | Self::OneShotAwaitingAck { .. }
        )
    }

    pub(super) const fn is_stopping(&self) -> bool {
        matches!(
            self,
            Self::StopPendingSend { .. } | Self::StopAwaitingHalConfirm { .. }
        )
    }

    pub(super) const fn is_busy(&self) -> bool {
        !matches!(self, Self::Idle)
    }
}

/// Latched Yaw/Roll drift origin under continuous body-frame IMU stillness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DriftOrigin {
    pub started_ns: u64,
    pub yaw_rad: f32,
    pub roll_rad: f32,
    pub origin_target_rad: [f32; 2],
}

/// Zero-allocation stack state machine monitoring sustained Yaw/Roll gimbal drift under
/// continuous body stillness (`BodyObservation.still_since_ns`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct GimbalDriftMonitor {
    pub drift_origin: Option<DriftOrigin>,
    pub last_target_rad: [f32; MAX_GIMBAL_AXES],
    pub recovery_cooldown_until_ns: u64,
    pub consecutive_recoveries: u8,
}

/// Latched defense-in-depth emergency trip awaiting HAL confirmation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PendingEmergencyTrip {
    pub trip: EmergencyTrip,
    pub sent_to_hal: bool,
    pub was_already_latched: bool,
    pub epoch_at_trip: u64,
}
