// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation RT command replies and off-RT retirement buckets.

use crate::playback::PlaybackTrajectory;
use onboard_hardware_sdk::hex::format_hex_32;
use onboard_robot_control_policy::EntryGateMismatch;
use onboard_robot_control_sdk::{
    ControlErrorCode, ControlResponse, PlatformJointInfo, PolicyState, SkillInput,
};
use std::sync::Arc;

/// Fixed-size, `Copy`, zero-allocation reply produced exclusively by the 50 Hz RT thread.
///
/// Converted into an owned wire [`ControlResponse`] strictly on the non-RT Control/IPC thread so
/// RT command handling NEVER allocates `String` or `Box<ControlResponse>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RtCommandReply {
    Accepted {
        generation: u64,
    },
    PlaybackPrepared {
        boot_id: u128,
        handle_id: u64,
        waypoint_count: usize,
        trajectory_digest: [u8; 32],
    },
    GimbalAccepted {
        gimbal_generation: u64,
    },
    AuthorityTaken {
        authority_epoch: u64,
        generation: u64,
        gimbal_generation: u64,
    },
    ClearDispatched {
        before_clear_ack_seq: u64,
        before_estop_epoch: u64,
        generation: u64,
    },
    Rejected {
        code: ControlErrorCode,
        message: &'static str,
        current_generation: u64,
    },
    RejectedEntryPose {
        mismatch: EntryGateMismatch,
        current_generation: u64,
    },
}

impl RtCommandReply {
    /// Converts this zero-alloc RT reply into an owned wire [`ControlResponse`] off the RT thread.
    pub fn into_control_response(self) -> ControlResponse {
        self.into_control_response_with_joints(&[])
    }

    /// Converts this zero-alloc RT reply into a wire [`ControlResponse`] with named joint diagnostics.
    pub fn into_control_response_with_joints(
        self,
        joints: &[PlatformJointInfo],
    ) -> ControlResponse {
        match self {
            Self::Accepted { generation } => ControlResponse::Accepted { generation },
            Self::PlaybackPrepared {
                boot_id,
                handle_id,
                waypoint_count,
                trajectory_digest,
            } => ControlResponse::PlaybackPrepared {
                boot_id,
                handle_id,
                waypoint_count,
                trajectory_digest: format_hex_32(&trajectory_digest),
            },
            Self::GimbalAccepted { gimbal_generation } => {
                ControlResponse::GimbalAccepted { gimbal_generation }
            }
            Self::AuthorityTaken {
                authority_epoch,
                generation,
                gimbal_generation,
            } => ControlResponse::AuthorityTaken {
                authority_epoch,
                generation,
                gimbal_generation,
            },
            Self::ClearDispatched { generation, .. } => ControlResponse::Accepted { generation },
            Self::Rejected {
                code,
                message,
                current_generation,
            } => ControlResponse::Rejected {
                code,
                message: message.to_owned(),
                current_generation,
            },
            Self::RejectedEntryPose {
                mismatch,
                current_generation,
            } => {
                let joint_name = match mismatch {
                    EntryGateMismatch::JointError { hal_index, .. }
                    | EntryGateMismatch::JointOutOfBounds { hal_index } => {
                        joints.get(usize::from(hal_index)).map(|j| j.name.as_str())
                    }
                    _ => None,
                };
                ControlResponse::Rejected {
                    code: ControlErrorCode::SafetyInhibited,
                    message: mismatch.format_rejection_message(joint_name),
                    current_generation,
                }
            }
        }
    }
}

/// Fixed inline slot count for retired heap payloads staged across RT ticks and replies.
const RETIRED_SLOTS: usize = 4;

fn push_retired_slot<T>(slots: &mut [Option<T>; RETIRED_SLOTS], item: Option<T>) {
    let Some(val) = item else {
        return;
    };
    for slot in slots.iter_mut() {
        if slot.is_none() {
            *slot = Some(val);
            return;
        }
    }
    debug_assert!(false, "RtRetiredResources inline capacity exhausted");
    slots[RETIRED_SLOTS - 1] = Some(val);
}

/// Heap-owning resources retired by the RT thread and dropped strictly off the 50 Hz RT thread.
#[derive(Default)]
pub struct RtRetiredResources {
    policy_states: [Option<Box<dyn PolicyState>>; RETIRED_SLOTS],
    skill_inputs: [Option<SkillInput>; RETIRED_SLOTS],
    playbacks: [Option<Arc<PlaybackTrajectory>>; RETIRED_SLOTS],
}

impl RtRetiredResources {
    pub fn push_policy_state(&mut self, state: Option<Box<dyn PolicyState>>) {
        push_retired_slot(&mut self.policy_states, state);
    }

    pub fn push_skill_input(&mut self, input: Option<SkillInput>) {
        push_retired_slot(&mut self.skill_inputs, input);
    }

    pub fn push_playback(&mut self, playback: Option<Arc<PlaybackTrajectory>>) {
        push_retired_slot(&mut self.playbacks, playback);
    }

    /// Moves all staged retired payloads into `out` without invoking `Drop` on the RT thread.
    pub fn drain_into(&mut self, out: &mut Self) {
        for slot in &mut self.policy_states {
            out.push_policy_state(slot.take());
        }
        for slot in &mut self.skill_inputs {
            out.push_skill_input(slot.take());
        }
        for slot in &mut self.playbacks {
            out.push_playback(slot.take());
        }
    }
}
