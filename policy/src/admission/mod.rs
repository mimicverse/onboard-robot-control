// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Layer-1 policy admission: dynamic-axis joint binding, pose/orientation entry gates,
//! and settling limits.

pub mod bind;
pub mod entry_gate;

pub(crate) use bind::{Axis, bind_axes};
pub use bind::{Joint, JointGoalRange};
pub use entry_gate::{
    CompiledEntryGate, EntryGate, EntryGateMismatch, EntryPoseSpec, EntryPosesFile,
    HandoffEntryPose, SettlingLimits,
};
pub(crate) use entry_gate::{MatchedEntryPose, QualifiedEntryGate, normalize_gravity};
