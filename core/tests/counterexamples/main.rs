// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! High-signal safety, authority, RT, config, qualification, and snapshot invariant suite:
//! 1. CAS ownership, once-authorized motion, `MotionPhase` write gating, physical settling,
//!    `CancelOnly` stop rejection, mask-shrink readback, E-Stop / `ClearEStop`, and 3-state gimbal
//! 2. `SO_PEERCRED` peer policy, `--check-config` offline provenance/digests/timing/limits,
//!    `PreparePlayback` release binding, and `OutOfLimits` enforcement
//! 3. Fail-closed `RtConsistentSnapshot::default()`, `GimbalFeedback` propagation,
//!    target-domain qualification gates, `HAL_CAP_SIMULATION` isolation, and 23-joint permutation

mod authority_and_settling;
mod control_and_config;
mod harness;
mod qualification_and_snapshot;
mod rt_hardening;
mod wave_b2;
