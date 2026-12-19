// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Canonical robot topology & physical joint-limits loader and validator (SSOT).
//!
//! Shared directly by `robot-core`, `robot-app`, `sim-launch`, and `onboard-deploy` so every
//! pillar validates real-hardware (`topology.json` + `limits.json`) and simulation
//! (`resolved-topology.json` + optional `resolved-limits.json`) identically with zero drift.
//!
//! Strictly gated behind Cargo feature `config-schema` (implied by default `json-rpc`).

mod loader;
mod model;

pub use loader::{
    apply_limits_bytes, load_topology_file, load_verified_topology_and_limits, parse_topology_bytes,
};
pub use model::{
    DEFAULT_CONTROL_HZ, LIMIT_BINDING_EPS, ResolvedBodyJoint, ResolvedElectricalLimits,
    ResolvedGimbalAxis, ResolvedGimbalConfig, ResolvedPlatformTopology, TopologyLoadOptions,
};
