// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Compile-time simulation boundary for `onboard-robot-control-runtime` when
//! built with the `simulation` feature enabled.

use crate::RuntimeHost;
use onboard_hardware_sdk::joint::Control as JointControl;
use onboard_robot_control_core::BodyOptions;
pub use onboard_robot_control_core::{
    BodyCancelReset, BodyDynamics, CommitPoweredHandoff, PoweredHandoffPreparation, ResetProgress,
    SimulationObservations,
};

/// Simulation-only cancellation and physics dynamics hooks supplied by a simulation assembly.
pub struct SimulationHooks<B: JointControl + Send + 'static> {
    pub cancel_reset: Option<BodyCancelReset<B::Revocation>>,
    pub dynamics: Option<Box<dyn BodyDynamics<B>>>,
}

impl<B: JointControl + Send + 'static> Default for SimulationHooks<B> {
    fn default() -> Self {
        Self {
            cancel_reset: None,
            dynamics: None,
        }
    }
}

impl<B: JointControl + Send + 'static> SimulationHooks<B> {
    pub(crate) fn has_cancel_reset(&self) -> bool {
        self.cancel_reset.is_some()
    }

    pub(crate) fn apply_to(self, options: &mut BodyOptions<B>) {
        if let Some(cancel_reset) = self.cancel_reset {
            *options = std::mem::take(options).with_cancel_reset(cancel_reset);
        }
        if let Some(dynamics) = self.dynamics {
            *options = std::mem::take(options).with_dynamics_boxed(dynamics);
        }
    }
}

impl RuntimeHost<'_> {
    /// Allow one independent source and one Skill Runtime source to share a UID.
    ///
    /// Intended for single-user desktop simulation where local services run under
    /// the invoking user account and are separated by dedicated sockets and roles.
    pub fn allow_shared_role_uid(mut self) -> Self {
        self.allow_shared_role_uid = true;
        self
    }
}
