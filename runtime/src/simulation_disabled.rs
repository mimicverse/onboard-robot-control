// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-sized compile-time simulation boundary for `onboard-robot-control-runtime`
//! when built without the `simulation` feature (real-robot builds).

use onboard_hardware_sdk::joint::Control as JointControl;
use onboard_robot_control_core::BodyOptions;
use std::marker::PhantomData;

/// Zero-sized placeholder when built without the `simulation` feature.
pub struct SimulationHooks<B: JointControl + Send + 'static>(PhantomData<fn() -> B>);

impl<B: JointControl + Send + 'static> Default for SimulationHooks<B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<B: JointControl + Send + 'static> SimulationHooks<B> {
    pub(crate) fn has_cancel_reset(&self) -> bool {
        false
    }

    pub(crate) fn apply_to(self, _options: &mut BodyOptions<B>) {}
}
