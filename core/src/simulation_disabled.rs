// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-sized compile-time simulation boundary when built without the
//! `simulation` feature (real-robot builds compile out all simulation paths).

use crate::{Core, SessionSource, device::Device, grant::Owner};
use onboard_robot_control_sdk::{
    BootTime, Outcome, ReleaseTarget, Request, SimulationReset, SimulationResetOutcome,
    SimulationResetReport,
};
use std::{io, marker::PhantomData, sync::Arc, time::Instant};

pub(crate) struct CancelResetSlot<R>(PhantomData<fn() -> R>);

impl<R> CancelResetSlot<R> {
    pub(crate) fn none() -> Self {
        Self(PhantomData)
    }

    pub(crate) fn is_configured(&self) -> bool {
        false
    }
}

pub(crate) struct ResettingSlot;

impl ResettingSlot {
    pub(crate) fn none() -> Self {
        Self
    }

    pub(crate) fn owner(&self) -> Option<&Owner> {
        None
    }

    pub(crate) fn set_handback_authority(&mut self, _until: Option<u64>) {}
}

pub(crate) struct DynamicsSlot<B: Device>(PhantomData<fn() -> B>);

impl<B: Device> DynamicsSlot<B> {
    pub(crate) fn none() -> Self {
        Self(PhantomData)
    }

    pub(crate) fn init_observations(&self, _ordinary: &B) -> ObservationsSlot {
        ObservationsSlot
    }

    pub(crate) fn capture_confirmation(
        &self,
        _body: &mut B,
        _receipt: &onboard_hardware_sdk::joint::Receipt,
        _stamp: impl FnOnce(Instant) -> io::Result<BootTime>,
    ) {
    }

    pub(crate) fn verify_fresh_world(&self, _body: &B, _binding: &str) -> Option<Instant> {
        None
    }
}

pub(crate) struct ObservationsSlot;

impl<B: Device> Core<B> {
    /// No-op when built without the `simulation` feature.
    pub fn publish_simulation_observations(self: &Arc<Self>) {
        let _ = &self.simulation_observations;
    }

    /// No-op when built without the `simulation` feature.
    pub fn revoke_simulation_observations(&self) {}

    pub(crate) fn query_idle_reset(
        &self,
        _source: &SessionSource,
        binding: &str,
        number: u64,
    ) -> io::Result<SimulationResetReport> {
        Ok(SimulationResetReport {
            target: None,
            binding: binding.to_owned(),
            number,
            outcome: SimulationResetOutcome::Denied {
                reason: "simulation reset is unavailable".into(),
            },
        })
    }

    pub(crate) fn bounded_simulation_release(
        &self,
        _session: &SessionSource,
        _target: &ReleaseTarget,
    ) -> bool {
        false
    }

    pub(crate) fn close_simulation_release(
        self: &Arc<Self>,
        _owner: &Owner,
        _source: &str,
        _request: &Request,
    ) -> io::Result<(Outcome, bool)> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub(crate) fn try_cancel_simulation(
        self: &Arc<Self>,
        _session: &SessionSource,
        _grant: u64,
        _request: &Request,
    ) -> Option<io::Result<Outcome>> {
        None
    }

    pub(crate) fn reset_idle_simulation(
        self: &Arc<Self>,
        _source: &SessionSource,
        request: &SimulationReset,
    ) -> io::Result<SimulationResetReport> {
        Ok(SimulationResetReport {
            target: None,
            binding: request.binding.clone(),
            number: request.number,
            outcome: SimulationResetOutcome::Denied {
                reason: "simulation reset is unavailable".into(),
            },
        })
    }
}
