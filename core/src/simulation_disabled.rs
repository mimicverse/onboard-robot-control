// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-sized compile-time simulation boundary when built without the
//! `simulation` feature (real-robot builds compile out all simulation paths).

use crate::{
    Core, SessionSource,
    binding::invalid,
    device::Device,
    grant::{Owner, PreparedAcquisition, PreparedDevice},
    session::Connection,
};
use onboard_hardware_sdk::Transaction;
use onboard_robot_control_sdk::{
    self as api, ActuationPhase, BootTime, Outcome, ReleaseTarget, Request, SimulationReset,
    SimulationResetOutcome, SimulationResetReport,
};
use std::{io, marker::PhantomData, os::unix::net::UnixStream, sync::Arc, time::Instant};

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

    pub(crate) fn select_mode(
        &self,
        _body: &mut B,
        _mode: Option<&str>,
        _end: Instant,
    ) -> io::Result<()> {
        Ok(())
    }

    pub(crate) fn prepare_actuation(
        &self,
        _body: &mut B,
        _transaction: Transaction,
        _end: Instant,
        _phase: ActuationPhase,
    ) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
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

pub(crate) struct PoweredHandoffContext<'a>(PhantomData<&'a Owner>);

impl<'a> PoweredHandoffContext<'a> {
    pub(crate) fn new(_prior: &'a Owner, _linked: Option<api::LocomotionPredecessor>) -> Self {
        Self(PhantomData)
    }
}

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

    pub(crate) fn powered_handoff_ready(
        &self,
        _admitting: bool,
        _phase: api::ManualLocomotionPhase,
        _device_generation: u64,
    ) -> Option<bool> {
        None
    }

    pub(crate) fn wait_powered_source(
        &self,
        _successor: &Owner,
        _predecessor: api::LocomotionPredecessor,
        _connection: &UnixStream,
        _end: Instant,
    ) -> io::Result<()> {
        Err(invalid(
            "powered handoff requires a simulation dynamics backend",
        ))
    }

    pub(crate) fn reserve_powered_handoff(
        &self,
        _next: &Owner,
        _predecessor: api::LocomotionPredecessor,
        _end: Instant,
    ) -> io::Result<Owner> {
        Err(invalid(
            "powered handoff requires a simulation dynamics backend",
        ))
    }

    pub(crate) fn acquire_powered_handoff<'a>(
        &'a self,
        _ordinary: &mut B,
        _prepared: &mut PreparedAcquisition,
        _handoff: &PoweredHandoffContext<'_>,
        _connection: Connection<'_>,
        _admission_end: &mut Instant,
    ) -> io::Result<PreparedDevice<'a>> {
        Err(invalid(
            "powered handoff requires a simulation dynamics backend",
        ))
    }
}
