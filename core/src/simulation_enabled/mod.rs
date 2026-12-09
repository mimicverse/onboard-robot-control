// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Compile-time simulation boundary for `onboard-robot-control-core` when
//! built with the `simulation` feature enabled.

mod cancel;
pub use cancel::{BodyCancelReset, ResetProgress};
pub(crate) use cancel::{CancelResetSlot, ResettingSlot};

use crate::{
    BodyStopConfirmation, Core, SessionSource,
    binding::invalid,
    device::{Acquired, Device},
    grant::{Gate, Owner, PreparedAcquisition, PreparedDevice},
    record::Record,
    session::Connection,
};
use onboard_hardware_sdk::Transaction;
use onboard_robot_control_sdk::{
    self as api, ActuationPhase, BootTime, ManagementReport, Outcome, SimulationReset,
    SimulationResetOutcome, SimulationResetTarget,
};
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use std::{
    io,
    os::unix::net::UnixStream,
    sync::{Arc, RwLock, TryLockError, atomic::Ordering},
    time::{Duration, Instant},
};

/// Qualify the final supported sample and transfer its writer before the device advances.
pub type CommitPoweredHandoff<'a> = dyn FnMut(
        onboard_hardware_sdk::joint::Batch,
        Box<dyn onboard_robot_control_sdk::PolicyState>,
        &mut dyn FnMut(Instant) -> io::Result<u64>,
    ) -> io::Result<u64>
    + 'a;

/// Simulation-only dynamics on the acquisition and original submission paths.
pub trait BodyDynamics<B: Device>: Send + Sync + 'static {
    fn select_mode(&self, body: &mut B, mode: Option<&str>, end: Instant) -> io::Result<()>;

    fn prepare_actuation(
        &self,
        body: &mut B,
        transaction: Transaction,
        end: Instant,
        phase: ActuationPhase,
    ) -> io::Result<()>;

    fn verify_fresh_world(&self, body: &B, binding: &str) -> io::Result<Instant>;

    fn observations(&self, body: &B) -> SimulationObservations;

    fn refresh_standby_body(&self, body: &mut B) -> bool;

    fn powered_source_ready(
        &self,
        revocation: &B::Revocation,
        generation: u64,
        stopped_velocity_rad_per_s: f64,
        minimum_duration: Duration,
    ) -> io::Result<bool>;

    fn prepare_powered_handoff(
        &self,
        body: &mut B,
        preparation: &PoweredHandoffPreparation,
        authorize: &dyn Fn() -> io::Result<()>,
        commit: &mut CommitPoweredHandoff<'_>,
    ) -> io::Result<u64>;

    fn reset_idle(
        &self,
        body: &mut B,
        target: Option<&SimulationResetTarget>,
        end: Instant,
        started: &mut bool,
        authorize: &dyn Fn(&mut bool) -> io::Result<()>,
    ) -> io::Result<()>;

    fn capture_confirmation(
        &self,
        _body: &mut B,
        _receipt: &onboard_hardware_sdk::joint::Receipt,
        _adopted_at: BootTime,
    ) {
    }
}

pub struct PoweredHandoffPreparation {
    pub predecessor_generation: u64,
    pub next_mode: String,
    pub axes: Vec<api::PoweredEntryAxis>,
    pub stopped_velocity_rad_per_s: f64,
    pub feedback_limit_margin_rad: f64,
    pub stop_confirmation: BodyStopConfirmation,
    pub end: Instant,
}

pub struct SimulationObservationCallbacks {
    pub status: Box<dyn Fn() -> io::Result<ManagementReport> + Send + Sync>,
    pub refresh_standby_body: Box<dyn Fn() -> bool + Send + Sync>,
}

pub type SimulationObservations = Arc<RwLock<Option<SimulationObservationCallbacks>>>;

impl<B: Device> crate::BodyOptions<B> {
    pub fn with_dynamics(mut self, dynamics: impl BodyDynamics<B>) -> Self {
        self.dynamics = DynamicsSlot::some(Box::new(dynamics));
        self
    }

    pub fn with_dynamics_boxed(mut self, dynamics: Box<dyn BodyDynamics<B>>) -> Self {
        self.dynamics = DynamicsSlot::some(dynamics);
        self
    }
}

pub(crate) struct DynamicsSlot<B: Device>(Option<Box<dyn BodyDynamics<B>>>);

impl<B: Device> DynamicsSlot<B> {
    pub(crate) fn none() -> Self {
        Self(None)
    }

    pub(crate) fn some(dynamics: Box<dyn BodyDynamics<B>>) -> Self {
        Self(Some(dynamics))
    }

    pub(crate) fn is_some(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn as_ref(&self) -> Option<&dyn BodyDynamics<B>> {
        self.0.as_deref()
    }

    pub(crate) fn init_observations(&self, ordinary: &B) -> ObservationsSlot {
        ObservationsSlot(
            self.0
                .as_ref()
                .map(|dynamics| dynamics.observations(ordinary)),
        )
    }

    pub(crate) fn select_mode(
        &self,
        body: &mut B,
        mode: Option<&str>,
        end: Instant,
    ) -> io::Result<()> {
        if let Some(dynamics) = &self.0 {
            dynamics.select_mode(body, mode, end)?;
        }
        Ok(())
    }

    pub(crate) fn prepare_actuation(
        &self,
        body: &mut B,
        transaction: Transaction,
        end: Instant,
        phase: ActuationPhase,
    ) -> io::Result<()> {
        self.0.as_ref().map_or_else(
            || Err(io::ErrorKind::Unsupported.into()),
            |dynamics| dynamics.prepare_actuation(body, transaction, end, phase),
        )
    }

    pub(crate) fn capture_confirmation(
        &self,
        body: &mut B,
        receipt: &onboard_hardware_sdk::joint::Receipt,
        stamp: impl FnOnce(Instant) -> io::Result<BootTime>,
    ) {
        if let Some(dynamics) = &self.0
            && let Some(adopted_at) = receipt.axes.iter().map(|axis| axis.observed_at).max()
            && let Ok(stamp) = stamp(adopted_at)
        {
            dynamics.capture_confirmation(body, receipt, stamp);
        }
    }

    pub(crate) fn verify_fresh_world(&self, body: &B, binding: &str) -> Option<Instant> {
        self.0
            .as_ref()
            .and_then(|dynamics| dynamics.verify_fresh_world(body, binding).ok())
    }
}

pub(crate) struct ObservationsSlot(Option<SimulationObservations>);

pub(crate) struct PoweredHandoffContext<'a> {
    pub(crate) prior: &'a Owner,
    pub(crate) linked: Option<api::LocomotionPredecessor>,
}

impl<'a> PoweredHandoffContext<'a> {
    pub(crate) fn new(prior: &'a Owner, linked: Option<api::LocomotionPredecessor>) -> Self {
        Self { prior, linked }
    }
}

pub(crate) enum IdleResetEntry {
    New(i64),
    Known(Option<SimulationResetTarget>, SimulationResetOutcome),
}

struct IdleResetReservation<B: Device> {
    core: Arc<Core<B>>,
    previous: Option<Gate>,
    started: bool,
    verified: bool,
}

impl<B: Device> Drop for IdleResetReservation<B> {
    fn drop(&mut self) {
        let mut gate = self.core.gate.lock().unwrap();
        gate.reset_reserved = false;
        gate.operations -= 1;
        if self.verified {
            gate.last_handback = None;
            gate.resetting.set_handback_authority(None);
            gate.reset_required = false;
            gate.phase = Gate::Free;
        } else {
            gate.reset_required |= self.started;
            let previous = self.previous.take().expect("reserved world state");
            gate.phase = if gate.reset_required && matches!(previous, Gate::Free) {
                Gate::ResetRequired
            } else {
                previous
            };
        }
    }
}

impl Record {
    pub(crate) fn register_idle_reset(
        &self,
        namespace: &str,
        request: &SimulationReset,
        reserve: impl FnOnce(Option<u64>) -> Result<(), &'static str>,
    ) -> io::Result<IdleResetEntry> {
        let number = request.number.to_string();
        let encoded = serde_json::to_vec(request)?;
        let mut db = self.db.lock().unwrap();
        let transaction = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
        let stored: Option<(Vec<u8>, Vec<u8>)> = transaction
            .query_row(
                "SELECT request,outcome FROM operations WHERE source=? AND kind='simulation_reset' AND number=?",
                params![namespace, number],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_err(io::Error::other)?;
        if let Some((previous, outcome)) = stored {
            return Ok(IdleResetEntry::Known(
                serde_json::from_slice::<SimulationReset>(&previous)?.target,
                if previous == encoded {
                    serde_json::from_slice(&outcome)?
                } else {
                    SimulationResetOutcome::Conflict
                },
            ));
        }

        let (count, fenced): (i64, Option<i64>) = transaction
            .query_row(
                "SELECT count(*),min(CASE WHEN generation_fenced=1 AND kind='acquire' THEN id END)
             FROM operations WHERE occupies=1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .map_err(io::Error::other)?;
        let fenced = fenced
            .map(u64::try_from)
            .transpose()
            .map_err(io::Error::other)?;
        let reservation = match (count, fenced) {
            (0, None) => reserve(None),
            (1, Some(grant)) => reserve(Some(grant)),
            _ => Err("physical scope is occupied"),
        };
        let outcome = match reservation {
            Ok(()) => SimulationResetOutcome::Pending,
            Err(reason) => SimulationResetOutcome::Denied {
                reason: reason.into(),
            },
        };
        transaction
            .execute(
                "INSERT INTO operations(source,kind,number,request,outcome)
                 VALUES (?,'simulation_reset',?,?,?)",
                params![namespace, number, encoded, serde_json::to_vec(&outcome)?],
            )
            .map_err(io::Error::other)?;
        let id = transaction.last_insert_rowid();
        transaction.commit().map_err(io::Error::other)?;
        if outcome == SimulationResetOutcome::Pending {
            Ok(IdleResetEntry::New(id))
        } else {
            Ok(IdleResetEntry::Known(request.target.clone(), outcome))
        }
    }

    pub(crate) fn finish_idle_reset(
        &self,
        id: i64,
        outcome: &SimulationResetOutcome,
        fenced_owner: Option<(u64, u64)>,
    ) -> io::Result<()> {
        let mut db = self.db.lock().unwrap();
        let tx = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
        if let Some((grant, generation)) = fenced_owner
            && *outcome == SimulationResetOutcome::Verified
        {
            let closed = Outcome::Closed {
                grant,
                device_generation: Some(generation),
                handed_back: true,
                world_reset_verified: false,
                evidence: format!(
                    "Operator simulation reset verified the requested pose (record {id})"
                ),
            };
            let changed = tx
                .execute(
                    "UPDATE operations SET outcome=?, occupies=0
                 WHERE id=? AND kind='acquire' AND generation_fenced=1 AND occupies=1",
                    params![
                        serde_json::to_vec(&closed)?,
                        i64::try_from(grant).map_err(io::Error::other)?
                    ],
                )
                .map_err(io::Error::other)?;
            if changed != 1 {
                return Err(io::Error::other(
                    "fenced simulation owner changed during reset",
                ));
            }
        }
        let changed = tx
            .execute(
                "UPDATE operations SET outcome=? WHERE id=? AND kind='simulation_reset' AND outcome=?",
                params![
                    serde_json::to_vec(outcome)?,
                    id,
                    serde_json::to_vec(&SimulationResetOutcome::Pending)?
                ],
            )
            .map_err(io::Error::other)?;
        if changed != 1 {
            return Err(io::Error::other(
                "missing original pending simulation reset",
            ));
        }
        tx.commit().map_err(io::Error::other)
    }

    pub(crate) fn transfer_powered_occupancy(&self, receipt: &Outcome) -> io::Result<()> {
        let mut db = self.db.lock().unwrap();
        let tx = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
        Self::write_powered_transfer(&tx, receipt)?;
        tx.commit().map_err(io::Error::other)?;
        self.waiters.changed();
        Ok(())
    }
}

impl<B: Device> Core<B> {
    /// Connect the assembled simulation's read-only observations after startup qualification.
    pub fn publish_simulation_observations(self: &Arc<Self>) {
        if let Some(observations) = &self.simulation_observations.0 {
            let core = Arc::downgrade(self);
            let refresh_core = core.clone();
            *observations.write().unwrap() = Some(SimulationObservationCallbacks {
                status: Box::new(move || {
                    core.upgrade()
                        .map(|core| core.management_status())
                        .ok_or_else(|| io::ErrorKind::BrokenPipe.into())
                }),
                refresh_standby_body: Box::new(move || {
                    refresh_core.upgrade().is_some_and(|core| {
                        let Ok(mut body) = core.ordinary.try_lock() else {
                            return false;
                        };
                        core.managed_state() == api::ManagedState::Standby
                            && core
                                .body_dynamics
                                .as_ref()
                                .is_some_and(|dynamics| dynamics.refresh_standby_body(&mut body))
                    })
                }),
            });
        }
    }

    /// Wait for outstanding observation reads before dropping the host.
    pub fn revoke_simulation_observations(&self) {
        if let Some(observations) = &self.simulation_observations.0 {
            observations.write().unwrap().take();
        }
    }

    pub(crate) fn idle_reset_authorized(&self, source: &SessionSource) -> bool {
        self.body_dynamics.is_some()
            && !source.skill
            && self.binding.config.modes.iter().any(|mode| {
                source.modes.contains(&mode.name)
                    && matches!(
                        mode.scope,
                        crate::ModeScope::Body(crate::BodyMode {
                            scope: crate::BodyScope::Joint,
                            ..
                        })
                    )
            })
    }

    pub(crate) fn reset_idle_simulation(
        self: &Arc<Self>,
        source: &SessionSource,
        request: &SimulationReset,
    ) -> io::Result<api::SimulationResetReport> {
        let report = |target, outcome| api::SimulationResetReport {
            target,
            binding: request.binding.clone(),
            number: request.number,
            outcome,
        };
        let deny = |reason: &str| {
            report(
                None,
                SimulationResetOutcome::Denied {
                    reason: reason.into(),
                },
            )
        };
        if !self.idle_reset_authorized(source) {
            return Ok(deny("simulation reset is unavailable"));
        }
        if request.binding != self.binding.config.identity {
            return Ok(deny("simulation reset requires the current world binding"));
        }

        let end = self.deadline(&request.until);
        let namespace = serde_json::to_string(&(&source.identity, &request.binding))?;
        let mut reservation = None;
        let entry = self
            .record
            .register_idle_reset(&namespace, request, |occupied| {
                let mut gate = self.gate.lock().unwrap();
                if !gate.admitting
                    || gate.reset_reserved
                    || gate.operations != 0
                    || gate.powered_handoff.is_some()
                {
                    return Err("simulation world is busy");
                }
                let fenced_owner = match (&gate.phase, occupied) {
                    (Gate::Free | Gate::ResetRequired, None) => None,
                    (
                        Gate::AwaitingHandoff {
                            owner,
                            fenced: true,
                            durable: true,
                            successor: None,
                            evidence,
                        },
                        Some(grant),
                    ) if owner.grant == grant && !owner.stop_check.load(Ordering::Acquire) => {
                        match evidence.as_ref() {
                            Outcome::Closed {
                                grant: closed,
                                device_generation: Some(generation),
                                handed_back: false,
                                ..
                            } if *closed == grant && owner.device == Some(*generation) => {
                                Some((grant, *generation))
                            }
                            _ => return Err("simulation handback has not settled"),
                        }
                    }
                    _ => return Err("simulation reset requires a writer-free world"),
                };
                let now = Instant::now();
                let end = end
                    .as_ref()
                    .copied()
                    .ok()
                    .filter(|end| now < *end)
                    .ok_or("simulation reset deadline expired or invalid")?;
                let end = end.min(
                    self.protection_end(now)
                        .map_err(|_| "invalid simulation reset budget")?,
                );
                gate.invalidate_standby()?;
                let previous = std::mem::replace(&mut gate.phase, Gate::ResetReserved);
                gate.reset_reserved = true;
                gate.operations += 1;
                reservation = Some((
                    IdleResetReservation {
                        core: Arc::clone(self),
                        previous: Some(previous),
                        started: false,
                        verified: false,
                    },
                    end,
                    fenced_owner,
                ));
                Ok(())
            })?;
        match entry {
            IdleResetEntry::Known(target, outcome) => Ok(report(target, outcome)),
            IdleResetEntry::New(id) => {
                let target = request.target.clone();
                let (mut reservation, end, fenced_owner) =
                    reservation.expect("new idle reset owns the gate");
                self.spawn_worker(move || {
                    let core = Arc::clone(&reservation.core);
                    let authorize = |started: &mut bool| {
                        let gate = core.gate.lock().unwrap();
                        if !gate.admitting
                            || !gate.reset_reserved
                            || !matches!(gate.phase, Gate::ResetReserved)
                            || *started
                        {
                            return Err(io::ErrorKind::Interrupted.into());
                        }
                        if Instant::now() >= end {
                            return Err(io::ErrorKind::TimedOut.into());
                        }
                        *started = true;
                        Ok(())
                    };
                    let result = (|| {
                        let mut device = loop {
                            if Instant::now() >= end {
                                return Err(io::ErrorKind::TimedOut.into());
                            }
                            match core.ordinary.try_lock() {
                                Ok(device) => break device,
                                Err(TryLockError::WouldBlock) => {
                                    std::thread::sleep(
                                        Duration::from_millis(1)
                                            .min(end.saturating_duration_since(Instant::now())),
                                    );
                                }
                                Err(TryLockError::Poisoned(_)) => {
                                    return Err(io::Error::other("Body device lock failed"));
                                }
                            }
                        };
                        core.body_dynamics.as_ref().unwrap().reset_idle(
                            &mut device,
                            target.as_ref(),
                            end,
                            &mut reservation.started,
                            &authorize,
                        )?;
                        if Instant::now() >= end {
                            return Err(io::ErrorKind::TimedOut.into());
                        }
                        Ok(())
                    })();
                    let outcome = match result {
                        Ok(()) => SimulationResetOutcome::Verified,
                        Err(error) if reservation.started => SimulationResetOutcome::Unconfirmed {
                            reason: error.to_string(),
                        },
                        Err(error) => SimulationResetOutcome::Denied {
                            reason: error.to_string(),
                        },
                    };
                    while core
                        .record
                        .finish_idle_reset(id, &outcome, fenced_owner)
                        .is_err()
                    {
                        if !core.gate.lock().unwrap().admitting {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    reservation.verified = outcome == SimulationResetOutcome::Verified;
                    drop(reservation);
                });
                Ok(report(
                    request.target.clone(),
                    SimulationResetOutcome::Pending,
                ))
            }
        }
    }

    pub(crate) fn powered_handoff_ready(
        &self,
        admitting: bool,
        phase: api::ManualLocomotionPhase,
        device_generation: u64,
    ) -> Option<bool> {
        let dynamics = self.body_dynamics.as_ref()?;
        if admitting && phase == api::ManualLocomotionPhase::Supporting {
            self.powered_source_ready(dynamics, device_generation).ok()
        } else {
            Some(false)
        }
    }

    fn powered_source_ready(
        &self,
        dynamics: &dyn BodyDynamics<B>,
        generation: u64,
    ) -> io::Result<bool> {
        let body = self.binding.config.body();
        dynamics.powered_source_ready(
            &self.revoke,
            generation,
            body.stopped_velocity_rad_per_s,
            body.max_feedback_age,
        )
    }

    pub(crate) fn wait_powered_source(
        &self,
        successor: &Owner,
        predecessor: api::LocomotionPredecessor,
        connection: &UnixStream,
        end: Instant,
    ) -> io::Result<()> {
        let dynamics = self
            .body_dynamics
            .as_ref()
            .ok_or_else(|| invalid("powered handoff requires a simulation dynamics backend"))?;
        loop {
            Connection::require_open(connection)?;
            {
                let gate = self.gate.lock().unwrap();
                let Gate::Open(old) = &gate.phase else {
                    return Err(invalid("powered handoff requires a live predecessor"));
                };
                if !gate.admitting
                    || Instant::now() >= end
                    || !old.live()
                    || old.grant != predecessor.grant
                    || old.device != Some(predecessor.device_generation)
                    || old.source == successor.source
                {
                    return Err(invalid(
                        "powered handoff source did not produce fresh stopped feedback",
                    ));
                }
            }
            if self.powered_source_ready(dynamics, predecessor.device_generation)? {
                return Ok(());
            }
            std::thread::sleep(
                Duration::from_millis(2).min(end.saturating_duration_since(Instant::now())),
            );
        }
    }

    pub(crate) fn reserve_powered_handoff(
        &self,
        next: &Owner,
        predecessor: api::LocomotionPredecessor,
        end: Instant,
    ) -> io::Result<Owner> {
        if self.body_dynamics.0.is_none() {
            return Err(invalid(
                "powered handoff requires a simulation dynamics backend",
            ));
        }
        let mut gate = self.gate.lock().unwrap();
        let Gate::Open(old) = &gate.phase else {
            return Err(invalid("powered handoff requires a live predecessor"));
        };
        let principal = |source: &str| -> io::Result<serde_json::Value> {
            let parsed: serde_json::Value = serde_json::from_str(source)?;
            parsed
                .get(0)
                .cloned()
                .ok_or_else(|| invalid("missing authenticated Skill principal"))
        };
        let supported = old
            .scheduler
            .as_ref()
            .and_then(|scheduler| scheduler.manual_sample())
            .is_some_and(|sample| sample.phase == api::ManualLocomotionPhase::Supporting);
        if !gate.admitting
            || gate.reset_reserved
            || gate.powered_handoff.is_some()
            || Instant::now() >= end
            || !old.live()
            || !supported
            || old.grant != predecessor.grant
            || old.device != Some(predecessor.device_generation)
            || old.source == next.source
            || principal(&old.source)? != principal(&next.source)?
            || old.scope.ids() != next.scope.ids()
        {
            return Err(invalid(
                "powered handoff requires the original supporting writer and successor scope",
            ));
        }
        let old = old.clone();
        self.close_gate(&mut gate.phase, &old, Some(next), false);
        gate.powered_handoff = Some((old.grant, next.grant));
        Ok(old)
    }

    pub(crate) fn acquire_powered_handoff<'a>(
        &'a self,
        ordinary: &mut B,
        prepared: &mut PreparedAcquisition,
        handoff: &PoweredHandoffContext<'_>,
        connection: Connection<'_>,
        admission_end: &mut Instant,
    ) -> io::Result<PreparedDevice<'a>> {
        let end = prepared.end;
        let mode = prepared.mode.as_str();
        let owner = &mut prepared.owner;
        let prior = handoff.prior;
        let linked = handoff.linked;
        let grant = owner.grant;
        let dynamics = self.body_dynamics.as_ref().unwrap();
        let tracking = self.binding.config.modes[owner.mode]
            .tracking()
            .ok_or_else(|| invalid("powered handoff requires a receiving policy"))?;
        let original_end = prior
            .authorized_until()
            .and_then(|time| self.instant_at(time))
            .ok_or_else(|| invalid("powered handoff lost the original deadline"))?;
        let started = Instant::now();
        let startup_end = started + tracking.startup_timeout;
        let preparation_end = end.min(original_end).min(startup_end);
        let stage_error = |stage: &str, error: io::Error| {
            let remaining_us =
                |deadline: Instant| deadline.saturating_duration_since(started).as_micros();
            io::Error::new(
                error.kind(),
                format!(
                    "Powered handoff {stage}: {error}. Preparation budgets at entry: request {} us, predecessor {} us, mode {} us; elapsed {} us",
                    remaining_us(end),
                    remaining_us(original_end),
                    remaining_us(startup_end),
                    started.elapsed().as_micros()
                ),
            )
        };
        *admission_end = preparation_end;
        let transfer_gate = || {
            let gate = self.gate.lock().unwrap();
            if !gate.admitting || gate.powered_handoff != Some((prior.grant, grant)) {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            if Instant::now() >= preparation_end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            Ok(gate)
        };
        let peers_open = || -> io::Result<()> {
            Connection::require_open(connection.socket)?;
            let peer = prior
                .expiration
                .as_ref()
                .and_then(|expiration| expiration.peer.get())
                .ok_or_else(|| invalid("powered handoff lost original connection"))?;
            Connection::require_open(peer)
        };
        let authorize = || {
            drop(transfer_gate()?);
            peers_open()
        };
        prior
            .expiration
            .as_ref()
            .unwrap()
            .wait_for_device(preparation_end)
            .map_err(|error| stage_error("predecessor device return", error))?;
        let body = self.binding.config.body();
        let preparation = PoweredHandoffPreparation {
            predecessor_generation: prior.device.unwrap(),
            next_mode: mode.to_owned(),
            axes: tracking
                .policy
                .evaluator
                .powered_entry()
                .ok_or_else(|| invalid("receiving policy has no qualified powered entry"))?,
            stopped_velocity_rad_per_s: body.stopped_velocity_rad_per_s,
            feedback_limit_margin_rad: body.feedback_limit_margin_rad,
            stop_confirmation: body.stop_confirmation,
            end: preparation_end,
        };
        let mut prepared = None;
        let generation = dynamics
            .prepare_powered_handoff(
                ordinary,
                &preparation,
                &authorize,
                &mut |batch, state, retag| {
                    let (tracking, body) =
                        crate::device::prepare_body(self, owner, Some(state), || Ok(batch))
                            .map_err(|error| {
                                io::Error::new(
                                    error.kind(),
                                    format!("receiving policy qualification: {error}"),
                                )
                            })?;
                    let qualified = body.as_ref().ok_or_else(|| {
                        invalid("powered handoff requires qualified body feedback")
                    })?;
                    let generation = {
                        let mut gate = transfer_gate()?;
                        peers_open()?;
                        let _feedback = qualified.lock_available()?;
                        let generation = retag(qualified.valid_through)?;
                        owner.device = Some(generation);
                        owner.powered_from = linked;
                        gate.last_handback = None;
                        gate.resetting.set_handback_authority(None);
                        gate.powered_handoff = None;
                        gate.phase = Gate::Opening(owner.clone());
                        generation
                    };
                    prepared = Some((tracking, body));
                    Ok(generation)
                },
            )
            .map_err(|error| stage_error("preparation and transfer", error))?;
        let (prepared_tracking, body) = prepared
            .ok_or_else(|| invalid("powered handoff returned without qualifying the receiver"))?;
        self.record.transfer_powered_occupancy(
            &owner
                .powered_transfer()
                .expect("retagged powered successor"),
        )?;
        owner.scheduler.as_ref().unwrap().confirm_enable();
        Ok((
            Acquired {
                generation,
                fence: None,
                qualification_error: None,
            },
            prepared_tracking,
            body,
        ))
    }
}
