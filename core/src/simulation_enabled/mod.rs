// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Compile-time simulation boundary for `onboard-robot-control-core` when
//! built with the `simulation` feature enabled.

mod cancel;
pub use cancel::{BodyCancelReset, ResetProgress};
pub(crate) use cancel::{CancelResetSlot, ResettingSlot};

use crate::{Core, SessionSource, device::Device, grant::Gate, record::Record};
use onboard_robot_control_sdk::{
    self as api, BootTime, ManagementReport, Outcome, SimulationReset, SimulationResetOutcome,
    SimulationResetTarget,
};
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use std::{
    io,
    sync::{Arc, RwLock, atomic::Ordering},
    time::Instant,
};

/// Simulation-only world reset and observation hooks on the control service.
pub trait BodyDynamics<B: Device>: Send + Sync + 'static {
    fn verify_fresh_world(&self, body: &B, binding: &str) -> io::Result<Instant>;

    fn observations(&self, body: &B) -> SimulationObservations;

    fn refresh_standby_body(&self, body: &mut B) -> bool;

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
                    let result: io::Result<()> = (|| {
                        let mut device = core.lock_ordinary_until(
                            end,
                            "Body idle reset deadline expired waiting for the device owner",
                            "Body device lock failed",
                        )?;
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
                    if core.retry_ledger_write_here("idle reset commit", |core| {
                        core.record.finish_idle_reset(id, &outcome, fenced_owner)
                    }) {
                        reservation.verified = outcome == SimulationResetOutcome::Verified;
                    }
                    drop(reservation);
                });
                Ok(report(
                    request.target.clone(),
                    SimulationResetOutcome::Pending,
                ))
            }
        }
    }
}
