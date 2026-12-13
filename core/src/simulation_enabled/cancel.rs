// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Simulation-only explicit cancellation and world-reset coordination.

use crate::{
    BodyOptions, Core, SessionSource,
    device::Device,
    grant::{Gate, GateState, Handback, Owner, Protection, StopCheck, acquisition},
    record::{GrantSettlement, Record},
};
use onboard_robot_control_sdk::{
    Operation, OperationKind, Outcome, ReleaseTarget, Request, SimulationReset,
    SimulationResetOutcome, SimulationResetReport, SimulationResetTarget,
};
use rusqlite::{OptionalExtension, params};
use std::{
    io,
    sync::{Arc, Mutex, atomic::Ordering},
    time::{Duration, Instant},
};

/// Isolate with the protection deadline, then request authorization before resetting the world.
/// The caller owns the Core gate; the provider must also exclude newer device writers.
pub type BodyCancelReset<R> = fn(
    &R,
    u64,
    Instant,
    &mut ResetProgress,
    &mut dyn FnMut() -> io::Result<Instant>,
) -> io::Result<()>;

/// Physical facts known by a simulation backend even when the callback fails.
pub struct ResetProgress {
    pub fenced: bool,
    pub started: bool,
}

pub(crate) struct CancelResetSlot<R>(Option<BodyCancelReset<R>>);

impl<R> CancelResetSlot<R> {
    pub(crate) fn none() -> Self {
        Self(None)
    }

    pub(crate) fn is_configured(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn get(&self) -> Option<BodyCancelReset<R>> {
        self.0
    }
}

impl<B: Device> BodyOptions<B> {
    pub fn with_cancel_reset(mut self, reset: BodyCancelReset<B::Revocation>) -> Self {
        self.cancel_reset = CancelResetSlot(Some(reset));
        self
    }
}

pub(crate) struct Resetting {
    grant: u64,
    owner: Option<Owner>,
    authority_until: u64,
    _check: Option<StopCheck>,
}

pub(crate) struct ResettingSlot {
    active: Option<Resetting>,
    last_handback_authority: Option<u64>,
}

impl ResettingSlot {
    pub(crate) fn none() -> Self {
        Self {
            active: None,
            last_handback_authority: None,
        }
    }

    pub(crate) fn owner(&self) -> Option<&Owner> {
        self.active.as_ref().and_then(|reset| reset.owner.as_ref())
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub(crate) fn set(&mut self, reset: Resetting) {
        self.active = Some(reset);
    }

    pub(crate) fn take(&mut self) -> Option<Resetting> {
        self.active.take()
    }

    pub(crate) fn set_handback_authority(&mut self, until: Option<u64>) {
        self.last_handback_authority = until;
    }

    pub(crate) fn handback_authority(&self) -> Option<u64> {
        self.last_handback_authority
    }
}

impl Record {
    pub(crate) fn query_idle_reset(
        &self,
        namespace: &str,
        number: u64,
    ) -> io::Result<(Option<SimulationResetTarget>, SimulationResetOutcome)> {
        self.read(None, |db| {
            let stored: Option<(Vec<u8>, Vec<u8>)> = db
                .query_row(
                    "SELECT request,outcome FROM operations WHERE source=? AND kind='simulation_reset' AND number=?",
                    params![namespace, number.to_string()],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .map_err(io::Error::other)?;
            match stored {
                Some((body, outcome)) => Ok((
                    serde_json::from_slice::<SimulationReset>(&body)?.target,
                    serde_json::from_slice(&outcome)?,
                )),
                None => Ok((None, SimulationResetOutcome::NotFound)),
            }
        })
    }
}

struct ResetReservation<'a> {
    gate: &'a Mutex<GateState>,
    authority_until: u64,
    end: Instant,
    protection_end: Instant,
    fence_on_entry: bool,
}

impl Drop for ResetReservation<'_> {
    fn drop(&mut self) {
        let mut gate = self.gate.lock().unwrap();
        if !gate.resetting.is_active() {
            gate.reset_reserved = false;
            if matches!(gate.phase, Gate::ResetReserved) {
                gate.phase = if gate.reset_required {
                    Gate::ResetRequired
                } else {
                    Gate::Free
                };
            }
        }
    }
}

impl<B: Device> Core<B> {
    pub(crate) fn query_idle_reset(
        &self,
        source: &SessionSource,
        binding: &str,
        number: u64,
    ) -> io::Result<SimulationResetReport> {
        let (target, outcome) = if self.idle_reset_authorized(source) {
            let namespace = serde_json::to_string(&(&source.identity, binding))?;
            self.record.query_idle_reset(&namespace, number)?
        } else {
            (
                None,
                SimulationResetOutcome::Denied {
                    reason: "simulation reset is unavailable".into(),
                },
            )
        };
        Ok(SimulationResetReport {
            target,
            binding: binding.to_owned(),
            number,
            outcome,
        })
    }

    pub(crate) fn bounded_simulation_release(
        &self,
        session: &SessionSource,
        target: &ReleaseTarget,
    ) -> bool {
        session.skill
            && self.body_cancel_reset.is_configured()
            && matches!(target, ReleaseTarget::Grant(_))
            && self
                .binding
                .config
                .body()
                .stop_confirmation
                .cancel_settlement_max_wait
                .is_some()
    }

    pub(crate) fn close_simulation_release(
        self: &Arc<Self>,
        owner: &Owner,
        source: &str,
        request: &Request,
    ) -> io::Result<(Outcome, bool)> {
        let ticket = Some((source, request));
        let mut plan = self.plan_close(owner, true, Instant::now());
        match self.settle_close_plan(owner, ticket, &mut plan) {
            Ok(outcome) => Ok((outcome, false)),
            Err(_) => {
                let captured = owner.clone();
                let Request::Release { number, .. } = request else {
                    unreachable!()
                };
                let operation = Operation {
                    kind: OperationKind::Release,
                    number: *number,
                };
                self.retry_release_commit(source, request, move |core, ticket| {
                    // An error during readback can follow a successful commit.
                    if core
                        .record
                        .find(ticket.0, operation, Some(ticket.1))?
                        .is_some()
                    {
                        return Ok(());
                    }
                    core.settle_close_plan(&captured, Some(ticket), &mut plan)
                        .map(drop)
                });
                Ok((Outcome::Pending, true))
            }
        }
    }

    pub(crate) fn try_cancel_simulation(
        self: &Arc<Self>,
        session: &SessionSource,
        grant: u64,
        request: &Request,
    ) -> Option<io::Result<Outcome>> {
        let reset = self.body_cancel_reset.get()?;
        Some(self.cancel_simulation(session, grant, request, reset))
    }

    fn cancel_simulation(
        self: &Arc<Self>,
        session: &SessionSource,
        grant: u64,
        request: &Request,
        reset: BodyCancelReset<B::Revocation>,
    ) -> io::Result<Outcome> {
        let source = session.identity.as_str();
        let ticket = Some((source, request));
        let Some((_, record)) = self.record.grant(source, &ReleaseTarget::Grant(grant))? else {
            return self.settle_release(ticket, Outcome::NotFound);
        };
        let generation = match record {
            Outcome::ManualLocomotionGranted {
                device_generation, ..
            }
            | Outcome::Closed {
                device_generation: Some(device_generation),
                ..
            } => device_generation,
            _ => {
                return self.settle_release(
                    ticket,
                    Outcome::Denied("original simulation generation is unconfirmed".into()),
                );
            }
        };
        let authorized = self
            .record
            .grant_request(source, grant)?
            .as_ref()
            .and_then(acquisition)
            .is_some_and(|(binding, mode, _, _)| {
                binding == self.binding.config.identity && session.modes.contains(mode)
            });
        let Some(authority) = session
            .until
            .filter(|_| authorized)
            .and_then(|until| self.instant_at(until))
        else {
            return self.settle_release(
                ticket,
                Outcome::Denied("explicit simulation cancellation is not authorized".into()),
            );
        };
        let reservation = match self.reserve_simulation_cancel(source, grant, generation, authority)
        {
            Ok(reservation) => reservation,
            Err(error) => return self.finish_simulation_denial(source, request, error),
        };
        let protection_end = reservation.protection_end;
        let ready = if reservation.fence_on_entry {
            Ok((false, true))
        } else {
            self.reserve_simulation_reset(
                source,
                grant,
                generation,
                reservation.end,
                reservation.authority_until,
            )
        };
        let (fenced, occupied) = match ready {
            Ok(reservation) => reservation,
            Err(error) => {
                drop(reservation);
                return self.finish_simulation_denial(source, request, error);
            }
        };
        let mut progress = ResetProgress {
            fenced,
            started: false,
        };
        let mut reset_end = None;
        let physical = reset(
            &self.revoke,
            generation,
            protection_end,
            &mut progress,
            &mut || {
                self.check_simulation_cancel(reservation.end)?;
                let fence = occupied.then_some(GrantSettlement {
                    id: grant,
                    generation_fenced: true,
                });
                self.record
                    .settle(ticket, &Outcome::Pending, fence, false)?;
                let now = self.check_simulation_cancel(reservation.end)?;
                let end = self.protection_end(now)?.min(reservation.end);
                reset_end = Some(end);
                Ok(end)
            },
        );
        let result = physical.and_then(|()| {
            if reset_end.is_none_or(|end| Instant::now() > end) {
                Err(io::ErrorKind::TimedOut.into())
            } else if !progress.fenced {
                Err(io::Error::other("simulation writer was not fenced"))
            } else {
                Ok(())
            }
        });
        let verified = result.is_ok();
        let world_verified = if verified {
            Some(true)
        } else {
            progress.started.then_some(false)
        };
        if !progress.fenced {
            let owner = self.gate.lock().unwrap().owner().cloned();
            if let Some(owner) = owner {
                // An expired reset cannot consume the original protection reserve.
                let _ = B::stop(
                    self,
                    &owner,
                    protection_end,
                    &mut progress.fenced,
                    crate::device::StopMode::Normal,
                );
            }
        }
        let outcome = Arc::new(Outcome::Closed {
            grant,
            device_generation: Some(generation),
            handed_back: verified,
            world_reset_verified: verified,
            evidence: result.map_or_else(
                |error| format!("simulation reset unconfirmed: {error}"),
                |()| "simulation writer fenced, torque off and initial pose verified".into(),
            ),
        });
        let settlement = occupied.then_some(GrantSettlement {
            id: grant,
            generation_fenced: progress.fenced,
        });
        if self
            .commit_simulation_reset((source, request), settlement, &outcome, world_verified)
            .is_ok()
        {
            return Ok(Arc::unwrap_or_clone(outcome));
        }
        self.retry_release_commit(source, request, move |core, ticket| {
            core.commit_simulation_reset(ticket, settlement, &outcome, world_verified)
        });
        Ok(Outcome::Pending)
    }

    fn check_simulation_cancel(&self, end: Instant) -> io::Result<Instant> {
        let gate = self.gate.lock().unwrap();
        let now = Instant::now();
        if !gate.admitting || now >= end {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(now)
    }

    fn finish_simulation_denial(
        self: &Arc<Self>,
        source: &str,
        request: &Request,
        reason: &'static str,
    ) -> io::Result<Outcome> {
        let denied = Outcome::Denied(reason.into());
        if self
            .settle_release(Some((source, request)), denied.clone())
            .is_ok()
        {
            return Ok(denied);
        }
        self.retry_release_commit(source, request, move |core, ticket| {
            core.settle_release(Some(ticket), denied.clone()).map(drop)
        });
        Ok(Outcome::Pending)
    }

    fn reserve_simulation_cancel(
        &self,
        source: &str,
        grant: u64,
        generation: u64,
        session_end: Instant,
    ) -> Result<ResetReservation<'_>, &'static str> {
        let mut gate = self.gate.lock().unwrap();
        if !gate.admitting || Instant::now() >= session_end {
            return Err("explicit simulation cancellation admission expired");
        }
        if gate.reset_reserved {
            return Err("another simulation cancellation owns the physical scope");
        }
        let owner_matches = |owner: &Owner| {
            owner.source == source && owner.grant == grant && owner.device == Some(generation)
        };
        let until = match &gate.phase {
            Gate::Open(owner)
            | Gate::Closing {
                owner,
                successor: None,
                ..
            }
            | Gate::Settling {
                owner,
                successor: None,
                ..
            }
            | Gate::AwaitingHandoff {
                owner,
                successor: None,
                ..
            } if owner_matches(owner) => owner.authorized_until(),
            Gate::Free | Gate::ResetRequired => {
                gate.last_handback
                    .filter(|last| last.grant == grant && last.generation == generation)
                    .ok_or("original simulation generation no longer owns the world")?;
                gate.resetting.handback_authority()
            }
            _ => return Err("original simulation generation no longer owns the world"),
        }
        .ok_or("original simulation authorization expired")?;
        let end = self
            .instant_at(until)
            .ok_or("invalid original simulation authorization")?
            .min(session_end);
        let now = Instant::now();
        if now >= end {
            return Err("original simulation authorization expired");
        }
        let protection_end = self
            .protection_end(now)
            .map_err(|_| "invalid simulation protection budget")?;
        gate.invalidate_standby()?;
        gate.reset_reserved = true;
        let fence_on_entry = match &gate.phase {
            Gate::Free | Gate::ResetRequired => {
                gate.phase = Gate::ResetReserved;
                false
            }
            Gate::Open(owner) => {
                let owner = owner.clone();
                if gate
                    .powered_handoff
                    .is_some_and(|reservation| reservation.predecessor == owner.grant)
                {
                    gate.powered_handoff = None;
                }
                let check = StopCheck::claim(&owner.stop_check);
                self.close_gate(&mut gate.phase, &owner, None, false);
                if let Some(check) = check {
                    gate.phase = Gate::ResetReserved;
                    gate.resetting.set(Resetting {
                        grant,
                        owner: Some(owner),
                        authority_until: until,
                        _check: Some(check),
                    });
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        Ok(ResetReservation {
            gate: &self.gate,
            authority_until: until,
            end,
            protection_end,
            fence_on_entry,
        })
    }

    fn reserve_simulation_reset(
        &self,
        source: &str,
        grant: u64,
        generation: u64,
        end: Instant,
        authority_until: u64,
    ) -> Result<(bool, bool), &'static str> {
        loop {
            let mut gate = self.gate.lock().unwrap();
            if Instant::now() >= end || !gate.admitting {
                return Err("explicit simulation cancellation admission expired");
            }
            let matches = |owner: &Owner| {
                owner.grant == grant && owner.device == Some(generation) && owner.source == source
            };
            if let Gate::AwaitingHandoff {
                owner,
                evidence,
                fenced,
                successor: None,
                durable: false,
            } = &gate.phase
                && matches(owner)
                && !owner.stop_check.load(Ordering::Acquire)
            {
                // Automatic protection has no Release ticket. Its captured
                // result still has to commit before a reset can replace it.
                let owner = owner.clone();
                let protection = Protection {
                    fenced: *fenced,
                    outcome: Arc::clone(evidence),
                    claimed: false,
                    check: None,
                    finish_claim_after_publish: true,
                };
                drop(gate);
                if self.settle_protection(&owner, protection, None).is_err() {
                    std::thread::sleep(
                        Duration::from_millis(20)
                            .min(end.saturating_duration_since(Instant::now())),
                    );
                }
                continue;
            }
            let ready = match &gate.phase {
                Gate::ResetReserved if !gate.resetting.is_active() => {
                    if !gate
                        .last_handback
                        .is_some_and(|last| last.grant == grant && last.generation == generation)
                    {
                        return Err("original simulation generation no longer owns the world");
                    }
                    gate.resetting.set(Resetting {
                        grant,
                        owner: None,
                        authority_until,
                        _check: None,
                    });
                    return Ok((true, false));
                }
                Gate::AwaitingHandoff {
                    owner,
                    fenced,
                    successor: None,
                    durable,
                    ..
                } if matches(owner) => {
                    if *durable && !*fenced {
                        return Err("original simulation writer was not fenced");
                    }
                    (*durable).then_some(owner)
                }
                Gate::Closing {
                    owner,
                    successor: None,
                    ..
                }
                | Gate::Settling {
                    owner,
                    successor: None,
                    ..
                } if matches(owner) => None,
                _ => return Err("original simulation generation no longer owns the world"),
            };
            if let Some(owner) = ready
                && let Some(check) = StopCheck::claim(&owner.stop_check)
            {
                let owner = owner.clone();
                self.close_gate(&mut gate.phase, &owner, None, true);
                gate.phase = Gate::ResetReserved;
                gate.resetting.set(Resetting {
                    grant,
                    owner: Some(owner),
                    authority_until,
                    _check: Some(check),
                });
                return Ok((true, true));
            }
            drop(gate);
            std::thread::sleep(
                Duration::from_millis(1).min(end.saturating_duration_since(Instant::now())),
            );
        }
    }

    fn commit_simulation_reset(
        &self,
        ticket: (&str, &Request),
        settlement: Option<GrantSettlement>,
        outcome: &Arc<Outcome>,
        world_verified: Option<bool>,
    ) -> io::Result<()> {
        let Outcome::Closed {
            grant,
            device_generation: Some(generation),
            handed_back,
            ..
        } = &**outcome
        else {
            unreachable!("simulation reset always has a generation");
        };
        self.record.settle_current(
            Some(ticket),
            None,
            || (Arc::clone(outcome), settlement),
            |_, _, durable, _| {
                if !durable {
                    return;
                }
                let mut gate = self.gate.lock().unwrap();
                let mut reset = gate.resetting.take().expect("reset owns the gate");
                gate.reset_reserved = false;
                debug_assert_eq!(reset.grant, *grant);
                let owner = reset.owner.take();
                let authority_until = Some(reset.authority_until);
                if let Some(verified) = world_verified {
                    gate.reset_required = !verified;
                }
                gate.phase = match (owner, handed_back) {
                    (Some(owner), false) => Gate::AwaitingHandoff {
                        owner,
                        fenced: settlement.unwrap().generation_fenced,
                        evidence: Arc::clone(outcome),
                        successor: None,
                        durable: true,
                    },
                    (_, true) => {
                        gate.last_handback = Some(Handback {
                            grant: *grant,
                            generation: *generation,
                        });
                        gate.resetting.set_handback_authority(authority_until);
                        Gate::Free
                    }
                    (None, false) if gate.reset_required => Gate::ResetRequired,
                    (None, false) => Gate::Free,
                };
            },
        )?;
        Ok(())
    }
}
