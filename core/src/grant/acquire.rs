// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;
use crate::{
    actuation::PoweredHandoffContext, body::BodyFrame, device::Acquired, policy::Tracking,
};

pub(crate) struct PreparedAcquisition {
    pub(crate) end: Instant,
    pub(crate) owner: Owner,
    peer: Option<UnixStream>,
    expiration: Arc<Expiration>,
    binding: String,
    pub(crate) mode: String,
    resources: Vec<String>,
}

pub(crate) type PreparedDevice<'a> = (Acquired, Vec<Tracking>, Option<BodyFrame<'a>>);

impl<B: Device> Core<B> {
    pub(crate) fn visible_grant(&self, source: &str, outcome: Outcome) -> io::Result<Outcome> {
        let grant = match outcome {
            Outcome::Granted { grant, .. } | Outcome::ManualLocomotionGranted { grant, .. } => {
                grant
            }
            _ => return Ok(outcome),
        };
        let admitted = self
            .gate
            .lock()
            .unwrap()
            .owner()
            .filter(|owner| owner.grant == grant)
            .map(|owner| owner.admitted);
        match admitted {
            Some(true) => Ok(outcome),
            Some(false) => Ok(Outcome::Pending),
            // The device can already belong to its successor while the
            // previous grant is waiting for the transfer receipt.
            None => self.record.closed_or_pending(source, grant),
        }
    }

    pub(crate) fn acquire(
        self: &Arc<Self>,
        source: &SessionSource,
        connection: Connection<'_>,
        grant: u64,
        req: Request,
    ) -> io::Result<Outcome> {
        let mut prepared = match self.prepare_acquisition(source, connection, grant, &req) {
            Ok(prepared) => prepared,
            Err(error) => return self.deny_application(&source.identity, grant, error),
        };
        let linked = match &req {
            Request::AcquireManualLocomotionHandoff { predecessor, .. } => Some(*predecessor),
            _ => None,
        };
        if let Some(predecessor) = linked
            && let Err(error) = self.wait_powered_source(
                &prepared.owner,
                predecessor,
                connection.socket,
                prepared.end,
            )
        {
            return self.deny_application(&source.identity, grant, error);
        }
        let mut powered_previous = None;
        let predecessor = match self.record.select_unclaimed(grant, || {
            if let Some(predecessor) = linked {
                powered_previous = Some(self.reserve_powered_handoff(
                    &prepared.owner,
                    predecessor,
                    prepared.end,
                )?);
                return Ok(None);
            }
            self.reserve_scope(&prepared.owner, prepared.end)
        })? {
            Some(Ok(predecessor)) => predecessor,
            Some(Err(error)) => return self.deny_application(&source.identity, grant, error),
            None => return self.application_outcome(&source.identity, grant),
        };
        if let Some((predecessor, started)) = predecessor {
            let protection = self.protect(&predecessor, false, started, StopMode::Normal);
            let settled = self.settle_protection(&predecessor, protection, None);
            if !self.continue_takeover(&prepared.owner, settled)? {
                return self.deny_application(
                    &source.identity,
                    grant,
                    invalid("predecessor handoff could not be confirmed"),
                );
            }
        }
        if powered_previous.is_none() && !self.record.occupy(grant)? {
            self.free_scope(grant);
            return self.application_outcome(&source.identity, grant);
        }

        let mut admission_end = prepared.end;
        let mut handoff_mutated = false;
        // Let any single already-started predecessor cycle finish its device I/O cleanly
        // before locking `ordinary`, preventing AB-BA deadlock with `submit()`.
        let wait_result = if let Some(prior) = &powered_previous {
            let original_end = prior
                .authorized_until()
                .and_then(|time| self.instant_at(time))
                .unwrap_or(prepared.end);
            let startup_end = self.binding.config.modes[prepared.owner.mode]
                .tracking()
                .map(|tracking| Instant::now() + tracking.startup_timeout)
                .unwrap_or(prepared.end);
            let wait_end = prepared.end.min(original_end).min(startup_end);
            prior
                .expiration
                .as_ref()
                .unwrap()
                .wait_for_device(wait_end)
                .map_err(|error| {
                    io::Error::new(
                        error.kind(),
                        format!("Powered handoff predecessor device return: {error}"),
                    )
                })
        } else {
            Ok(())
        };
        let mut ordinary = self.ordinary.lock().unwrap();
        let handoff = powered_previous
            .as_ref()
            .map(|prior| PoweredHandoffContext::new(prior, linked));
        let device = wait_result.and_then(|()| {
            self.acquire_device(
                &mut ordinary,
                &mut prepared,
                connection,
                handoff.as_ref(),
                &mut admission_end,
                &mut handoff_mutated,
            )
        });
        let gate = self.gate.lock().unwrap();
        match device {
            Err(error) => self.handle_acquire_failure(
                gate,
                ordinary,
                source,
                prepared.owner,
                powered_previous.as_ref(),
                handoff_mutated,
                error,
            ),
            Ok(acquired) => self.commit_admitted_grant(
                gate,
                ordinary,
                source,
                prepared,
                powered_previous.is_some().then_some(admission_end),
                acquired,
            ),
        }
    }

    fn prepare_acquisition(
        &self,
        source: &SessionSource,
        connection: Connection<'_>,
        grant: u64,
        req: &Request,
    ) -> io::Result<PreparedAcquisition> {
        let (binding, mode, resources, until) =
            acquisition(req).ok_or_else(|| invalid("acquisition requires a selected mode"))?;
        let end = self.deadline(until)?;
        let now = monotonic_ns();
        if until.ns > self.binding.grant_cutoff(source, now) {
            return Err(invalid(
                "scope, mode, binding or time budget exceeds permission",
            ));
        }
        let config = &self.binding.config;
        let manual = matches!(
            req,
            Request::AcquireManualLocomotion { .. }
                | Request::AcquireManualLocomotionHandoff { .. }
        );
        let (mode_index, scope) = config
            .authorized_scope(&source.modes, binding, mode, resources)
            .ok_or_else(|| invalid("scope, mode, binding or time budget exceeds permission"))?;
        let scheduler = if let Request::AcquireManualLocomotion { modes, .. }
        | Request::AcquireManualLocomotionHandoff { modes, .. } = req
        {
            if !source.skill
                || modes.len() != 1
                || !matches!(&config.device, DeviceBinding::Body(body) if body.locomotion_session)
            {
                return Err(invalid("manual locomotion requires one authorized action"));
            }
            let tracking = config.modes[mode_index]
                .tracking()
                .filter(|mode| {
                    matches!(
                        &mode.policy.input,
                        ReferenceInput::Walk(_) | ReferenceInput::Transition(_)
                    )
                })
                .ok_or_else(|| {
                    invalid("manual locomotion requires a qualified Walk or Transition grid")
                })?;
            let slots = tracking
                .transition_schedule()
                .map_or(tracking.slots, |schedule| schedule.slots);
            if matches!(tracking.policy.input, ReferenceInput::Transition(_))
                && tracking
                    .policy
                    .evaluator
                    .support_tail_slots()
                    .is_none_or(|tail| tail > slots)
            {
                return Err(invalid("locomotion mode has no qualified terminal support"));
            }
            Some(Arc::new(tracking::Scheduler::with_manual(
                tracking,
                slots,
                self.anchor,
            )?))
        } else {
            config.modes[mode_index]
                .tracking()
                .map(|mode| tracking::Scheduler::new(mode, end, self.anchor))
                .transpose()?
                .map(Arc::new)
        };
        let owner = Owner {
            grant,
            powered_from: None,
            source: source.identity.clone(),
            principal: Some(source.principal),
            device: None,
            fence: None,
            opening_failure: None,
            admitted: false,
            until: (!manual).then(|| until.clone()),
            mode: mode_index,
            scope,
            connection: Some(connection.id),
            expiration: None,
            teaching_window: None,
            stop_check: Arc::default(),
            recovery_stop: None,
            scheduler,
        };
        let peer = matches!(self.binding.config.device, DeviceBinding::Body(_))
            .then(|| connection.socket.try_clone())
            .transpose()?;
        let expiration = Arc::new(Expiration::new(peer.is_some(), manual.then_some(until.ns))?);
        if let Some(peer) = &peer {
            let _ = expiration.peer.set(peer.try_clone()?);
        }
        Ok(PreparedAcquisition {
            end,
            owner,
            peer,
            expiration,
            binding: binding.to_owned(),
            mode: mode.to_owned(),
            resources: resources.to_vec(),
        })
    }

    fn acquire_device<'a>(
        &'a self,
        ordinary: &mut B,
        prepared: &mut PreparedAcquisition,
        connection: Connection<'_>,
        handoff: Option<&PoweredHandoffContext<'_>>,
        admission_end: &mut Instant,
        handoff_mutated: &mut bool,
    ) -> io::Result<PreparedDevice<'a>> {
        let end = prepared.end;
        if Instant::now() >= end {
            if handoff.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Powered handoff request expired before predecessor device preparation",
                ));
            }
            return Err(io::ErrorKind::TimedOut.into());
        }
        if let Some(handoff) = handoff {
            return self.acquire_powered_handoff(
                ordinary,
                prepared,
                handoff,
                connection,
                admission_end,
                handoff_mutated,
            );
        }

        let owner = &prepared.owner;
        let (prepared_tracking, body) = B::prepare(self, ordinary, owner, end)?;
        let opening = self.gate.lock().unwrap();
        if !opening.admitting
            || !matches!(&opening.phase, Gate::Opening(o) if o.grant == owner.grant)
        {
            return Err(invalid("application withdrawn before device acquisition"));
        }
        drop(opening);
        self.body_actuation
            .select_mode(ordinary, Some(prepared.mode.as_str()), end)?;
        let acquired = B::acquire(self, ordinary, owner, end)?;
        Ok((acquired, prepared_tracking, body))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_acquire_failure(
        self: &Arc<Self>,
        mut gate: MutexGuard<'_, GateState>,
        ordinary: MutexGuard<'_, B>,
        source: &SessionSource,
        owner: Owner,
        powered_previous: Option<&Owner>,
        handoff_mutated: bool,
        error: io::Error,
    ) -> io::Result<Outcome> {
        let grant = owner.grant;
        if let Some(prior) = powered_previous {
            if owner.device.is_some() {
                // The physical transfer already happened. Keep its owner and
                // stop evidence until the original WAL transaction can finish.
                gate.close_admission();
                gate.reset_required = self.body_cancel_reset.is_configured();
                let protect = matches!(&gate.phase, Gate::Opening(current) if current.same_generation(&owner));
                if protect {
                    self.close_gate(&mut gate.phase, &owner, None, false);
                }
                drop(gate);
                drop(ordinary);
                let mut protection = if protect {
                    self.protect(
                        &owner,
                        false,
                        Instant::now(),
                        StopMode::InterruptedHandoff {
                            candidate_successor: None,
                        },
                    )
                } else {
                    Protection::pending()
                };
                return match self.commit_protection(&owner, &mut protection, None) {
                    Ok(Outcome::Pending) => self.application_outcome(&source.identity, grant),
                    Ok(outcome) => Ok(outcome),
                    Err(_) => {
                        self.retry_ledger_write(move |core| {
                            core.commit_protection(&owner, &mut protection, None)
                                .map(drop)
                        });
                        Ok(Outcome::Pending)
                    }
                };
            }
            drop(gate);
            drop(ordinary);
            if let Err(abandon_error) = self.abandon_powered_handoff(prior, grant, !handoff_mutated)
            {
                eprintln!("powered handoff predecessor settlement failed: {abandon_error}");
            }
            return self.deny_application(&source.identity, grant, error);
        }
        let result = if matches!(&gate.phase, Gate::Closing { .. }) {
            Self::withdrawn(grant)
        } else {
            self.close_gate(&mut gate.phase, &owner, None, false);
            Outcome::Denied(error.to_string())
        };
        drop(gate);
        drop(ordinary);
        self.record.settle(
            None,
            &result,
            Some(GrantSettlement {
                id: grant,
                generation_fenced: false,
            }),
            false,
        )?;
        self.free_scope(grant);
        Ok(result)
    }

    fn commit_admitted_grant<'a>(
        self: &'a Arc<Self>,
        mut gate: MutexGuard<'_, GateState>,
        ordinary: MutexGuard<'_, B>,
        source: &SessionSource,
        prepared: PreparedAcquisition,
        powered_admission_end: Option<Instant>,
        (acquired, prepared_tracking, body): PreparedDevice<'a>,
    ) -> io::Result<Outcome> {
        let PreparedAcquisition {
            end,
            mut owner,
            peer,
            expiration,
            binding,
            mode,
            resources,
        } = prepared;
        let is_powered_handoff = powered_admission_end.is_some();
        let admission_end = powered_admission_end.unwrap_or(end);
        let grant = owner.grant;
        if is_powered_handoff
            && !matches!(&gate.phase, Gate::Opening(current) if current.same_generation(&owner))
        {
            // A concurrent Release already owns protection of this exact generation.
            drop(gate);
            drop(ordinary);
            return self.application_outcome(&source.identity, grant);
        }
        let device = acquired.generation;
        owner.device = Some(device);
        owner.fence = acquired.fence;
        owner.opening_failure = acquired.qualification_error;
        let result = match &owner.until {
            Some(until) => Outcome::Granted {
                grant,
                device_generation: device,
                binding,
                resources,
                mode,
                until: until.clone(),
            },
            None => Outcome::ManualLocomotionGranted {
                grant,
                device_generation: device,
                binding,
                resources,
                mode,
            },
        };
        if is_powered_handoff && Instant::now() >= admission_end {
            owner.opening_failure = Some("powered handoff admission expired");
        }
        let cancelled = owner.opening_failure.is_some()
            || !gate.admitting
            || !matches!(&gate.phase, Gate::Opening(o) if o.grant == grant)
            || Instant::now() >= admission_end
            || body
                .as_ref()
                .is_some_and(|frame| frame.lock_available().is_err());
        if cancelled {
            let started = Instant::now().min(end);
            self.close_gate(&mut gate.phase, &owner, None, false);
            drop(gate);
            drop(ordinary);
            let protection = self.protect(&owner, false, started, StopMode::Normal);
            return self.settle_protection(&owner, protection, None);
        }
        owner.expiration = Some(Arc::clone(&expiration));
        // Publish the actual device generation to the fence before waiting for durable storage.
        gate.phase = Gate::Opening(owner.clone());
        drop(gate);
        drop(ordinary);
        let timer = Arc::clone(self);
        let timer_owner = owner.clone();
        self.spawn_worker(move || {
            if let Some((started, expired)) =
                expiration.wait(end, peer.as_ref(), |ns| timer.instant_at(ns))
            {
                if expired && let Some(stream) = &timer_owner.scheduler {
                    stream.close_at(started, api::MotionEnd::Protected);
                }
                let _ = timer.close_at(&timer_owner, None, started);
            }
        });
        let published = match self.record.publish_grant(grant, &result) {
            Ok(published) => published,
            Err(error) => {
                let _ = self.close(&owner, None);
                return Err(error);
            }
        };
        let track_slots = published && !prepared_tracking.is_empty();
        if track_slots {
            self.record.begin_slots(grant);
        }
        let gate = self.gate.lock().unwrap();
        let still_opening = matches!(&gate.phase, Gate::Opening(o) if o.grant == grant);
        if !published || !gate.admitting || !still_opening {
            drop(gate);
            if still_opening {
                let _ = self.close(&owner, None);
            }
            if track_slots {
                self.record.finish_slots(grant, false);
            }
            let current = self
                .record
                .grant(&owner.source, &ReleaseTarget::Grant(grant))?
                .map(|(_, out)| out);
            return Ok(match current {
                Some(out @ Outcome::Closed { .. }) => out,
                _ => Outcome::Pending,
            });
        }
        let mut gate = gate;
        let first = self.binding.config.modes[owner.mode]
            .teaching()
            .is_some()
            .then(Instant::now);
        owner.teaching_window = first.map(|first| (first, end));
        let mut admitted_owner = owner.clone();
        admitted_owner.admitted = true;
        let activate = || {
            if Instant::now() >= admission_end {
                return false;
            }
            if admitted_owner.until.is_none() {
                let expiration = admitted_owner.expiration.as_ref().unwrap();
                let Some(open_until) = expiration.authority_until() else {
                    return false;
                };
                let authorized_until = source.until.expect("manual owner is a Skill execution");
                if !expiration.refresh_manual_cutoff(open_until, authorized_until) {
                    return false;
                }
            }
            gate.phase = Gate::Open(admitted_owner);
            true
        };
        let activated = match &body {
            Some(frame) => frame.while_available(activate) == Some(true),
            None => activate(),
        };
        if !activated {
            drop(gate);
            if track_slots {
                self.record.finish_slots(grant, false);
            }
            return self.close(&owner, None);
        }
        if !prepared_tracking.is_empty() {
            let core = Arc::clone(self);
            let tracking_owner = owner.clone();
            let startup = self.binding.config.modes[owner.mode]
                .tracking()
                .unwrap()
                .startup_timeout;
            let now = Instant::now();
            let scheduler = owner.scheduler.as_ref().unwrap();
            scheduler.start(if scheduler.manual() {
                now.checked_add(startup).unwrap_or(now)
            } else {
                now.checked_add(startup).map_or(end, |at| at.min(end))
            });
            drop(gate);
            let runner =
                self.spawn_worker(move || B::track(core, tracking_owner, prepared_tracking));
            scheduler.attach_runner(runner);
        } else {
            drop(gate);
            B::service(self, owner, end);
        }
        Ok(result)
    }

    pub(crate) fn reserve_scope(
        &self,
        owner: &Owner,
        end: Instant,
    ) -> io::Result<Option<(Owner, Instant)>> {
        let mut gate = self.gate.lock().unwrap();
        if !gate.admitting {
            return Err(invalid("ordinary admission is closed"));
        }
        if gate.reset_reserved {
            return Err(invalid("simulation cancellation owns the physical scope"));
        }
        if gate.powered_handoff.is_some() {
            return Err(invalid("powered handoff owns the physical scope"));
        }
        let now = Instant::now();
        if end <= now {
            return Err(io::ErrorKind::TimedOut.into());
        }
        match &gate.phase {
            Gate::Free => {
                gate.invalidate_standby().map_err(invalid)?;
                gate.phase = Gate::Opening(owner.clone());
                Ok(None)
            }
            Gate::Open(prior)
                if self.binding.config.modes[owner.mode]
                    .preempts
                    .contains(&self.binding.config.modes[prior.mode].name) =>
            {
                if end.duration_since(now) <= self.binding.config.protection_budget {
                    return Err(invalid(
                        "application has insufficient time for stopped handoff",
                    ));
                }
                let prior = prior.clone();
                self.close_gate(&mut gate.phase, &prior, Some(owner), false);
                Ok(Some((prior, now)))
            }
            _ => Err(invalid("physical scope is occupied")),
        }
    }

    // Only the recorded opening can continue an Acquire. Otherwise abandon
    // its reservation before a late physical result can open it.
    pub(crate) fn continue_takeover(
        &self,
        owner: &Owner,
        mut settled: io::Result<Outcome>,
    ) -> io::Result<bool> {
        let mut gate = self.gate.lock().unwrap();
        if let Gate::Settling {
            owner: prior,
            evidence,
            successor,
        } = &gate.phase
            && successor
                .as_ref()
                .is_some_and(|next| next.grant == owner.grant)
        {
            // A confirmation can arrive after the claimant selected Pending.
            // The claimant can commit it for the opening it already reserved.
            let prior = prior.clone();
            let outcome = Arc::clone(evidence);
            drop(gate);
            settled = self.settle_protection(
                &prior,
                Protection {
                    outcome,
                    fenced: true,
                    claimed: false,
                    check: None,
                    finish_claim_after_publish: true,
                },
                None,
            );
            gate = self.gate.lock().unwrap();
        }
        match &mut gate.phase {
            Gate::Opening(current) if current.grant == owner.grant => Ok(true),
            Gate::Closing { successor, .. }
            | Gate::AwaitingHandoff { successor, .. }
            | Gate::Settling { successor, .. }
                if successor
                    .as_ref()
                    .is_some_and(|next| next.grant == owner.grant) =>
            {
                *successor = None;
                settled.map(|_| false)
            }
            _ => settled.map(|_| false),
        }
    }

    pub(crate) fn application_outcome(&self, source: &str, grant: u64) -> io::Result<Outcome> {
        let outcome = self
            .record
            .grant(source, &ReleaseTarget::Grant(grant))?
            .map(|(_, out)| out)
            .ok_or_else(|| invalid("missing original application"))?;
        self.visible_grant(source, outcome)
    }

    pub(crate) fn deny_application(
        &self,
        source: &str,
        grant: u64,
        error: io::Error,
    ) -> io::Result<Outcome> {
        let denied = Outcome::Denied(error.to_string());
        if self.record.finish_unclaimed(grant, &denied, || true)? {
            Ok(denied)
        } else {
            self.application_outcome(source, grant)
        }
    }

    pub(crate) fn free_scope(&self, grant: u64) {
        let mut gate = self.gate.lock().unwrap();
        if gate.phase.owner().is_some_and(|o| o.grant == grant) {
            gate.phase = Gate::Free;
        }
    }
}
