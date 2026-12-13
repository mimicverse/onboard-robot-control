// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

impl<B: Device> Core<B> {
    pub(crate) fn release(
        self: &Arc<Self>,
        session: &SessionSource,
        socket: &UnixStream,
        number: u64,
        target: &ReleaseTarget,
        request: &Request,
    ) -> io::Result<Outcome> {
        let source = session.identity.as_str();
        let key = (source.to_owned(), number);
        // Only requests awaiting durable completion live here. A SQLite writer cannot
        // delay the physical fence, and a concurrent conflicting retry cannot trigger it.
        {
            let mut pending = self.releasing.lock().unwrap();
            let operation = Operation {
                kind: OperationKind::Release,
                number,
            };
            if let Some((_, out)) = self.record.find(source, operation, Some(request))? {
                return Ok(out);
            }
            if let Some(prior) = pending.get(&key) {
                if prior != target {
                    return Ok(Outcome::Conflict);
                }
                if !self.bounded_simulation_release(session, target) {
                    return Ok(Outcome::Pending);
                }
                // The first request owns registration. A duplicate observes its
                // WAL receipt without restarting the physical check.
                drop(pending);
                let end = self.protection_end(Instant::now())?;
                let reader = Readback::register(socket, &self.record.waiters, end)?;
                loop {
                    reader.check_active()?;
                    if let Some((_, out)) =
                        self.record
                            .lookup(source, operation, Some(request), Some(&reader))?
                    {
                        return Ok(out);
                    }
                    reader.wait_for_change()?;
                }
            }
            pending.insert(key.clone(), target.clone());
        }
        if let ReleaseTarget::CancelLocomotion(grant) = target
            && let Some(result) = self.try_cancel_simulation(session, *grant, request)
        {
            // A worker owns the reservation if only the final WAL write remains.
            if !matches!(&result, Ok(Outcome::Pending)) {
                self.releasing.lock().unwrap().remove(&key);
            }
            return result;
        }
        let mut retrying = false;
        let result = (|| {
            let ticket = Some((source, request));
            let out = loop {
                let Some((grant, record)) = self.record.grant(source, target)? else {
                    break Outcome::NotFound;
                };
                if matches!(
                    record,
                    Outcome::Closed {
                        handed_back: true,
                        ..
                    } | Outcome::ManualLocomotionTransferred { .. }
                        | Outcome::Denied(_)
                ) {
                    break record;
                }
                let (owner, transferred) = {
                    let gate = self.gate.lock().unwrap();
                    let current = gate.owner();
                    let owner = current
                        .filter(|o| o.grant == grant && o.source == source)
                        .cloned();
                    let transferred = current
                        .is_some_and(|o| o.powered_from.is_some_and(|old| old.grant == grant));
                    (owner, transferred)
                };
                if transferred {
                    break self.record.closed_or_pending(source, grant)?;
                }
                if let Some(o) = owner {
                    if o.connection.is_some()
                        && let DeviceBinding::Body(body) = &self.binding.config.device
                        && let Some(budget) = body.stop_confirmation.cancel_settlement_max_wait
                        && let Some(generation) = o.device
                        && match target {
                            ReleaseTarget::Grant(_) => {
                                self.body_cancel_reset.is_configured()
                                    && session.skill
                                    && o.scheduler.as_ref().is_some_and(|stream| stream.manual())
                                    // Automatic protection commits the stop on the acquisition,
                                    // including when no ordinary Release has been issued yet.
                                    && matches!(record, Outcome::Closed {
                                        grant: id, device_generation: Some(device),
                                        handed_back: false, ..
                                    } if id == grant && device == generation)
                            }
                            ReleaseTarget::CancelLocomotion(_) => {
                                self.body_handback.is_some()
                                    && self.record.failed_cancel(source, grant, generation)?
                            }
                            ReleaseTarget::Application(_) => false,
                        }
                        && self.defer_stop_check(&o, request, budget)?
                    {
                        return Ok(Outcome::Pending);
                    }
                    if self.body_cancel_reset.is_configured() {
                        let (outcome, pending_commit) =
                            self.close_simulation_release(&o, source, request)?;
                        retrying = pending_commit;
                        return Ok(outcome);
                    }
                    return self.close(&o, ticket);
                }
                if matches!(record, Outcome::Pending) {
                    if !matches!(target, ReleaseTarget::Application(_)) {
                        break Outcome::NotFound;
                    }
                    let withdrawn = Self::withdrawn(grant);
                    if self.record.finish_unclaimed(grant, &withdrawn, || {
                        self.gate.lock().unwrap().withdraw_unclaimed(grant)
                    })? {
                        break withdrawn;
                    }
                    continue;
                }
                // A completed handback removes the owner only after its
                // result commits. The read before the gate can predate it.
                let (_, current) = self
                    .record
                    .grant(source, &ReleaseTarget::Grant(grant))?
                    .ok_or_else(|| invalid("missing original grant"))?;
                break match current {
                    Outcome::Closed { .. }
                    | Outcome::ManualLocomotionTransferred { .. }
                    | Outcome::Denied(_) => current,
                    _ => return Err(io::Error::other("grant lost its owner before settlement")),
                };
            };
            match self.settle_release(ticket, out.clone()) {
                Err(_) if self.body_cancel_reset.is_configured() => {
                    self.retry_release_commit(source, request, move |core, ticket| {
                        core.settle_release(Some(ticket), out.clone()).map(drop)
                    });
                    retrying = true;
                    Ok(Outcome::Pending)
                }
                result => result,
            }
        })();
        if !retrying {
            self.releasing.lock().unwrap().remove(&key);
        }
        result
    }

    pub(crate) fn defer_stop_check(
        self: &Arc<Self>,
        owner: &Owner,
        request: &Request,
        budget: Duration,
    ) -> io::Result<bool> {
        let end = Instant::now()
            .checked_add(budget)
            .ok_or_else(|| invalid("invalid explicit stop settlement budget"))?;
        let (check, previous, durable) = {
            let mut gate = self.gate.lock().unwrap();
            let Gate::AwaitingHandoff {
                owner: current,
                fenced: true,
                evidence,
                successor: None,
                durable,
            } = &gate.phase
            else {
                return Ok(false);
            };
            if !gate.admitting
                || !current.same_generation(owner)
                || !matches!(
                    &**evidence,
                    Outcome::Closed {
                        handed_back: false,
                        ..
                    }
                )
            {
                return Ok(false);
            }
            let Some(check) = StopCheck::claim(&current.stop_check) else {
                return Ok(false);
            };
            let previous = Arc::clone(evidence);
            let durable = *durable;
            self.close_gate(&mut gate.phase, owner, None, true);
            (check, previous, durable)
        };
        if let Err(error) =
            self.settle_protection(owner, Protection::pending(), Some((&owner.source, request)))
        {
            let mut gate = self.gate.lock().unwrap();
            if matches!(&gate.phase, Gate::Closing { owner: current, .. } if current.same_generation(owner))
            {
                gate.phase = Gate::AwaitingHandoff {
                    owner: owner.clone(),
                    evidence: previous,
                    successor: None,
                    fenced: true,
                    durable,
                };
            }
            return Err(error);
        }

        // One bounded stop check continues independently of the requesting peer.
        // The original release stays queryable after the requesting peer closes.
        let core = Arc::clone(self);
        let owner = owner.clone();
        self.gate.lock().unwrap().operations += 1;
        self.spawn_worker(move || {
            let _operation = OperationInFlight(&core.gate);
            let mut protection =
                core.stop_with_claim(&owner, true, Ok(end), true, StopMode::Recover, check);
            protection.finish_claim_after_publish = false;
            // Retry only the WAL commit. The stored outcome contains the
            // result from the original window, even after that window ends.
            core.retry_ledger_write_here("deferred protection commit", |core| {
                core.commit_protection(&owner, &mut protection, None)
                    .map(drop)
            });
        });
        Ok(true)
    }

    pub(crate) fn withdrawn(grant: u64) -> Outcome {
        Outcome::Closed {
            grant,
            device_generation: None,
            handed_back: true,
            world_reset_verified: false,
            evidence: "application withdrawn before device acquisition".into(),
        }
    }

    pub(crate) fn publish_cancel(&self, gate: &GateState, cancelled: Option<(u64, u64)>) {
        if let Some((grant, generation)) = cancelled
            && gate
                .last_handback
                .is_some_and(|last| last.grant == grant && last.generation == generation)
            && gate.owner().is_none_or(|owner| owner.grant == grant)
            && let Some(notice) = &self.body_handback
        {
            notice.publish(generation);
        }
    }

    pub(crate) fn settle_release(
        &self,
        ticket: Option<(&str, &Request)>,
        outcome: Outcome,
    ) -> io::Result<Outcome> {
        let Some(ticket) = ticket else {
            return Ok(outcome);
        };
        self.record
            .settle_current(
                Some(ticket),
                None,
                || (Arc::new(outcome), None),
                |_, _, _, cancelled| {
                    if cancelled.is_some() {
                        self.publish_cancel(&self.gate.lock().unwrap(), cancelled);
                    }
                },
            )
            .map(Arc::unwrap_or_clone)
    }

    pub(crate) fn close_gate(
        &self,
        gate: &mut Gate,
        owner: &Owner,
        successor: Option<&Owner>,
        fenced: bool,
    ) {
        if let Gate::Open(current) = gate
            && current.same_generation(owner)
            && let Some((started, until)) = current.teaching_window
            && let Some((period, _)) = self.binding.config.modes[current.mode].teaching()
        {
            let ended = Instant::now();
            let required = teaching_capture::required_samples(started, until, ended, period);
            self.feed.teaching_ended(current.grant, ended, required);
        }
        *gate = Gate::Closing {
            owner: owner.clone(),
            successor: successor.cloned(),
            fenced,
        };
        if let Some(stream) = &owner.scheduler {
            stream.close();
        }
        if let Some(timer) = &owner.expiration {
            timer.cancel();
        }
    }

    pub(crate) fn protection_end(&self, started: Instant) -> io::Result<Instant> {
        started
            .checked_add(self.binding.config.protection_budget)
            .ok_or_else(|| invalid("invalid protection budget"))
    }

    pub(crate) fn plan_close(&self, owner: &Owner, release: bool, started: Instant) -> ClosePlan {
        self.plan_close_before(owner, release, started, None)
    }

    pub(crate) fn plan_close_before(
        &self,
        owner: &Owner,
        release: bool,
        started: Instant,
        deadline: Option<Instant>,
    ) -> ClosePlan {
        let mut gate = match self.gate.try_lock() {
            Ok(gate) => gate,
            Err(_) if owner.device.is_some() => {
                // A captured owner can protect only its original device
                // generation. Publishing the result still uses the Core gate.
                if let Some(stream) = &owner.scheduler {
                    stream.close();
                }
                let mode = owner.recovery_stop.unwrap_or(StopMode::Normal);
                let mut result =
                    self.protect_device_before(owner, false, started, false, mode, deadline);
                if let Ok(mut gate) = self.gate.try_lock() {
                    self.publish_protection(&mut gate, owner, &mut result);
                }
                return ClosePlan::Protected(owner.clone(), result);
            }
            // An opening application without a device generation has no
            // physical work to protect. Order its cancellation in the gate.
            Err(_) => self.gate.lock().unwrap(),
        };
        let interrupted_handoff = gate
            .powered_handoff
            .is_some_and(|reservation| reservation.predecessor == owner.grant);
        if interrupted_handoff {
            gate.powered_handoff = None;
        }
        let Some(current) = gate.owner().filter(|o| o.grant == owner.grant) else {
            return ClosePlan::Finished;
        };
        let fenced = match gate.phase {
            Gate::Closing { .. }
            | Gate::Settling { .. }
            | Gate::ResetReserved
            | Gate::AwaitingHandoff {
                successor: Some(_), ..
            } => return ClosePlan::Pending(current.clone()),
            Gate::AwaitingHandoff { .. } if current.stop_check.load(Ordering::Acquire) => {
                return ClosePlan::Pending(current.clone());
            }
            Gate::AwaitingHandoff { .. } if !release && gate.admitting => {
                return ClosePlan::Finished;
            }
            Gate::AwaitingHandoff { fenced, .. } => fenced,
            _ => false,
        };
        let current = current.clone();
        if let Gate::AwaitingHandoff { evidence, .. } = &gate.phase
            && matches!(
                &**evidence,
                Outcome::Closed {
                    handed_back: true,
                    ..
                }
            )
        {
            // Keep the physical confirmation visible until the existing
            // settlement path retries the write.
            return ClosePlan::Protected(
                current,
                Protection {
                    outcome: Arc::clone(evidence),
                    fenced,
                    claimed: true,
                    check: None,
                    finish_claim_after_publish: true,
                },
            );
        }
        self.close_gate(&mut gate.phase, &current, None, fenced);
        drop(gate);
        if current.device.is_some()
            || (release && current.connection.is_none() && B::RECOVER_WITHOUT_GENERATION)
        {
            let mode = current.recovery_stop.unwrap_or(if interrupted_handoff {
                StopMode::InterruptedHandoff {
                    candidate_successor: current
                        .device
                        .and_then(|generation| generation.checked_add(1)),
                }
            } else if release {
                StopMode::Recover
            } else {
                StopMode::Normal
            });
            let result = self.protect_before(&current, fenced, started, mode, deadline);
            ClosePlan::Protected(current, result)
        } else {
            ClosePlan::Pending(current)
        }
    }

    pub(crate) fn close(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
    ) -> io::Result<Outcome> {
        self.close_at(owner, ticket, Instant::now())
    }

    pub(crate) fn close_before(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
        deadline: Instant,
    ) -> io::Result<Outcome> {
        let mut plan =
            self.plan_close_before(owner, ticket.is_some(), Instant::now(), Some(deadline));
        self.settle_close_plan(owner, ticket, &mut plan)
    }

    pub(crate) fn close_at(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
        started: Instant,
    ) -> io::Result<Outcome> {
        let mut plan = self.plan_close_before(owner, ticket.is_some(), started, None);
        self.settle_close_plan(owner, ticket, &mut plan)
    }

    pub(crate) fn settle_close_plan(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
        plan: &mut ClosePlan,
    ) -> io::Result<Outcome> {
        let out = match plan {
            ClosePlan::Protected(owner, protection) => {
                return self.commit_protection(owner, protection, ticket);
            }
            ClosePlan::Finished => self.record.closed_or_pending(&owner.source, owner.grant)?,
            ClosePlan::Pending(current) if ticket.is_some() => {
                return self.settle_protection(current, Protection::pending(), ticket);
            }
            ClosePlan::Pending(_) => Outcome::Pending,
        };
        self.settle_release(ticket, out)
    }

    pub(crate) fn protect(
        &self,
        owner: &Owner,
        fenced: bool,
        started: Instant,
        mode: StopMode,
    ) -> Protection {
        self.protect_before(owner, fenced, started, mode, None)
    }

    fn protect_before(
        &self,
        owner: &Owner,
        fenced: bool,
        started: Instant,
        mode: StopMode,
        deadline: Option<Instant>,
    ) -> Protection {
        let mut protection =
            self.protect_device_before(owner, fenced, started, true, mode, deadline);
        if let Ok(mut gate) = self.gate.try_lock() {
            self.publish_protection(&mut gate, owner, &mut protection);
        }
        protection
    }

    fn protect_device_before(
        &self,
        owner: &Owner,
        fenced: bool,
        started: Instant,
        claimed: bool,
        mode: StopMode,
        deadline: Option<Instant>,
    ) -> Protection {
        let Some(check) = StopCheck::claim(&owner.stop_check) else {
            return Protection::pending();
        };
        let end = self
            .protection_end(started)
            .map(|budget| deadline.map_or(budget, |cap| budget.min(cap)));
        self.stop_with_claim(owner, fenced, end, claimed, mode, check)
    }

    fn stop_with_claim(
        &self,
        owner: &Owner,
        mut fenced: bool,
        end: io::Result<Instant>,
        claimed: bool,
        mode: StopMode,
        check: StopCheck,
    ) -> Protection {
        let result = (|| {
            let end = end?;
            let evidence = B::stop(self, owner, end, &mut fenced, mode)?;
            if Instant::now() > end {
                return Err(invalid("handoff evidence missed deadline"));
            }
            Ok(evidence)
        })();
        let outcome = Outcome::Closed {
            grant: owner.grant,
            device_generation: owner.device,
            handed_back: result.is_ok(),
            world_reset_verified: false,
            evidence: {
                let handoff = match result {
                    Ok(evidence) => evidence.into(),
                    Err(error) => error.to_string(),
                };
                match owner.opening_failure {
                    Some(failure) => format!("{failure}. {handoff}"),
                    None => handoff,
                }
            },
        };
        Protection {
            outcome: Arc::new(outcome),
            fenced,
            claimed,
            check: Some(check),
            // Keep an ordinary simulation stop's receipt ordered before any
            // explicit reset can publish a different outcome for this grant.
            finish_claim_after_publish: !self.body_cancel_reset.is_configured(),
        }
    }

    fn publish_protection(&self, gate: &mut GateState, owner: &Owner, protection: &mut Protection) {
        let Protection {
            outcome,
            fenced,
            claimed,
            check,
            finish_claim_after_publish,
        } = protection;
        let stopped = matches!(
            &**outcome,
            Outcome::Closed {
                handed_back: true,
                ..
            }
        );
        if check.is_none() && !stopped {
            return;
        }
        let (successor, prior_fence) = match &mut gate.phase {
            Gate::Isolated if *claimed => (None, false),
            Gate::Opening(current) | Gate::Open(current) if current.same_generation(owner) => {
                self.close_gate(&mut gate.phase, owner, None, false);
                (None, false)
            }
            Gate::Closing {
                owner: current,
                successor,
                fenced: prior_fence,
            } if current.same_generation(owner) => (successor.take(), *prior_fence),
            Gate::AwaitingHandoff {
                owner: current,
                fenced: previous_fence,
                successor,
                evidence,
                ..
            } if current.same_generation(owner)
                && (stopped
                    || (check.is_some()
                        && !matches!(
                            &**evidence,
                            Outcome::Closed {
                                handed_back: true,
                                ..
                            }
                        ))) =>
            {
                (successor.take(), *previous_fence)
            }
            _ => return,
        };
        // Confirmed stop still occupies the scope until this evidence is durable.
        gate.phase = if stopped {
            Gate::Settling {
                owner: owner.clone(),
                evidence: Arc::clone(outcome),
                successor,
            }
        } else {
            Gate::AwaitingHandoff {
                owner: owner.clone(),
                fenced: prior_fence || *fenced,
                evidence: Arc::clone(outcome),
                successor,
                durable: false,
            }
        };
        // A deferred cancellation owns its attempt through the original
        // receipt's commit. Later retries must join that receipt first.
        if *finish_claim_after_publish {
            check.take();
        }
    }

    pub(crate) fn settle_protection(
        &self,
        owner: &Owner,
        mut protection: Protection,
        ticket: Option<(&str, &Request)>,
    ) -> io::Result<Outcome> {
        self.commit_protection(owner, &mut protection, ticket)
    }

    pub(crate) fn commit_protection(
        &self,
        owner: &Owner,
        protection: &mut Protection,
        ticket: Option<(&str, &Request)>,
    ) -> io::Result<Outcome> {
        self.publish_protection(&mut self.gate.lock().unwrap(), owner, protection);
        // Withdrawal can start while the Acquire has yet to publish its
        // device generation. A read-only join still belongs to that grant.
        let joins_grant = owner.device.is_none() && *protection.outcome == Outcome::Pending;
        let matches_owner = |current: &Owner| {
            current.same_generation(owner) || (joins_grant && current.grant == owner.grant)
        };
        let outcome = self.record.settle_current(
            ticket,
            owner.powered_transfer().as_ref(),
            || {
                let mut gate = self.gate.lock().unwrap();
                if let Gate::AwaitingHandoff {
                    owner: current,
                    evidence,
                    successor,
                    ..
                } = &mut gate.phase
                    && matches_owner(current)
                    && matches!(
                        &**evidence,
                        Outcome::Closed {
                            handed_back: true,
                            ..
                        }
                    )
                {
                    // A failed commit retains the same confirmation. A joined
                    // writer can commit it and advance the original closing.
                    gate.phase = Gate::Settling {
                        owner: current.clone(),
                        evidence: Arc::clone(evidence),
                        successor: successor.take(),
                    };
                }
                match &gate.phase {
                    Gate::Settling {
                        owner: current,
                        evidence,
                        ..
                    } if matches_owner(current) => (
                        Arc::clone(evidence),
                        Some(GrantSettlement {
                            id: owner.grant,
                            generation_fenced: true,
                        }),
                    ),
                    Gate::AwaitingHandoff {
                        owner: current,
                        evidence,
                        fenced,
                        durable,
                        ..
                    } if matches_owner(current)
                        && (Arc::ptr_eq(evidence, &protection.outcome)
                            || current.can_join_failed_stop(evidence, *durable)) =>
                    {
                        (
                            Arc::clone(evidence),
                            (!*durable && (*fenced || **evidence != Outcome::Pending)).then_some(
                                GrantSettlement {
                                    id: owner.grant,
                                    generation_fenced: *fenced,
                                },
                            ),
                        )
                    }
                    Gate::Closing {
                        owner: current,
                        fenced: true,
                        ..
                    } if matches_owner(current) => (
                        Arc::new(Outcome::Pending),
                        Some(GrantSettlement {
                            id: owner.grant,
                            generation_fenced: true,
                        }),
                    ),
                    _ => (Arc::new(Outcome::Pending), None),
                }
            },
            |outcome, written_fence, durable, cancelled| {
                let Some(written_fence) = written_fence else {
                    if cancelled.is_some() {
                        self.publish_cancel(&self.gate.lock().unwrap(), cancelled);
                    }
                    return;
                };
                let mut gate = self.gate.lock().unwrap();
                if let Gate::Settling {
                    owner: current,
                    evidence,
                    successor,
                    ..
                } = &mut gate.phase
                    && Arc::ptr_eq(evidence, outcome)
                {
                    let successor = successor.take();
                    if durable {
                        if let Outcome::Closed {
                            grant,
                            handed_back: true,
                            device_generation: Some(generation),
                            ..
                        } = &**outcome
                            && current.device == Some(*generation)
                        {
                            let authority_until = current.authorized_until();
                            gate.last_handback = Some(Handback {
                                grant: *grant,
                                generation: *generation,
                            });
                            gate.resetting.set_handback_authority(authority_until);
                            self.publish_cancel(&gate, cancelled);
                        }
                        gate.phase = if gate.reset_reserved {
                            debug_assert!(successor.is_none());
                            Gate::ResetReserved
                        } else if gate.reset_required {
                            debug_assert!(successor.is_none());
                            Gate::ResetRequired
                        } else {
                            successor.map_or(Gate::Free, Gate::Opening)
                        };
                    } else {
                        gate.phase = Gate::AwaitingHandoff {
                            owner: current.clone(),
                            fenced: true,
                            evidence: Arc::clone(outcome),
                            successor,
                            durable: false,
                        };
                    }
                } else if let Gate::AwaitingHandoff {
                    evidence,
                    fenced,
                    durable: saved,
                    ..
                } = &mut gate.phase
                    && Arc::ptr_eq(evidence, outcome)
                    && **evidence != Outcome::Pending
                {
                    // Another protector can add a fence while this writer
                    // commits the stopped-read result it already selected.
                    *saved = durable && (!*fenced || written_fence);
                }
            },
        )?;
        if *outcome == Outcome::Pending
            && let Some((source, request @ Request::Release { number, .. })) = ticket
        {
            let operation = Operation {
                kind: OperationKind::Release,
                number: *number,
            };
            if let Some((_, saved)) = self.record.find(source, operation, Some(request))? {
                return Ok(saved);
            }
        }
        Ok(Arc::unwrap_or_clone(outcome))
    }
}
