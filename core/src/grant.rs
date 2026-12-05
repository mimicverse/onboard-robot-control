// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    Core, DeviceBinding, SessionSource,
    binding::{JointScope, ReferenceInput, invalid},
    device::{Device, Fence},
    operation_wait::{Event, poll_until},
    record::{GrantSettlement, OccupiedGrant},
    session::Connection,
    teaching_capture, tracking,
};
use onboard_robot_control_sdk::{
    self as api, Deadline, Kind, ManagedState, Operation, Outcome, ReleaseTarget, Request,
    monotonic_ns,
};
use std::{
    io,
    os::{fd::AsRawFd, unix::net::UnixStream},
    sync::{
        Arc, Mutex, MutexGuard, TryLockError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

#[cfg(test)]
#[path = "realtime_tests.rs"]
mod realtime_tests;

#[derive(Clone)]
pub struct Owner {
    pub(super) grant: u64,
    pub(super) source: String,
    pub(super) device: Option<u64>,
    pub(super) fence: Option<Fence>,
    pub(super) opening_failure: Option<&'static str>,
    pub(super) admitted: bool,
    pub(super) until: Option<Deadline>,
    pub(super) mode: usize,
    pub(super) scope: JointScope,
    pub(super) connection: Option<u64>,
    pub(super) scheduler: Option<Arc<tracking::Scheduler>>,
    pub(super) expiration: Option<Arc<Expiration>>,
    pub(super) teaching_window: Option<(Instant, Instant)>,
    stop_check: Arc<AtomicBool>,
}

impl Owner {
    pub(super) fn same_generation(&self, other: &Self) -> bool {
        self.grant == other.grant && self.device == other.device
    }

    fn can_join_failed_stop(&self, evidence: &Outcome, durable: bool) -> bool {
        // Once the writer has committed this attempt, no worker will settle
        // a new Pending receipt against it, even if the claim has yet to drop.
        matches!(
            evidence,
            Outcome::Closed {
                handed_back: false,
                ..
            }
        ) && (durable || !self.stop_check.load(Ordering::Acquire))
    }

    pub(super) fn authorized_until(&self) -> Option<u64> {
        self.until
            .as_ref()
            .map(|until| until.ns)
            .or_else(|| self.expiration.as_ref()?.authority_until())
    }

    fn live(&self) -> bool {
        self.authorized_until()
            .is_some_and(|until| until > monotonic_ns())
    }
}

/// One lifetime observer per grant. Fleet protection can also wait for
/// a discrete command to return its device owner, without waiting on SQLite.
pub(super) struct Expiration {
    cancelled: AtomicBool,
    manual_cutoff: Option<AtomicU64>,
    wake: Event,
    device_idle: Option<Event>,
}

impl Expiration {
    fn new(watch_peer: bool, manual_open_until: Option<u64>) -> io::Result<Self> {
        Ok(Self {
            cancelled: false.into(),
            manual_cutoff: manual_open_until.map(AtomicU64::new),
            wake: Event::new()?,
            device_idle: watch_peer.then(|| Event::with_counter(1)).transpose()?,
        })
    }

    pub(super) fn authority_until(&self) -> Option<u64> {
        let ns = self.manual_cutoff.as_ref()?.load(Ordering::Acquire);
        (ns != 0).then_some(ns)
    }

    fn replace_manual_cutoff(&self, current: u64, next: u64) -> bool {
        self.manual_cutoff.as_ref().is_some_and(|cutoff| {
            cutoff
                .compare_exchange(current, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        })
    }

    pub(super) fn claim_manual_cutoff(&self, current: u64) -> bool {
        if !self.replace_manual_cutoff(current, 0) {
            return false;
        }
        self.wake.notify();
        true
    }

    fn refresh_manual_cutoff(&self, current: u64, next: u64) -> bool {
        if current <= monotonic_ns() || !self.replace_manual_cutoff(current, next) {
            return false;
        }
        self.wake.notify();
        true
    }

    fn wait(
        &self,
        opening_end: Instant,
        peer: Option<&UnixStream>,
        timestamp: impl Fn(u64) -> Option<Instant>,
    ) -> Option<(Instant, bool)> {
        let mut descriptors = [
            event_descriptor(&self.wake),
            peer.map_or(
                libc::pollfd {
                    fd: -1,
                    events: 0,
                    revents: 0,
                },
                Connection::peer,
            ),
        ];
        loop {
            let authority = self.authority_until();
            if self.manual_cutoff.is_some() && authority.is_none() {
                // The runner already owns protection for this cutoff.
                return None;
            }
            let end =
                authority.map_or(opening_end, |ns| timestamp(ns).unwrap_or_else(Instant::now));
            let ready = poll_until(&mut descriptors, end);
            if self.cancelled.load(Ordering::Acquire) {
                return None;
            }
            match ready {
                Ok(true) if descriptors[1].revents == 0 && descriptors[0].revents != 0 => {
                    if self.wake.try_take().is_err() {
                        return Some((Instant::now().min(end), false));
                    }
                }
                // Claim the same cutoff that was used for this wait. Once
                // claimed, a delayed renewal cannot reopen the writer.
                Ok(false) if authority.is_some_and(|ns| !self.claim_manual_cutoff(ns)) => {
                    continue;
                }
                Ok(false) => return Some((end, true)),
                _ => return Some((Instant::now().min(end), false)),
            }
        }
    }

    fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            self.wake.notify();
        }
    }

    pub(super) fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(super) fn device_io(&self) -> io::Result<DeviceIo<'_>> {
        let idle = self.device_idle.as_ref().unwrap();
        if !idle.try_take()? {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        let device = DeviceIo(idle);
        if self.cancelled.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionAborted,
                "grant is closing",
            ));
        }
        Ok(device)
    }

    pub(super) fn wait_for_device(&self, end: Instant) -> io::Result<()> {
        if let Some(idle) = &self.device_idle
            && !poll_until(&mut [event_descriptor(idle)], end)?
        {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }
}

pub(super) struct DeviceIo<'a>(&'a Event);

impl Drop for DeviceIo<'_> {
    fn drop(&mut self) {
        self.0.notify();
    }
}

fn event_descriptor(event: &Event) -> libc::pollfd {
    libc::pollfd {
        fd: event.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    }
}

pub(super) struct SubmissionAuthority {
    pub(super) generation: u64,
    pub(super) mode: usize,
    pub(super) scope: JointScope,
    pub(super) until: Option<u64>,
    pub(super) scheduler: Option<Arc<tracking::Scheduler>>,
    pub(super) expiration: Arc<Expiration>,
}

pub(super) enum Gate {
    Free,
    Opening(Owner),
    Open(Owner),
    Closing {
        owner: Owner,
        // The caller that reserved preemption owns the next opening.
        successor: Option<Owner>,
        fenced: bool,
    },
    AwaitingHandoff {
        owner: Owner,
        fenced: bool,
        evidence: Arc<Outcome>,
        successor: Option<Owner>,
        durable: bool,
    },
    Settling {
        owner: Owner,
        evidence: Arc<Outcome>,
        successor: Option<Owner>,
    },
    ResetRequired,
    ResetReserved,
    Resetting(Resetting),
    Isolated,
}
impl Gate {
    pub(super) fn owner(&self) -> Option<&Owner> {
        match self {
            Self::Opening(o)
            | Self::Open(o)
            | Self::Closing { owner: o, .. }
            | Self::Settling { owner: o, .. }
            | Self::AwaitingHandoff { owner: o, .. } => Some(o),
            Self::Resetting(reset) => reset.owner.as_ref(),
            _ => None,
        }
    }
}

pub(super) struct Resetting {
    grant: u64,
    owner: Option<Owner>,
    authority_until: u64,
    _check: Option<StopCheck>,
}

pub(super) enum ClosePlan {
    Protected(Owner, Protection),
    Pending(Owner),
    Finished,
}

pub(super) struct Protection {
    outcome: Arc<Outcome>,
    fenced: bool,
    claimed: bool,
    check: Option<StopCheck>,
    finish_claim_after_publish: bool,
}

impl Protection {
    fn pending() -> Self {
        Self {
            outcome: Arc::new(Outcome::Pending),
            fenced: false,
            claimed: false,
            check: None,
            finish_claim_after_publish: true,
        }
    }
}

/// Own the same-generation fence and stopped check as one device attempt.
/// Other callers join its result without issuing device operations.
struct StopCheck(Arc<AtomicBool>);

impl StopCheck {
    fn claim(active: &Arc<AtomicBool>) -> Option<Self> {
        active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(Arc::clone(active)))
    }
}

impl Drop for StopCheck {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub(super) struct GateState {
    pub(super) phase: Gate,
    pub(super) admitting: bool,
    pub(super) operations: usize,
    last_handback: Option<Handback>,
    reset_reserved: bool,
    reset_required: bool,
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

#[derive(Clone, Copy)]
struct Handback {
    grant: u64,
    generation: u64,
    authority_until: Option<u64>,
}

impl GateState {
    pub(super) fn new(unresolved: bool) -> Self {
        // A replacement process has no evidence of isolation merely because it restarted.
        Self {
            phase: if unresolved {
                Gate::Isolated
            } else {
                Gate::Free
            },
            admitting: true,
            operations: 0,
            last_handback: None,
            reset_reserved: false,
            reset_required: false,
        }
    }

    fn close_admission(&mut self) {
        self.admitting = false;
    }

    pub(super) fn shutdown_complete(&self) -> bool {
        (matches!(self.phase, Gate::Free) || self.can_discard_fenced_simulation())
            && !self.admitting
            && self.operations == 0
    }

    fn can_discard_fenced_simulation(&self) -> bool {
        // The explicit failure is durable and no write authority remains.
        // A stopped-read failure cannot prevent discarding this world.
        self.reset_required
            && matches!(
                self.phase,
                Gate::ResetRequired
                    | Gate::AwaitingHandoff {
                        fenced: true,
                        durable: true,
                        successor: None,
                        ..
                    }
            )
    }
}

pub(super) struct OperationInFlight<'a>(pub(super) &'a Mutex<GateState>);

impl Drop for OperationInFlight<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap().operations -= 1;
    }
}

pub(super) fn acquisition(request: &Request) -> Option<(&str, &str, &[String], &Deadline)> {
    match request {
        Request::Acquire {
            binding,
            mode,
            resources,
            until,
            ..
        } => Some((binding, mode, resources, until)),
        Request::AcquireManualLocomotion {
            binding,
            modes,
            resources,
            until,
            ..
        } => Some((binding, modes.first()?.as_str(), resources, until)),
        _ => None,
    }
}

fn simulation_profile_identity(binding: &str) -> Option<&str> {
    let (profile, world) = binding.rsplit_once('/')?;
    let valid = !profile.is_empty()
        && world.len() == 36
        && world.bytes().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => byte == b'-',
            14 => byte == b'4',
            19 => matches!(byte, b'8' | b'9' | b'a' | b'b'),
            _ => matches!(byte, b'0'..=b'9' | b'a'..=b'f'),
        });
    valid.then_some(profile)
}

impl<B: Device> Core<B> {
    pub(super) fn reconcile(&self, unresolved: Vec<OccupiedGrant>) -> io::Result<()> {
        let single_scope = unresolved.len() == 1;
        for old in unresolved {
            let Some((binding, mode, resources, until)) = acquisition(&old.request) else {
                return Err(invalid("occupied record is not an acquisition"));
            };
            let device = match old.outcome {
                Outcome::Granted {
                    device_generation, ..
                }
                | Outcome::ManualLocomotionGranted {
                    device_generation, ..
                } => Some(device_generation),
                Outcome::Closed {
                    device_generation, ..
                } => device_generation,
                _ => None,
            };
            let config = &self.binding.config;
            let same_binding = config.scope_mode(binding, mode, resources);
            // The UUID distinguishes candidates. Only a provider can verify
            // a newly created world before it is allowed to take possession.
            let new_world_candidate = self.fleet_cancel_reset.is_some()
                && binding != config.identity
                && simulation_profile_identity(binding)
                    .zip(simulation_profile_identity(&config.identity))
                    .is_some_and(|(old, current)| old == current)
                && config
                    .scope_mode(&config.identity, mode, resources)
                    .is_some();
            if single_scope
                && (same_binding.is_some() || new_world_candidate)
                && let Some(generation) = device
                && self.record.unconfirmed_simulation_reset(&old, generation)?
            {
                // The old simulation was fenced before its recorded reset.
                // The exclusive ledger prevents overlap with its old owner.
                let cutoff = if new_world_candidate {
                    self.fleet_dynamics.as_ref().and_then(|hooks| {
                        (hooks.verify_fresh_world)(&self.ordinary.lock().unwrap(), &config.identity)
                            .ok()
                    })
                } else {
                    None
                };
                let replaced = cutoff
                    .map(|end| self.record.retire_simulation_occupancy(old.id, end))
                    .transpose()?
                    .unwrap_or(false);
                let mut gate = self.gate.lock().unwrap();
                gate.phase = if replaced {
                    Gate::Free
                } else {
                    Gate::ResetRequired
                };
                gate.reset_required = !replaced;
                continue;
            }
            if single_scope
                && (device.is_some() || B::RECOVER_WITHOUT_GENERATION)
                && let Some((mode, scope)) = same_binding
            {
                let owner = Owner {
                    grant: old.id,
                    source: old.source,
                    device,
                    fence: None,
                    opening_failure: None,
                    admitted: false,
                    until: Some(until.clone()),
                    mode,
                    scope,
                    connection: None,
                    scheduler: None,
                    expiration: None,
                    teaching_window: None,
                    stop_check: Arc::default(),
                };
                let protection = self.protect(&owner, old.generation_fenced, Instant::now(), false);
                self.settle_protection(&owner, protection, None)?;
                continue;
            }
            let evidence = if !single_scope {
                "multiple unresolved grants occupy this fleet"
            } else if same_binding.is_none() {
                "original grant belongs to another run binding or physical scope"
            } else {
                "interrupted acquisition; original device generation unavailable"
            };
            self.record.settle(
                None,
                &Outcome::Closed {
                    grant: old.id,
                    handed_back: false,
                    device_generation: device,
                    evidence: evidence.into(),
                },
                Some(GrantSettlement {
                    id: old.id,
                    generation_fenced: old.generation_fenced,
                }),
            )?;
        }
        Ok(())
    }

    /// Verify a fresh stopped device batch before the host exposes ordinary admission.
    pub fn verify_standby(&self, end: Instant) -> io::Result<()> {
        if self.managed_state() != ManagedState::Standby {
            return Err(invalid("control scope has not reached standby"));
        }
        if Instant::now() >= end {
            return Err(io::ErrorKind::TimedOut.into());
        }
        B::verify_standby(self, end)?;
        if Instant::now() >= end {
            return Err(io::ErrorKind::TimedOut.into());
        }
        if self.managed_state() != ManagedState::Standby {
            return Err(invalid("control scope left standby"));
        }
        Ok(())
    }

    /// Read the existing control authority and settlement state without acquiring a grant.
    pub fn managed_state(&self) -> ManagedState {
        {
            let gate = self.gate.lock().unwrap();
            match gate.phase {
                _ if !gate.admitting && gate.can_discard_fenced_simulation() => {
                    if gate.operations != 0 {
                        return ManagedState::Draining;
                    }
                }
                Gate::Isolated | Gate::AwaitingHandoff { .. } => {
                    return ManagedState::NeedsSettlement;
                }
                Gate::Free if gate.admitting => return ManagedState::Standby,
                Gate::ResetRequired if gate.admitting => return ManagedState::NeedsSettlement,
                _ if gate.admitting => return ManagedState::Controlling,
                Gate::Free | Gate::ResetRequired if gate.operations == 0 => {}
                _ => return ManagedState::Draining,
            }
        }
        let settled = self.record.slots_idle()
            && self
                .policy_workers
                .try_lock()
                .is_ok_and(|workers| workers.iter().all(|worker| worker.is_finished()));
        if settled
            && self
                .gate
                .try_lock()
                .is_ok_and(|gate| gate.shutdown_complete())
        {
            ManagedState::Drained
        } else {
            ManagedState::Draining
        }
    }

    /// Seal ordinary admission for this process without performing I/O.
    pub fn close_admission(&self) {
        self.gate.lock().unwrap().close_admission();
    }

    /// Close ordinary admission and attempt to settle the original grant.
    pub fn drain(&self) -> io::Result<ManagedState> {
        let owner = {
            let mut gate = self.gate.lock().unwrap();
            gate.close_admission();
            if gate.can_discard_fenced_simulation() {
                None
            } else {
                gate.phase.owner().cloned()
            }
        };
        self.record.waiters.stop();
        if let Some(owner) = owner {
            self.close(&owner, None)?;
        }
        Ok(self.managed_state())
    }

    pub(super) fn visible_grant(&self, source: &str, outcome: Outcome) -> io::Result<Outcome> {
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
            .phase
            .owner()
            .filter(|owner| owner.grant == grant)
            .map(|owner| owner.admitted);
        match admitted {
            Some(true) => Ok(outcome),
            Some(false) => Ok(Outcome::Pending),
            // A scope that left the gate has a durable settlement. Refresh a
            // Granted value read just before that transition.
            None => {
                let (_, saved) = self
                    .record
                    .grant(source, &ReleaseTarget::Grant(grant))?
                    .ok_or_else(|| invalid("missing original grant"))?;
                Ok(self
                    .record
                    .retired_simulation_handoff(source, grant, &saved, None)?
                    .unwrap_or(saved))
            }
        }
    }

    pub(super) fn acquire(
        self: &Arc<Self>,
        source: &SessionSource,
        connection: Connection<'_>,
        grant: u64,
        req: Request,
    ) -> io::Result<Outcome> {
        let decision = (|| {
            let (binding, mode, resources, until) =
                acquisition(&req).ok_or_else(|| invalid("acquisition requires a selected mode"))?;
            let end = self.deadline(until)?;
            let now = monotonic_ns();
            if until.ns > self.binding.grant_cutoff(source, now) {
                return Err(invalid(
                    "scope, mode, binding or time budget exceeds permission",
                ));
            }
            let config = &self.binding.config;
            let manual = matches!(&req, Request::AcquireManualLocomotion { .. });
            let (mode_index, scope) = config
                .authorized_scope(&source.modes, binding, mode, resources)
                .ok_or_else(|| invalid("scope, mode, binding or time budget exceeds permission"))?;
            let scheduler = if let Request::AcquireManualLocomotion { modes, .. } = &req {
                if !source.skill
                    || modes.len() != 1
                    || !matches!(&config.device, DeviceBinding::Fleet(fleet) if fleet.locomotion_session)
                {
                    return Err(invalid("manual locomotion requires one authorized action"));
                }
                let tracking = config.modes[mode_index]
                    .tracking()
                    .filter(|mode| mode.period == Duration::from_millis(20))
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
                Some(Arc::new(tracking::Scheduler::with_manual(tracking, slots)?))
            } else {
                config.modes[mode_index]
                    .tracking()
                    .map(|mode| tracking::Scheduler::new(mode, end))
                    .transpose()?
                    .map(Arc::new)
            };
            let owner = Owner {
                grant,
                source: source.identity.clone(),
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
                scheduler,
            };
            let peer = matches!(self.binding.config.device, DeviceBinding::Fleet(_))
                .then(|| connection.socket.try_clone())
                .transpose()?;
            let expiration = Arc::new(Expiration::new(peer.is_some(), manual.then_some(until.ns))?);
            Ok((
                end,
                owner,
                peer,
                expiration,
                binding.to_owned(),
                mode.to_owned(),
                resources.to_vec(),
            ))
        })();
        let (end, mut owner, peer, expiration, binding, mode, resources) = match decision {
            Ok(v) => v,
            Err(e) => return self.deny_application(&source.identity, grant, e),
        };
        let predecessor = match self
            .record
            .select_unclaimed(grant, || self.reserve_scope(&owner, end))?
        {
            Some(Ok(predecessor)) => predecessor,
            Some(Err(e)) => return self.deny_application(&source.identity, grant, e),
            None => return self.application_outcome(&source.identity, grant),
        };
        if let Some((predecessor, started)) = predecessor {
            let protection = self.protect(&predecessor, false, started, false);
            let settled = self.settle_protection(&predecessor, protection, None);
            if !self.continue_takeover(&owner, settled)? {
                return self.deny_application(
                    &source.identity,
                    grant,
                    invalid("predecessor handoff could not be confirmed"),
                );
            }
        }
        if !self.record.occupy(grant)? {
            self.free_scope(grant);
            return self.application_outcome(&source.identity, grant);
        }
        let mut ordinary = self.ordinary.lock().unwrap();
        let device = (|| {
            if Instant::now() >= end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let (prepared_tracking, body) = B::prepare(self, &mut ordinary, &owner, end)?;
            let opening = self.gate.lock().unwrap();
            if !opening.admitting || !matches!(&opening.phase, Gate::Opening(o) if o.grant == grant)
            {
                return Err(invalid("application withdrawn before device acquisition"));
            }
            drop(opening);
            if let Some(dynamics) = &self.fleet_dynamics {
                let tracking_mode = self.binding.config.modes[owner.mode]
                    .tracking()
                    .map(|_| mode.as_str());
                (dynamics.select_mode)(&mut ordinary, tracking_mode, end)?;
            }
            let acquired = B::acquire(self, &mut ordinary, &owner, end)?;
            Ok::<_, io::Error>((acquired, prepared_tracking, body))
        })();
        let mut gate = self.gate.lock().unwrap();
        match device {
            Err(e) => {
                let result = if matches!(&gate.phase, Gate::Closing { .. }) {
                    Self::withdrawn(grant)
                } else {
                    self.close_gate(&mut gate.phase, &owner, None, false);
                    Outcome::Denied(e.to_string())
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
                )?;
                self.free_scope(grant);
                Ok(result)
            }
            Ok((acquired, prepared_tracking, body)) => {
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
                let cancelled = owner.opening_failure.is_some()
                    || !gate.admitting
                    || !matches!(&gate.phase,Gate::Opening(o) if o.grant==grant)
                    || Instant::now() >= end
                    || body
                        .as_ref()
                        .is_some_and(|frame| frame.lock_available().is_err());
                if cancelled {
                    let started = Instant::now().min(end);
                    self.close_gate(&mut gate.phase, &owner, None, false);
                    drop(gate);
                    drop(ordinary);
                    let protection = self.protect(&owner, false, started, false);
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
                            stream.close_at(started, api::WalkEnd::Protected);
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
                let mut gate = self.gate.lock().unwrap();
                if !published
                    || !gate.admitting
                    || !matches!(&gate.phase,Gate::Opening(o) if o.grant==grant)
                {
                    drop(gate);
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
                let first = self.binding.config.modes[owner.mode]
                    .teaching()
                    .is_some()
                    .then(Instant::now);
                owner.teaching_window = first.map(|first| (first, end));
                let mut admitted_owner = owner.clone();
                admitted_owner.admitted = true;
                let activate = || {
                    if Instant::now() >= end {
                        return false;
                    }
                    if admitted_owner.until.is_none() {
                        let expiration = admitted_owner.expiration.as_ref().unwrap();
                        let Some(open_until) = expiration.authority_until() else {
                            return false;
                        };
                        let authorized_until =
                            source.until.expect("manual owner is a Skill execution");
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
                    let runner = self
                        .spawn_worker(move || B::track(core, tracking_owner, prepared_tracking));
                    scheduler.attach_runner(runner);
                } else {
                    drop(gate);
                    B::service(self, owner, end);
                }
                Ok(result)
            }
        }
    }

    fn reserve_scope(&self, owner: &Owner, end: Instant) -> io::Result<Option<(Owner, Instant)>> {
        let mut gate = self.gate.lock().unwrap();
        if !gate.admitting {
            return Err(invalid("ordinary admission is closed"));
        }
        if gate.reset_reserved {
            return Err(invalid("simulation cancellation owns the physical scope"));
        }
        let now = Instant::now();
        if end <= now {
            return Err(io::ErrorKind::TimedOut.into());
        }
        match &gate.phase {
            Gate::Free => {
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
    fn continue_takeover(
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

    fn application_outcome(&self, source: &str, grant: u64) -> io::Result<Outcome> {
        let outcome = self
            .record
            .grant(source, &ReleaseTarget::Grant(grant))?
            .map(|(_, out)| out)
            .ok_or_else(|| invalid("missing original application"))?;
        self.visible_grant(source, outcome)
    }

    fn deny_application(&self, source: &str, grant: u64, error: io::Error) -> io::Result<Outcome> {
        let denied = Outcome::Denied(error.to_string());
        if self.record.finish_unclaimed(grant, &denied)? {
            Ok(denied)
        } else {
            self.application_outcome(source, grant)
        }
    }

    fn free_scope(&self, grant: u64) {
        let mut gate = self.gate.lock().unwrap();
        if gate.phase.owner().is_some_and(|o| o.grant == grant) {
            gate.phase = Gate::Free;
        }
    }

    pub(super) fn active(
        &self,
        source: &SessionSource,
        connection: u64,
        grant: u64,
    ) -> io::Result<SubmissionAuthority> {
        let gate = self.gate.lock().unwrap();
        match &gate.phase {
            Gate::Open(o)
                if gate.admitting
                    && o.grant == grant
                    && o.source == source.identity
                    && o.connection == Some(connection)
                    && o.live() =>
            {
                Ok(SubmissionAuthority {
                    generation: o.device.unwrap(),
                    mode: o.mode,
                    scope: o.scope.clone(),
                    until: o.authorized_until(),
                    scheduler: o.scheduler.clone(),
                    expiration: Arc::clone(o.expiration.as_ref().unwrap()),
                })
            }
            _ => Err(invalid(
                "ordinary submission is closed for this source or grant",
            )),
        }
    }

    pub(super) fn renew_manual_authority(
        &self,
        source: &SessionSource,
        connection: u64,
        grant: u64,
        until: &Deadline,
    ) -> io::Result<Deadline> {
        self.deadline(until)?;
        let gate = self.gate.lock().unwrap();
        if let Gate::Open(owner) = &gate.phase
            && gate.admitting
            && owner.grant == grant
            && owner.connection == Some(connection)
            && owner.source == source.identity
            && owner
                .scheduler
                .as_ref()
                .is_some_and(|stream| stream.manual() && !stream.is_closed())
            && let Some(expiration) = &owner.expiration
            && let Some(current) = expiration.authority_until()
            && expiration.refresh_manual_cutoff(current, current.max(until.ns))
        {
            return Ok(Deadline {
                boot: self.boot.clone(),
                ns: current.max(until.ns),
            });
        }
        Err(invalid(
            "manual authority is closed for this connection or grant",
        ))
    }

    pub(super) fn release(
        self: &Arc<Self>,
        session: &SessionSource,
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
                kind: Kind::Release,
                number,
            };
            if let Some((_, out)) = self.record.find(source, operation, Some(request))? {
                return Ok(out);
            }
            if let Some(prior) = pending.get(&key) {
                return Ok(if prior == target {
                    Outcome::Pending
                } else {
                    Outcome::Conflict
                });
            }
            pending.insert(key.clone(), target.clone());
        }
        if let ReleaseTarget::CancelLocomotion(grant) = target
            && let Some(reset) = self.fleet_cancel_reset
        {
            let result = self.cancel_simulation(session, *grant, request, reset);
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
                    } | Outcome::Denied(_)
                ) {
                    break record;
                }
                let owner = self
                    .gate
                    .lock()
                    .unwrap()
                    .phase
                    .owner()
                    .filter(|o| o.grant == grant && o.source == source)
                    .cloned();
                if let Some(o) = owner {
                    if matches!(target, ReleaseTarget::CancelLocomotion(_))
                        && self.fleet_handback.is_some()
                        && o.connection.is_some()
                        && let DeviceBinding::Fleet(fleet) = &self.binding.config.device
                        && let Some(budget) = fleet.stop_confirmation.cancel_settlement_max_wait
                        && let Some(generation) = o.device
                        && self.record.failed_cancel(source, grant, generation)?
                        && self.defer_cancel(&o, request, budget)?
                    {
                        return Ok(Outcome::Pending);
                    }
                    if self.fleet_cancel_reset.is_some() {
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
                    if self.record.finish_unclaimed(grant, &withdrawn)? {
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
                    Outcome::Closed { .. } | Outcome::Denied(_) => current,
                    _ => return Err(io::Error::other("grant lost its owner before settlement")),
                };
            };
            self.settle_release(ticket, out)
        })();
        if !retrying {
            self.releasing.lock().unwrap().remove(&key);
        }
        result
    }

    fn close_simulation_release(
        self: &Arc<Self>,
        owner: &Owner,
        source: &str,
        request: &Request,
    ) -> io::Result<(Outcome, bool)> {
        let ticket = Some((source, request));
        let plan = self.plan_close(owner, true, Instant::now());
        let ClosePlan::Protected(owner, mut protection) = plan else {
            return self
                .settle_close_plan(owner, ticket, plan)
                .map(|outcome| (outcome, false));
        };
        match self.commit_protection(&owner, &mut protection, ticket) {
            Ok(outcome) => Ok((outcome, false)),
            Err(error) if protection.check.is_none() => Err(error),
            Err(_) => {
                self.retry_release_commit(source, request, move |core, ticket| {
                    core.commit_protection(&owner, &mut protection, Some(ticket))
                        .map(drop)
                });
                Ok((Outcome::Pending, true))
            }
        }
    }

    fn cancel_simulation(
        self: &Arc<Self>,
        session: &SessionSource,
        grant: u64,
        request: &Request,
        reset: crate::FleetCancelReset<B::Revocation>,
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
        let mut progress = crate::ResetProgress {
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
                self.record.settle(ticket, &Outcome::Pending, fence)?;
                let now = self.check_simulation_cancel(reservation.end)?;
                let end = self.protection_end(now)?.min(reservation.end);
                reset_end = Some(end);
                Ok(end)
            },
        );
        let world_verified = if physical.is_ok() && progress.fenced {
            Some(true)
        } else {
            progress.started.then_some(false)
        };
        let result = physical.and_then(|()| {
            if reset_end.is_none_or(|end| Instant::now() > end) {
                Err(io::ErrorKind::TimedOut.into())
            } else if !progress.fenced {
                Err(io::Error::other("simulation writer was not fenced"))
            } else {
                Ok(())
            }
        });
        if !progress.fenced {
            let owner = self.gate.lock().unwrap().phase.owner().cloned();
            if let Some(owner) = owner {
                // An expired reset cannot consume the original protection reserve.
                let _ = B::stop(self, &owner, protection_end, &mut progress.fenced, false);
            }
        }
        let outcome = Arc::new(Outcome::Closed {
            grant,
            device_generation: Some(generation),
            handed_back: result.is_ok(),
            evidence: result.map_or_else(
                |error| format!("simulation reset unconfirmed: {error}"),
                |()| "simulation writer fenced, torque off and initial stand pose verified".into(),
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

    fn retry_release_commit(
        self: &Arc<Self>,
        source: &str,
        request: &Request,
        mut commit: impl FnMut(&Self, (&str, &Request)) -> io::Result<()> + Send + 'static,
    ) {
        let Request::Release { number, .. } = request else {
            unreachable!()
        };
        let key = (source.to_owned(), *number);
        let request = request.clone();
        let core = Arc::clone(self);
        self.gate.lock().unwrap().operations += 1;
        self.spawn_worker(move || {
            let _operation = OperationInFlight(&core.gate);
            // The physical result is fixed. Only the original ledger write is retried.
            while commit(&core, (&key.0, &request)).is_err() {
                std::thread::sleep(Duration::from_millis(20));
            }
            core.releasing.lock().unwrap().remove(&key);
        });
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
                    .ok_or("original simulation generation no longer owns the world")?
                    .authority_until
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
        gate.reset_reserved = true;
        let fence_on_entry = match &gate.phase {
            Gate::Free | Gate::ResetRequired => {
                gate.phase = Gate::ResetReserved;
                false
            }
            Gate::Open(owner) => {
                let owner = owner.clone();
                let check = StopCheck::claim(&owner.stop_check);
                self.close_gate(&mut gate.phase, &owner, None, false);
                if let Some(check) = check {
                    gate.phase = Gate::Resetting(Resetting {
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
                Gate::ResetReserved => {
                    if !gate
                        .last_handback
                        .is_some_and(|last| last.grant == grant && last.generation == generation)
                    {
                        return Err("original simulation generation no longer owns the world");
                    }
                    gate.phase = Gate::Resetting(Resetting {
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
                gate.phase = Gate::Resetting(Resetting {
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
            || (Arc::clone(outcome), settlement),
            |_, _, durable, _| {
                if !durable {
                    return;
                }
                let mut gate = self.gate.lock().unwrap();
                let Gate::Resetting(reset) = &mut gate.phase else {
                    unreachable!("reset owns the gate")
                };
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
                            authority_until,
                        });
                        Gate::Free
                    }
                    (None, false) if gate.reset_required => Gate::ResetRequired,
                    (None, false) => Gate::Free,
                };
            },
        )?;
        Ok(())
    }

    fn defer_cancel(
        self: &Arc<Self>,
        owner: &Owner,
        request: &Request,
        budget: Duration,
    ) -> io::Result<bool> {
        let end = Instant::now()
            .checked_add(budget)
            .ok_or_else(|| invalid("invalid explicit Cancel settlement budget"))?;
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
        self.spawn_worker(move || {
            let mut protection = core.stop_with_claim(&owner, true, Ok(end), true, true, check);
            protection.finish_claim_after_publish = false;
            // Retry only the WAL commit. The stored outcome contains the
            // result from the original window, even after that window ends.
            while core
                .commit_protection(&owner, &mut protection, None)
                .is_err()
            {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        Ok(true)
    }

    fn withdrawn(grant: u64) -> Outcome {
        Outcome::Closed {
            grant,
            device_generation: None,
            handed_back: true,
            evidence: "application withdrawn before device acquisition".into(),
        }
    }

    fn publish_cancel(&self, gate: &GateState, cancelled: Option<(u64, u64)>) {
        if let Some((grant, generation)) = cancelled
            && gate
                .last_handback
                .is_some_and(|last| last.grant == grant && last.generation == generation)
            && gate.phase.owner().is_none_or(|owner| owner.grant == grant)
            && let Some(notice) = &self.fleet_handback
        {
            notice.publish(generation);
        }
    }

    fn settle_release(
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
                || (Arc::new(outcome), None),
                |_, _, _, cancelled| {
                    if cancelled.is_some() {
                        self.publish_cancel(&self.gate.lock().unwrap(), cancelled);
                    }
                },
            )
            .map(Arc::unwrap_or_clone)
    }

    pub(super) fn close_gate(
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

    pub(super) fn protection_end(&self, started: Instant) -> io::Result<Instant> {
        started
            .checked_add(self.binding.config.protection_budget)
            .ok_or_else(|| invalid("invalid protection budget"))
    }

    pub(super) fn plan_close(&self, owner: &Owner, release: bool, started: Instant) -> ClosePlan {
        let mut gate = match self.gate.try_lock() {
            Ok(gate) => gate,
            Err(_) if owner.device.is_some() => {
                // A captured owner can protect only its original device
                // generation. Publishing the result still uses the Core gate.
                if let Some(stream) = &owner.scheduler {
                    stream.close();
                }
                let mut result = self.protect_device(owner, false, started, false, false);
                if let Ok(mut gate) = self.gate.try_lock() {
                    self.publish_protection(&mut gate, owner, &mut result);
                }
                return ClosePlan::Protected(owner.clone(), result);
            }
            // An opening application without a device generation has no
            // physical work to protect. Order its cancellation in the gate.
            Err(_) => self.gate.lock().unwrap(),
        };
        let Some(current) = gate.phase.owner().filter(|o| o.grant == owner.grant) else {
            return ClosePlan::Finished;
        };
        let fenced = match gate.phase {
            Gate::Closing { .. }
            | Gate::Settling { .. }
            | Gate::Resetting(_)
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
            let result = self.protect(&current, fenced, started, release);
            ClosePlan::Protected(current, result)
        } else {
            ClosePlan::Pending(current)
        }
    }

    pub(super) fn close(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
    ) -> io::Result<Outcome> {
        self.close_at(owner, ticket, Instant::now())
    }

    pub(super) fn close_at(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
        started: Instant,
    ) -> io::Result<Outcome> {
        let plan = self.plan_close(owner, ticket.is_some(), started);
        self.settle_close_plan(owner, ticket, plan)
    }

    fn settle_close_plan(
        &self,
        owner: &Owner,
        ticket: Option<(&str, &Request)>,
        plan: ClosePlan,
    ) -> io::Result<Outcome> {
        let out = match plan {
            ClosePlan::Protected(owner, protection) => {
                return self.settle_protection(&owner, protection, ticket);
            }
            ClosePlan::Finished => self
                .record
                .grant(&owner.source, &ReleaseTarget::Grant(owner.grant))?
                .map(|(_, v)| v)
                .unwrap_or(Outcome::NotFound),
            ClosePlan::Pending(current) if ticket.is_some() => {
                return self.settle_protection(&current, Protection::pending(), ticket);
            }
            ClosePlan::Pending(_) => Outcome::Pending,
        };
        self.settle_release(ticket, out)
    }

    pub(super) fn protect(
        &self,
        owner: &Owner,
        fenced: bool,
        started: Instant,
        recover: bool,
    ) -> Protection {
        let mut protection = self.protect_device(owner, fenced, started, true, recover);
        if let Ok(mut gate) = self.gate.try_lock() {
            self.publish_protection(&mut gate, owner, &mut protection);
        }
        protection
    }

    fn protect_device(
        &self,
        owner: &Owner,
        fenced: bool,
        started: Instant,
        claimed: bool,
        recover: bool,
    ) -> Protection {
        let Some(check) = StopCheck::claim(&owner.stop_check) else {
            return Protection::pending();
        };
        self.stop_with_claim(
            owner,
            fenced,
            self.protection_end(started),
            claimed,
            recover,
            check,
        )
    }

    fn stop_with_claim(
        &self,
        owner: &Owner,
        mut fenced: bool,
        end: io::Result<Instant>,
        claimed: bool,
        recover: bool,
        check: StopCheck,
    ) -> Protection {
        let result = (|| {
            let end = end?;
            let evidence = B::stop(self, owner, end, &mut fenced, recover)?;
            if Instant::now() > end {
                return Err(invalid("handoff evidence missed deadline"));
            }
            Ok(evidence)
        })();
        let outcome = Outcome::Closed {
            grant: owner.grant,
            device_generation: owner.device,
            handed_back: result.is_ok(),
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
            finish_claim_after_publish: self.fleet_cancel_reset.is_none(),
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

    pub(super) fn settle_protection(
        &self,
        owner: &Owner,
        mut protection: Protection,
        ticket: Option<(&str, &Request)>,
    ) -> io::Result<Outcome> {
        self.commit_protection(owner, &mut protection, ticket)
    }

    fn commit_protection(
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
                            gate.last_handback = Some(Handback {
                                grant: *grant,
                                generation: *generation,
                                authority_until: current.authorized_until(),
                            });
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
                kind: Kind::Release,
                number: *number,
            };
            if let Some((_, saved)) = self.record.find(source, operation, Some(request))? {
                return Ok(saved);
            }
        }
        Ok(Arc::unwrap_or_clone(outcome))
    }
}

pub(super) fn require_enable_allowed(gate: &GateState) -> io::Result<()> {
    if gate
        .phase
        .owner()
        .and_then(|owner| owner.scheduler.as_ref())
        .is_none_or(|stream| stream.allows_enable())
    {
        return Ok(());
    }
    Err(invalid("invalid discrete command for mode"))
}

pub(super) fn dispatch_gate(
    state: &Mutex<GateState>,
    grant: u64,
    generation: u64,
    end: Instant,
) -> io::Result<MutexGuard<'_, GateState>> {
    let gate = loop {
        if Instant::now() >= end {
            return Err(dispatch_timeout());
        }
        match state.try_lock() {
            Ok(gate) => break gate,
            Err(TryLockError::WouldBlock) => std::thread::yield_now(),
            Err(TryLockError::Poisoned(_)) => {
                return Err(io::Error::other("control gate poisoned"));
            }
        }
    };
    if !gate.admitting
        || !matches!(&gate.phase, Gate::Open(owner) if owner.grant == grant
            && owner.device == Some(generation) && owner.live()
            && owner.scheduler.as_ref().is_none_or(|stream| !stream.is_closed()))
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "authorization closed before dispatch",
        ));
    }
    Ok(gate)
}

pub(super) fn dispatch_timeout() -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, "dispatch cutoff expired")
}
