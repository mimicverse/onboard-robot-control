// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod acquire;
mod handoff;
mod protection;
pub(crate) use acquire::{PreparedAcquisition, PreparedDevice};

use crate::{
    Core, DeviceBinding, SessionSource,
    binding::{JointScope, ReferenceInput, invalid},
    device::{Device, Fence, StopMode},
    operation_wait::{Event, Readback, poll_until},
    record::{GrantSettlement, OccupiedGrant},
    session::Connection,
    teaching_capture, tracking,
};
use onboard_robot_control_sdk::{
    self as api, BootTime, ManagedState, Operation, OperationKind, Outcome, ReleaseTarget, Request,
    monotonic_ns,
};
use std::{
    io,
    os::{fd::AsRawFd, unix::net::UnixStream},
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, TryLockError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

#[cfg(test)]
#[path = "../realtime_tests.rs"]
mod realtime_tests;

#[derive(Clone)]
pub struct Owner {
    pub(crate) grant: u64,
    pub(crate) source: String,
    pub(crate) principal: Option<crate::binding::PrincipalKey>,
    pub(crate) device: Option<u64>,
    pub(crate) powered_from: Option<api::LocomotionPredecessor>,
    pub(super) fence: Option<Fence>,
    pub(super) opening_failure: Option<&'static str>,
    pub(super) admitted: bool,
    pub(super) until: Option<BootTime>,
    pub(crate) mode: usize,
    pub(crate) scope: JointScope,
    pub(super) connection: Option<u64>,
    pub(crate) scheduler: Option<Arc<tracking::Scheduler>>,
    pub(crate) expiration: Option<Arc<Expiration>>,
    pub(super) teaching_window: Option<(Instant, Instant)>,
    pub(crate) stop_check: Arc<AtomicBool>,
    pub(crate) recovery_stop: Option<StopMode>,
}

impl Owner {
    pub(crate) fn powered_transfer(&self) -> Option<Outcome> {
        let predecessor = self.powered_from?;
        Some(Outcome::ManualLocomotionTransferred {
            grant: predecessor.grant,
            device_generation: predecessor.device_generation,
            successor_grant: self.grant,
            successor_generation: self.device?,
        })
    }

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

    pub(crate) fn authorized_until(&self) -> Option<u64> {
        self.until
            .as_ref()
            .map(|until| until.ns)
            .or_else(|| self.expiration.as_ref()?.authority_until())
    }

    pub(crate) fn live(&self) -> bool {
        self.authorized_until()
            .is_some_and(|until| until > monotonic_ns())
    }
}

/// One lifetime observer per grant. Body protection can also wait for
/// a discrete command to return its device owner, without waiting on SQLite.
pub(crate) struct Expiration {
    cancelled: AtomicBool,
    handoff_quiescing: AtomicBool,
    manual_cutoff: Option<AtomicU64>,
    wake: Event,
    device_idle: Option<Event>,
    pub(crate) peer: OnceLock<UnixStream>,
}

impl Expiration {
    fn new(watch_peer: bool, manual_open_until: Option<u64>) -> io::Result<Self> {
        Ok(Self {
            cancelled: false.into(),
            handoff_quiescing: false.into(),
            manual_cutoff: manual_open_until.map(AtomicU64::new),
            wake: Event::new()?,
            device_idle: watch_peer.then(|| Event::with_counter(1)).transpose()?,
            peer: OnceLock::new(),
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

    pub(crate) fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            self.wake.notify();
        }
    }

    pub(super) fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(crate) fn pause_device_io(&self) {
        self.handoff_quiescing.store(true, Ordering::Release);
    }

    pub(crate) fn resume_device_io(&self) {
        self.handoff_quiescing.store(false, Ordering::Release);
    }

    pub(super) fn device_io(&self) -> io::Result<DeviceIo<'_>> {
        if self.handoff_quiescing.load(Ordering::Acquire) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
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
        if self.handoff_quiescing.load(Ordering::Acquire) {
            return Err(io::ErrorKind::WouldBlock.into());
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

pub(crate) enum Gate {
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
    Isolated,
}
impl Gate {
    pub(crate) fn owner(&self) -> Option<&Owner> {
        match self {
            Self::Opening(o)
            | Self::Open(o)
            | Self::Closing { owner: o, .. }
            | Self::Settling { owner: o, .. }
            | Self::AwaitingHandoff { owner: o, .. } => Some(o),
            _ => None,
        }
    }
}

pub(super) enum ClosePlan {
    Protected(Owner, Protection),
    Pending(Owner),
    Finished,
}

pub(crate) struct Protection {
    pub(crate) outcome: Arc<Outcome>,
    pub(crate) fenced: bool,
    pub(crate) claimed: bool,
    pub(crate) check: Option<StopCheck>,
    pub(crate) finish_claim_after_publish: bool,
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
pub(crate) struct StopCheck(Arc<AtomicBool>);

impl StopCheck {
    pub(crate) fn claim(active: &Arc<AtomicBool>) -> Option<Self> {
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PoweredHandoffReservation {
    pub(crate) predecessor: u64,
    pub(crate) successor: u64,
    pub(crate) withdrawn: bool,
}

impl PoweredHandoffReservation {
    pub(crate) const fn new(predecessor: u64, successor: u64) -> Self {
        Self {
            predecessor,
            successor,
            withdrawn: false,
        }
    }
}

pub(crate) struct GateState {
    pub(crate) phase: Gate,
    pub(crate) admitting: bool,
    pub(crate) shutting_down: bool,
    pub(crate) storage_fault: bool,
    pub(super) operations: usize,
    standby_revision: u64,
    pub(crate) last_handback: Option<Handback>,
    pub(crate) reset_reserved: bool,
    pub(crate) reset_required: bool,
    pub(crate) resetting: crate::simulation::ResettingSlot,
    pub(crate) powered_handoff: Option<PoweredHandoffReservation>,
}

#[derive(Clone, Copy)]
pub(crate) struct Handback {
    pub(crate) grant: u64,
    pub(crate) generation: u64,
}

impl GateState {
    pub(crate) fn owner(&self) -> Option<&Owner> {
        self.phase.owner().or_else(|| self.resetting.owner())
    }

    pub(super) fn new(unresolved: bool) -> Self {
        // A replacement process has no evidence of isolation merely because it restarted.
        Self {
            phase: if unresolved {
                Gate::Isolated
            } else {
                Gate::Free
            },
            admitting: true,
            shutting_down: false,
            storage_fault: false,
            operations: 0,
            standby_revision: 0,
            last_handback: None,
            reset_reserved: false,
            reset_required: false,
            resetting: crate::simulation::ResettingSlot::none(),
            powered_handoff: None,
        }
    }

    pub(crate) fn powered_handoff_active(&self, predecessor: u64, successor: u64) -> bool {
        self.powered_handoff.is_some_and(|reservation| {
            reservation.predecessor == predecessor
                && reservation.successor == successor
                && !reservation.withdrawn
        })
    }

    fn withdraw_unclaimed(&mut self, grant: u64) -> bool {
        if self.owner().is_some_and(|owner| owner.grant == grant) {
            // The grant acquired the gate since Release read its Pending row.
            return false;
        }
        if let Some(reservation) = &mut self.powered_handoff
            && reservation.successor == grant
        {
            // Keep the reservation slot occupied until the in-flight handoff
            // thread abandons it and resumes the paused predecessor cleanly.
            reservation.withdrawn = true;
        }
        true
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

    pub(crate) fn invalidate_standby(&mut self) -> Result<(), &'static str> {
        self.standby_revision = self
            .standby_revision
            .checked_add(1)
            .ok_or("standby observation revisions exhausted")?;
        Ok(())
    }

    pub(super) fn standby_revision(&self) -> Option<u64> {
        (self.admitting && matches!(self.phase, Gate::Free)).then_some(self.standby_revision)
    }
}

pub(super) struct OperationInFlight<'a>(pub(super) &'a Mutex<GateState>);

impl Drop for OperationInFlight<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap().operations -= 1;
    }
}

pub(crate) fn acquisition(request: &Request) -> Option<(&str, &str, &[String], &BootTime)> {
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
        }
        | Request::AcquireManualLocomotionHandoff {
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
            let mut transferred_handoff = false;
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
                Outcome::Pending => {
                    if let Request::AcquireManualLocomotionHandoff { predecessor, .. } =
                        &old.request
                    {
                        let generation = self
                            .record
                            .transferred_generation(predecessor.grant, old.id)?;
                        transferred_handoff = generation.is_some();
                        generation
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let config = &self.binding.config;
            let same_binding = config.scope_mode(binding, mode, resources);
            // The UUID distinguishes candidates. Only a provider can verify
            // a newly created world before it is allowed to take possession.
            let new_world_candidate = self.body_cancel_reset.is_configured()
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
                    self.body_dynamics
                        .verify_fresh_world(&self.ordinary.lock().unwrap(), &config.identity)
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
                let interrupted_handoff = self.record.has_interrupted_handoff(old.id)?;
                let (fenced, stop_mode, recovery_stop) = if interrupted_handoff {
                    let mode = StopMode::InterruptedHandoff {
                        candidate_successor: device
                            .and_then(|generation| generation.checked_add(1)),
                    };
                    (false, mode, Some(mode))
                } else if transferred_handoff {
                    let mode = StopMode::InterruptedHandoff {
                        candidate_successor: None,
                    };
                    (false, mode, Some(mode))
                } else {
                    (old.generation_fenced, StopMode::Normal, None)
                };
                let owner = Owner {
                    grant: old.id,
                    powered_from: None,
                    principal: None,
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
                    recovery_stop,
                };
                let protection = self.protect(&owner, fenced, Instant::now(), stop_mode);
                self.settle_protection(&owner, protection, None)?;
                continue;
            }
            // A different world cannot add stop evidence for this fenced generation.
            let preserve_grant_receipt = self.body_cancel_reset.is_configured()
                && binding != config.identity
                && old.generation_fenced
                && matches!(
                    old.outcome,
                    Outcome::Closed {
                        handed_back: false,
                        ..
                    }
                );
            let evidence = if preserve_grant_receipt {
                "release interrupted by restart before handoff could be confirmed"
            } else if !single_scope {
                "multiple unresolved grants occupy this body"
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
                    world_reset_verified: false,
                    device_generation: device,
                    evidence: evidence.into(),
                },
                Some(GrantSettlement {
                    id: old.id,
                    generation_fenced: old.generation_fenced,
                }),
                preserve_grant_receipt,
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
                _ if gate.storage_fault && !gate.shutting_down => {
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
        self.drain_with_deadline(None)
    }

    /// Close ordinary admission and attempt to settle the original grant before `deadline`.
    pub fn drain_before(&self, deadline: Instant) -> io::Result<ManagedState> {
        self.drain_with_deadline(Some(deadline))
    }

    fn drain_with_deadline(&self, deadline: Option<Instant>) -> io::Result<ManagedState> {
        let owner = {
            let mut gate = self.gate.lock().unwrap();
            gate.close_admission();
            gate.shutting_down = true;
            if gate.can_discard_fenced_simulation() {
                None
            } else {
                gate.owner().cloned()
            }
        };
        self.record.waiters.stop();
        if let Some(end) = deadline
            && Instant::now() >= end
        {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "control shutdown deadline elapsed before drain could settle",
            ));
        }
        if let Some(owner) = owner {
            match deadline {
                Some(end) => self.close_before(&owner, None, end)?,
                None => self.close(&owner, None)?,
            };
        }
        if let Some(end) = deadline
            && Instant::now() > end
        {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "control drain exceeded shutdown deadline",
            ));
        }
        Ok(self.managed_state())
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
                    && gate.powered_handoff.is_none()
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
        until: &BootTime,
    ) -> io::Result<BootTime> {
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
            return Ok(BootTime {
                boot: self.boot.clone(),
                ns: current.max(until.ns),
            });
        }
        Err(invalid(
            "manual authority is closed for this connection or grant",
        ))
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
            Err(TryLockError::WouldBlock) => {
                // Sleep briefly rather than calling sched_yield(): under Linux SCHED_FIFO,
                // sched_yield() never yields to a lower-priority SCHED_OTHER lock holder.
                let remaining = end.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(dispatch_timeout());
                }
                std::thread::sleep(Duration::from_micros(50).min(remaining));
            }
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
