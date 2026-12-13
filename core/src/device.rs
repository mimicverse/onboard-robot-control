// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    Core, Mode, SessionSource,
    binding::BoundJoint,
    binding::{FeedbackRequirement, JointScope},
    body::BodyFrame,
    body::CycleFeedback,
    grant::{Owner, dispatch_gate, dispatch_timeout, require_enable_allowed},
    invalid, observation,
    policy::Tracking,
    session::Connection,
    stop_window::{StopSample, StopWindow},
};
use onboard_hardware_sdk::{
    self as hw,
    joint::{self, Control as JointControl, Revocation as JointRevocation},
};
use onboard_robot_control_sdk::{
    self as api, AxisOutcome, BootTime, Command, DeviceTransaction, Outcome, Request,
};
use std::{
    io,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Time evidence paired with the exact batch returned by the stop reader.
#[derive(Clone, Copy)]
pub enum BodyStopTime {
    /// The provider qualifies the bound axes' host observation times.
    HostObservations,
    /// Elapsed time on the unchanged physical source of this batch.
    Physical(Duration),
}

/// Wait for one new observation from the existing device without advancing the physical source.
/// Axis observations must begin during this call and finish by its deadline.
pub type BodyStopRead<B> = fn(&mut B, Instant) -> io::Result<(joint::Batch, BodyStopTime)>;

/// The latest explicit cancellation with durable handback for an assembled body.
#[derive(Default)]
pub struct BodyHandbackNotice {
    generation: AtomicU64,
    published: AtomicBool,
}

impl BodyHandbackNotice {
    /// Returns a generation only after the original Skill's explicit cancellation
    /// and its stopped handback are durable. A repeat read can return that generation.
    /// Apply any device effect only after matching the provider's stopped
    /// generation and excluding a newer writer under device synchronization.
    pub fn generation(&self) -> Option<u64> {
        self.published
            .load(Ordering::Acquire)
            .then(|| self.generation.load(Ordering::Acquire))
    }

    pub(super) fn publish(&self, generation: u64) {
        self.generation.store(generation, Ordering::Release);
        self.published.store(true, Ordering::Release);
    }
}

pub fn read_host_stop<B: JointControl>(
    body: &mut B,
    deadline: Instant,
) -> io::Result<(joint::Batch, BodyStopTime)> {
    body.read(deadline)
        .map(|batch| (batch, BodyStopTime::HostObservations))
}

pub(super) type Fence = Arc<dyn Fn() -> io::Result<()> + Send + Sync>;

pub(super) enum CycleRead {
    Enable,
    Positions,
}

pub struct Acquired {
    pub(super) generation: u64,
    pub(super) fence: Option<Fence>,
    pub(super) qualification_error: Option<&'static str>,
}

/// How device protection fences an active generation and verifies torque-off.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopMode {
    /// Normal close, expiration, or preemption of a known generation.
    Normal,
    /// Explicit authorized release/recovery (allows gimbal re-negotiation and
    /// simulation post-fence recovery reads).
    Recover,
    /// Crash recovery of a grant with an interrupted powered handoff: fences all
    /// bound joints via `revoke_all` and probes `candidate_successor` if `retag()`
    /// already advanced the writer generation before SQLite committed.
    InterruptedHandoff { candidate_successor: Option<u64> },
}

/// Device-specific operations under the shared control grant and ledger.
pub trait Device: Sized + Send + 'static {
    type Revocation: Send + Sync;
    type StopRead: Send + Sync;
    const RECOVER_WITHOUT_GENERATION: bool = false;

    fn verify_standby(core: &Core<Self>, end: Instant) -> io::Result<()>;
    fn read_standby_feedback(&mut self, _end: Instant) -> io::Result<joint::Batch> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn prepare<'a>(
        core: &'a Core<Self>,
        device: &mut Self,
        owner: &Owner,
        end: Instant,
    ) -> io::Result<(Vec<Tracking>, Option<BodyFrame<'a>>)>;
    fn acquire(
        core: &Core<Self>,
        device: &mut Self,
        owner: &Owner,
        end: Instant,
    ) -> io::Result<Acquired>;
    fn schedule(
        core: &Core<Self>,
        source: &SessionSource,
        connection: u64,
        id: u64,
        request: Request,
    ) -> io::Result<Outcome>;
    fn track(core: Arc<Core<Self>>, owner: Owner, tracker: Vec<Tracking>);
    fn service(_core: &Arc<Core<Self>>, _owner: Owner, _end: Instant) {}
    fn submit(
        core: &Core<Self>,
        source: &SessionSource,
        connection: Connection<'_>,
        id: u64,
        grant: u64,
        command: Command,
        until: BootTime,
    ) -> io::Result<Outcome>;
    fn stop(
        core: &Core<Self>,
        owner: &Owner,
        end: Instant,
        fenced: &mut bool,
        mode: StopMode,
    ) -> io::Result<&'static str>;
}

pub(super) fn prepare_body<'a, B: Device>(
    core: &'a Core<B>,
    owner: &Owner,
    powered_state: Option<Box<dyn api::PolicyState>>,
    read: impl FnOnce() -> io::Result<joint::Batch>,
) -> io::Result<(Vec<Tracking>, Option<BodyFrame<'a>>)> {
    let mode = &core.binding.config.modes[owner.mode];
    let powered = powered_state.is_some();
    // Qualify hardware feedback and entry conditions before spawning the policy
    // worker so rejected entries never hold the computation slot or leak threads.
    let batch = read()?;
    core.binding.config.body().samples(
        &core.joints,
        &batch,
        mode.body_mode().synchronized_feedback,
        None,
        if powered {
            FeedbackRequirement::PoweredStopped
        } else {
            FeedbackRequirement::Stopped
        },
        |id| owner.scope.covers(id),
    )?;
    let body = mode
        .body()
        .map(|(source, max_age, max_span)| {
            let mut frame = source.observe(&batch, Instant::now(), max_age, max_span)?;
            let valid = batch
                .started_at
                .checked_add(core.binding.config.body().max_feedback_age)
                .ok_or(io::ErrorKind::InvalidInput)?;
            frame.valid_through = frame.valid_through.min(valid);
            Ok::<_, io::Error>(frame)
        })
        .transpose()?;
    crate::policy::qualify_entry(mode, &core.joints, &owner.scope, &batch, body.as_ref())?;
    let mut prepared = Vec::new();
    if let Some(scheduler) = &owner.scheduler {
        let mut workers = core.policy_workers.lock().unwrap();
        let mut index = 0;
        while index < workers.len() {
            if workers[index].is_finished() {
                let _ = workers.swap_remove(index).join();
            } else {
                index += 1;
            }
        }
        // Powered handoff keeps the paused predecessor worker alive until physical
        // retag commits so pre-retag qualification failures roll back without cutting torque.
        let max_existing = usize::from(powered);
        if workers.len() > max_existing {
            return Err(invalid("previous policy still owns the computation slot"));
        }
        let (tracking, thread) = Tracking::prepare(
            mode.tracking().unwrap(),
            &core.joints,
            &owner.scope,
            scheduler,
            powered_state,
        )?;
        workers.push(thread);
        prepared.push(tracking);
    }
    Ok((prepared, body))
}

impl<B: JointControl + Send + 'static> Device for B {
    type Revocation = B::Revocation;
    type StopRead = BodyStopRead<B>;

    fn read_standby_feedback(&mut self, end: Instant) -> io::Result<joint::Batch> {
        self.read(end)
    }

    fn verify_standby(core: &Core<Self>, end: Instant) -> io::Result<()> {
        let started = Instant::now();
        let batch = core
            .ordinary
            .try_lock()
            .map_err(|_| io::ErrorKind::WouldBlock)?
            .read(end)?;
        let synchronized = core
            .binding
            .config
            .modes
            .iter()
            .any(|mode| mode.body_mode().synchronized_feedback);
        let requirement = if core.binding.config.sources.is_empty() {
            FeedbackRequirement::TorqueOff
        } else {
            FeedbackRequirement::Stopped
        };
        core.binding.config.body().samples(
            &core.joints,
            &batch,
            synchronized,
            Some(started),
            requirement,
            |_| true,
        )
    }

    fn prepare<'a>(
        core: &'a Core<Self>,
        device: &mut Self,
        owner: &Owner,
        end: Instant,
    ) -> io::Result<(Vec<Tracking>, Option<BodyFrame<'a>>)> {
        prepare_body(core, owner, None, || device.read(end))
    }

    fn acquire(
        _core: &Core<Self>,
        device: &mut Self,
        owner: &Owner,
        end: Instant,
    ) -> io::Result<Acquired> {
        let generation = match owner.scope.ids() {
            Some(ids) => device.acquire_joints(ids, end),
            None => device.acquire(end),
        }?;
        let qualification_error = owner
            .scheduler
            .as_ref()
            .filter(|stream| stream.manual())
            .and_then(|_| {
                // Retain enable, one command awaiting durable adoption, and the current cycle.
                device
                    .require_receipt_capacity(generation, NonZeroUsize::new(3).unwrap(), end)
                    .err()
            })
            .map(|_| "provider cannot retain receipts for the locomotion grant");
        Ok(Acquired {
            generation: generation.get(),
            fence: None,
            qualification_error,
        })
    }

    fn schedule(
        core: &Core<Self>,
        source: &SessionSource,
        connection: u64,
        id: u64,
        request: Request,
    ) -> io::Result<Outcome> {
        core.schedule(source, connection, id, request)
    }

    fn track(core: Arc<Core<Self>>, owner: Owner, tracker: Vec<Tracking>) {
        core.track(owner, tracker);
    }

    fn service(core: &Arc<Core<Self>>, owner: Owner, end: Instant) {
        if let Some((first, _)) = owner.teaching_window
            && let Some((period, read_budget)) = core.binding.config.modes[owner.mode].teaching()
        {
            let worker = Arc::clone(core);
            core.spawn_worker(move || {
                worker.capture_teaching(owner, first, end, period, read_budget)
            });
        }
    }

    fn submit(
        core: &Core<Self>,
        source: &SessionSource,
        connection: Connection<'_>,
        id: u64,
        grant: u64,
        command: Command,
        until: BootTime,
    ) -> io::Result<Outcome> {
        core.submit(source, connection, id, grant, command, until)
    }

    fn stop(
        core: &Core<Self>,
        owner: &Owner,
        end: Instant,
        fenced: &mut bool,
        mode: StopMode,
    ) -> io::Result<&'static str> {
        let requirement = if matches!(mode, StopMode::Recover)
            && *fenced
            && core.body_cancel_reset.is_configured()
        {
            FeedbackRequirement::RecoveringSimulationStop
        } else {
            FeedbackRequirement::Settling
        };
        let full_body = matches!(mode, StopMode::InterruptedHandoff { .. });
        if !*fenced {
            let generation = owner.device.unwrap();
            match mode {
                StopMode::InterruptedHandoff {
                    candidate_successor,
                } => match core.revoke.revoke_all(hw::Generation(generation), end) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                        let next = candidate_successor.ok_or(error)?;
                        core.revoke.revoke_all(hw::Generation(next), end)?;
                    }
                    Err(error) => return Err(error),
                },
                StopMode::Normal | StopMode::Recover => {
                    core.revoke.revoke(hw::Generation(generation), end)?;
                }
            }
            *fenced = true;
        }
        if let Some(expiration) = &owner.expiration {
            expiration.wait_for_device(end)?;
        }
        let binding = core.binding.config.body();
        let synchronized = core.binding.config.modes[owner.mode]
            .body_mode()
            .synchronized_feedback;
        let mut window = StopWindow::default();
        loop {
            let waiting_since = Instant::now();
            if waiting_since >= end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let read_end = core.protection_end(waiting_since)?.min(end);
            let (start, batch, time) = {
                let mut body = core.lock_ordinary_until(
                    read_end,
                    "Body stop deadline expired waiting for the device owner",
                    "Body device owner failed",
                )?;
                // The stop reader must supply a fresh batch after it gets the owner.
                let start = Instant::now();
                if start >= read_end {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                let (batch, time) = (core.stop_read)(&mut *body, read_end)?;
                (start, batch, time)
            };
            if read_end < end && Instant::now() > read_end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let in_scope = |id| full_body || owner.scope.covers(id);
            let unsettled = match binding.samples(
                &core.joints,
                &batch,
                synchronized,
                Some(start),
                requirement,
                in_scope,
            ) {
                Ok(()) => None,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => Some(error),
                Err(error) => return Err(error),
            };
            let mut samples = batch
                .samples
                .iter()
                .filter(|(id, _)| in_scope(*id))
                .filter_map(|(_, sample)| sample.as_ref().ok());
            let first = samples
                .next()
                .ok_or_else(|| invalid("missing Body stop feedback"))?;
            let (earliest, latest) = samples.fold(
                (first.first_observed_at, first.last_observed_at),
                |(earliest, latest), sample| {
                    (
                        earliest.min(sample.first_observed_at),
                        latest.max(sample.last_observed_at),
                    )
                },
            );
            if window.observe(
                StopSample {
                    earliest,
                    latest,
                    time,
                },
                unsettled.is_none(),
                binding.stop_confirmation,
            )? {
                return Ok(if full_body {
                    "interrupted powered handoff fenced with continuous qualified torque-off feedback"
                } else {
                    "generation closed with continuous qualified torque-off feedback"
                });
            }
            // Keep the original read cadence and leave a complete read window.
            let span = binding.max_sample_span;
            let now = Instant::now();
            let next = start.checked_add(span).ok_or(io::ErrorKind::TimedOut)?;
            let missed = || {
                io::Error::new(
                    io::ErrorKind::TimedOut,
                    unsettled.as_ref().map_or_else(
                        || "Body stop coverage missed the protection deadline".to_owned(),
                        ToString::to_string,
                    ),
                )
            };
            if end.saturating_duration_since(next.max(now)) <= span {
                return Err(missed());
            }
            std::thread::sleep(next.saturating_duration_since(now));
            if end.saturating_duration_since(Instant::now()) <= span {
                return Err(missed());
            }
        }
    }
}

impl<B: JointControl + Send + 'static> Core<B> {
    pub(super) fn submit(
        &self,
        source: &SessionSource,
        connection: Connection<'_>,
        id: u64,
        grant: u64,
        command: Command,
        until: BootTime,
    ) -> io::Result<Outcome> {
        let prepared = (|| {
            let owner = self.active(source, connection.id, grant)?;
            let deadline = self.deadline(&until)?;
            if owner.until.is_some_and(|end| until.ns > end) {
                return Err(invalid("command outlives grant"));
            }
            let end = self.feedback_end(deadline)?;

            let transaction = DeviceTransaction {
                generation: owner.generation,
                request: id,
            };
            let mode = &self.binding.config.modes[owner.mode];
            if mode.teaching().is_some() {
                return Err(invalid("teaching only permits feedback"));
            }
            let outgoing = match command {
                Command::HoldAndEnable => joint::Command::HoldAndEnable,
                Command::Positions(p) if mode.tracking().is_none() => {
                    self.binding
                        .config
                        .body()
                        .validate_targets(&p, &owner.scope)?;
                    joint::Command::Positions(
                        p.iter()
                            .map(|p| joint::Goal {
                                id: self.binding.config.body().joints[&p.joint].device_id,
                                position_rad: p.position_rad,
                            })
                            .collect(),
                    )
                }
                _ => return Err(invalid("invalid discrete command for mode")),
            };
            let body = {
                let _dispatch = owner.expiration.device_io()?;
                let mut ordinary = self.ordinary.lock().unwrap();
                let read = match &outgoing {
                    joint::Command::HoldAndEnable => {
                        let gate = dispatch_gate(&self.gate, grant, transaction.generation, end)?;
                        require_enable_allowed(&gate)?;
                        CycleRead::Enable
                    }
                    joint::Command::Positions(_) => CycleRead::Positions,
                };
                self.read_cycle(&mut ordinary, transaction, mode, end, &owner.scope, read)?
                    .body
            };
            Ok((
                transaction,
                end,
                outgoing,
                body,
                owner.scope,
                owner.expiration,
                owner.scheduler,
            ))
        })();
        let (transaction, end, outgoing, body, scope, expiration, scheduler) = match prepared {
            Ok(v) => v,
            Err(e) => return Ok(Outcome::Denied(e.to_string())),
        };
        let discard = || {
            if let Ok(_dispatch) = expiration.device_io() {
                self.ordinary
                    .lock()
                    .unwrap()
                    .discard_cycle(hw_tx(transaction));
            }
        };
        let qualified = self.active(source, connection.id, grant).and_then(|_| {
            (Instant::now() < end)
                .then_some(())
                .ok_or_else(|| invalid("feedback or submission cutoff expired"))
        });
        if let Err(error) = qualified {
            discard();
            return Ok(Outcome::Denied(error.to_string()));
        }
        let unknown = self.unknown(transaction, &scope);
        // The WAL must precede device acceptance without holding the device owner.
        if let Err(error) = self.record.save_submission(id, &unknown, false) {
            discard();
            return Err(error);
        }
        if let Err(error) = Connection::require_open(connection.socket) {
            discard();
            return Ok(Outcome::Denied(error.to_string()));
        }
        let enabling = matches!(outgoing, joint::Command::HoldAndEnable);
        let result = (|| {
            let _dispatch = expiration.device_io()?;
            let mut ordinary = self.ordinary.lock().unwrap();
            self.device_submit(&mut ordinary, grant, transaction, end, outgoing, || {
                let body = body.as_ref().map(BodyFrame::lock_available).transpose()?;
                Connection::require_open(connection.socket)?;
                Ok(body)
            })
        })();
        if enabling
            && let Some(stream) = scheduler.filter(|stream| stream.requires_confirmed_enable())
        {
            let confirmed = result
                .as_ref()
                .is_ok_and(|receipt| self.confirmed_receipt(transaction, receipt, &scope, end));
            if confirmed {
                stream.confirm_enable();
            } else {
                // Capacity covers one enable original. After an uncertain
                // enable, fence the generation before any new submission.
                let owner = self
                    .gate
                    .lock()
                    .unwrap()
                    .phase
                    .owner()
                    .filter(|owner| owner.grant == grant)
                    .cloned();
                if let Some(owner) = owner {
                    let _ = self.close(&owner, None);
                }
            }
        }
        match result {
            Ok(receipt) => self.receipt(transaction, &receipt, &scope),
            Err(error) => Ok(Outcome::Denied(error.to_string())),
        }
    }

    pub(super) fn confirmed_receipt(
        &self,
        transaction: DeviceTransaction,
        receipt: &joint::Receipt,
        scope: &JointScope,
        end: Instant,
    ) -> bool {
        self.receipt_matches(transaction, receipt, scope)
            && receipt.axes.iter().all(|axis| {
                axis.observed_at <= end
                    && matches!(
                        axis.adoption,
                        hw::Adoption::Adopted | hw::Adoption::AlreadySatisfied
                    )
            })
    }

    pub(super) fn feedback_end(&self, deadline: Instant) -> io::Result<Instant> {
        let now = Instant::now();
        now.checked_add(self.binding.config.body().max_feedback_age)
            .map(|fresh| fresh.min(deadline))
            .and_then(|bound| bound.checked_sub(self.binding.config.body().adoption_margin))
            .filter(|end| *end > now)
            .ok_or_else(|| invalid("insufficient feedback and adoption budget"))
    }
    pub(super) fn read_cycle<'a>(
        &self,
        body: &mut B,
        tx: DeviceTransaction,
        mode: &'a Mode,
        end: Instant,
        scope: &JointScope,
        read: CycleRead,
    ) -> io::Result<CycleFeedback<'a>> {
        let requirement = match read {
            CycleRead::Enable => FeedbackRequirement::Stopped,
            CycleRead::Positions => FeedbackRequirement::Active,
        };
        let transaction = hw_tx(tx);
        let result = body.read_cycle(transaction, &[], end).and_then(|batch| {
            self.feed
                .feedback(observation::FeedbackSource::Transaction(tx), &batch);
            // The provider uses this same batch to prepare the writes.
            let binding = self.binding.config.body();
            let earliest = end.checked_sub(binding.max_feedback_age - binding.adoption_margin);
            binding.samples(
                &self.joints,
                &batch,
                mode.body_mode().synchronized_feedback,
                earliest,
                requirement,
                |id| scope.covers(id),
            )?;
            let body = mode
                .body()
                .map(|(source, max_age, max_span)| {
                    let through = end
                        .checked_add(binding.adoption_margin)
                        .ok_or(io::ErrorKind::InvalidInput)?;
                    source.observe(&batch, through, max_age, max_span)
                })
                .transpose()?;
            if matches!(read, CycleRead::Enable) {
                crate::policy::qualify_entry(mode, &self.joints, scope, &batch, body.as_ref())?;
            } else if body.is_some()
                && !batch
                    .samples
                    .iter()
                    .filter(|(id, _)| scope.covers(*id))
                    .all(|(_, sample)| sample.as_ref().is_ok_and(|sample| sample.torque_enabled))
            {
                return Err(invalid("walk requires enabled joints"));
            }
            Ok(CycleFeedback { batch, body })
        });
        if result.is_err() {
            body.discard_cycle(transaction);
        }
        result
    }
    pub(super) fn device_submit<G>(
        &self,
        body: &mut B,
        grant: u64,
        tx: DeviceTransaction,
        end: Instant,
        command: joint::Command,
        qualify: impl FnOnce() -> io::Result<G>,
    ) -> io::Result<joint::Receipt> {
        let tx = hw_tx(tx);
        let enabling = matches!(&command, joint::Command::HoldAndEnable);
        let result = body.submit_guarded(tx, command, end, || {
            let gate = dispatch_gate(&self.gate, grant, tx.generation.get(), end)?;
            if enabling {
                require_enable_allowed(&gate)?;
            }
            let qualified = qualify()?;
            if Instant::now() >= end {
                return Err(dispatch_timeout());
            }
            if !enabling
                && let Some(owner) = gate.phase.owner()
                && owner.scheduler.as_ref().is_some_and(|s| s.manual())
            {
                let expiration = owner.expiration.as_ref().unwrap();
                let current = expiration.authority_until().ok_or_else(dispatch_timeout)?;
                let required = end.checked_add(self.binding.config.body().adoption_margin);
                if self
                    .instant_at(current)
                    .zip(required)
                    .is_none_or(|(until, through)| until < through)
                {
                    // Renewals use this same Gate. Claim an insufficient lease
                    // here, before the provider can accept the original.
                    expiration.claim_manual_cutoff(current);
                    return Err(dispatch_timeout());
                }
            }
            // The provider holds the guards through acceptance and releases
            // them before device I/O.
            Ok((gate, qualified))
        });
        result.or_else(|error| {
            body.discard_cycle(tx);
            // A possible dispatch must have an original receipt. A conflicting
            // request cannot claim the existing receipt as its own.
            if error.kind() == io::ErrorKind::AlreadyExists {
                return Err(error);
            }
            body.query(tx).cloned().ok_or(error)
        })
    }
    pub(super) fn receipt_matches(
        &self,
        transaction: DeviceTransaction,
        receipt: &joint::Receipt,
        scope: &JointScope,
    ) -> bool {
        hw_tx(transaction) == receipt.transaction
            && receipt.axes.len() == scope.len(self.joints.len())
            && receipt
                .axes
                .iter()
                .zip(self.scoped_joints(scope))
                .all(|(axis, joint)| axis.id == joint.device.id)
    }

    pub(super) fn receipt(
        &self,
        transaction: DeviceTransaction,
        receipt: &joint::Receipt,
        scope: &JointScope,
    ) -> io::Result<Outcome> {
        if !self.receipt_matches(transaction, receipt, scope) {
            return Err(invalid("invalid device receipt scope or assembly order"));
        }
        let mut axes = Vec::with_capacity(receipt.axes.len());
        for (a, joint) in receipt.axes.iter().zip(self.scoped_joints(scope)) {
            axes.push(AxisOutcome {
                joint: joint.device.name.clone(),
                axis: a.id,
                transmission: map_transmission(a.transmission),
                adoption: map_adoption(a.adoption),
                observed: Some(self.stamp(a.observed_at)?),
                evidence: a.evidence.clone(),
            });
        }
        Ok(Outcome::Submitted { transaction, axes })
    }
}

impl<B: Device> Core<B> {
    fn scoped_joints<'a>(&'a self, scope: &'a JointScope) -> impl Iterator<Item = &'a BoundJoint> {
        self.joints
            .iter()
            .filter(|joint| scope.covers(joint.device.id))
    }

    pub(super) fn unknown(&self, transaction: DeviceTransaction, scope: &JointScope) -> Outcome {
        Outcome::Submitted {
            transaction,
            axes: self
                .scoped_joints(scope)
                .map(|joint| AxisOutcome {
                    joint: joint.device.name.clone(),
                    axis: joint.device.id,
                    transmission: api::Transmission::PartialOrUnknown,
                    adoption: api::Adoption::Unknown,
                    observed: None,
                    evidence: "dispatch intent recorded; original device receipt unavailable"
                        .into(),
                })
                .collect(),
        }
    }
}

pub(super) fn hw_tx(tx: DeviceTransaction) -> hw::Transaction {
    hw::Transaction::new(hw::Generation(tx.generation), hw::RequestNumber(tx.request))
}

pub(crate) fn map_transmission(transmission: hw::Transmission) -> api::Transmission {
    match transmission {
        hw::Transmission::Sent => api::Transmission::Sent,
        hw::Transmission::NotSent => api::Transmission::NotSent,
        hw::Transmission::PartialOrUnknown => api::Transmission::PartialOrUnknown,
    }
}

pub(crate) fn map_adoption(adoption: hw::Adoption) -> api::Adoption {
    match adoption {
        hw::Adoption::Adopted => api::Adoption::Adopted,
        hw::Adoption::AlreadySatisfied => api::Adoption::AlreadySatisfied,
        hw::Adoption::NotAdopted => api::Adoption::NotAdopted,
        hw::Adoption::Unknown => api::Adoption::Unknown,
    }
}
