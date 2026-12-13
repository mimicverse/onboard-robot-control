// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::{
    Core, SessionSource,
    binding::ReferenceInput,
    cycle_queue,
    device::{CycleRead, hw_tx},
    grant::{ClosePlan, Owner, Protection, dispatch_gate},
    invalid, playback,
    policy::Tracking,
    tracking::{
        Candidate, ManualAction, ManualAdoption, ManualRequest, ManualSample, PlanGrid, Reference,
        SLOT_BASE, Target, Wake,
    },
};
use onboard_hardware_sdk::joint::{Control as JointControl, Receipt as JointReceipt};
use onboard_robot_control_sdk::{
    BodyVelocity, Command, DeviceTransaction, ManualLocomotionPhase, ManualMotionClosure,
    MotionEnd, Outcome, Request, StepControl, TransitionProgress, WalkGrid,
};
use std::{
    io,
    num::NonZeroUsize,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

enum SlotResult {
    Original {
        receipt: JointReceipt,
        confirmed: bool,
        control: StepControl,
    },
    PausedForHandoff,
    Skipped(&'static str),
    Failed(&'static str, io::Error),
}
struct Slot {
    operation: u64,
    offset: u32,
    transaction: DeviceTransaction,
    plan: Option<PlanGrid>,
    outcome: SlotResult,
}

enum TrackEvent {
    Slot(Slot),
    GridClosed,
    End(Option<Protection>),
}

struct ManualEvent {
    operation: u64,
    outcome: Outcome,
    retired_after_commit: Option<DeviceTransaction>,
    command_receipt: bool,
    cycle_failure: Option<ManualCycleFailure>,
}

struct ManualCycleFailure {
    transaction: DeviceTransaction,
    slot_deadline: Instant,
    stage_deadline: Instant,
    observed_at: Instant,
    stage: &'static str,
    detail: ManualFailureDetail,
}

enum ManualFailureDetail {
    Error(CycleError),
    Skipped(&'static str),
    Retirement(DeviceTransaction, CycleError),
}

struct CycleError {
    kind: io::ErrorKind,
    raw_os_error: Option<i32>,
    rejection: Option<Box<super::policy::SlotRejection>>,
}

impl From<io::Error> for CycleError {
    fn from(error: io::Error) -> Self {
        Self {
            kind: error.kind(),
            raw_os_error: error.raw_os_error(),
            rejection: error.into_inner().and_then(|inner| inner.downcast().ok()),
        }
    }
}

struct ManualMotion {
    request: ManualRequest,
    first: Option<ManualAdoption>,
    offset: u32,
    observation: u64,
    completed: bool,
    preparing_walk: bool,
    last_velocity: BodyVelocity,
    target: Option<(Option<BodyVelocity>, Arc<Target>)>,
}

const ZERO_VELOCITY: BodyVelocity = BodyVelocity {
    forward_m_per_s: 0.0,
    lateral_m_per_s: 0.0,
    yaw_rad_per_s: 0.0,
};

impl ManualMotion {
    fn candidate(
        &mut self,
        deadline: Instant,
        period: Duration,
        slots: u32,
        commanded_velocity: Option<BodyVelocity>,
        feedback_transition: bool,
    ) -> Candidate {
        if self
            .target
            .as_ref()
            .is_none_or(|(velocity, _)| *velocity != commanded_velocity)
        {
            let target = match commanded_velocity {
                Some(velocity) => Target::Walk(velocity),
                None => Target::Transition,
            };
            self.target = Some((commanded_velocity, Arc::new(target)));
        }
        let (elapsed, remaining) = if commanded_velocity.is_some() {
            (Duration::ZERO, 1)
        } else {
            let offset = if feedback_transition {
                self.offset
            } else if self.completed {
                slots
            } else {
                self.offset.min(slots - 1)
            };
            (period * offset, slots.saturating_sub(self.offset).max(1))
        };
        Candidate {
            entry: false,
            expires: deadline + period,
            observation: self.observation,
            target: Arc::clone(&self.target.as_ref().unwrap().1),
            elapsed,
            remaining_slots: remaining,
            deadline,
        }
    }

    fn commanded_velocity(&self, mode: &ReferenceInput, period: Duration) -> Option<BodyVelocity> {
        match (self.request.action, mode) {
            (ManualAction::Walk(velocity), ReferenceInput::Walk(walk)) => {
                Some(walk.manual_velocity(self.last_velocity, velocity, period))
            }
            (ManualAction::Transition, ReferenceInput::Transition(_)) => None,
            _ => unreachable!("authorized manual mode and motion reference agree"),
        }
    }
}

#[cfg(test)]
#[test]
fn manual_walk_keeps_the_walk_reference_at_zero() {
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut motion = ManualMotion {
        request: ManualRequest {
            operation: 1,
            number: 1,
            action: ManualAction::Walk(ZERO_VELOCITY),
            deadline,
        },
        first: None,
        offset: 0,
        observation: 7,
        completed: false,
        preparing_walk: false,
        last_velocity: ZERO_VELOCITY,
        target: None,
    };
    let candidate = motion.candidate(
        deadline,
        Duration::from_millis(20),
        80,
        Some(ZERO_VELOCITY),
        false,
    );
    assert_eq!(candidate.observation, 7);
    assert!(matches!(&*candidate.target, Target::Walk(velocity) if *velocity == ZERO_VELOCITY));
}

fn adopt_manual_request(
    active: &mut Option<ManualMotion>,
    request: crate::tracking::ManualRequest,
    sender: &mut cycle_queue::Sender<ManualEvent>,
) -> bool {
    let reason = if Instant::now() >= request.deadline {
        Some("motion request expired before a cycle could adopt it")
    } else if request.action == ManualAction::Transition && active.is_some() {
        Some("the selected transition has already started")
    } else if active.as_ref().is_some_and(|motion| motion.preparing_walk) {
        Some("walk velocity can change after home pose preparation")
    } else {
        None
    };
    if let Some(reason) = reason {
        return sender
            .try_send(ManualEvent {
                operation: request.operation,
                outcome: Outcome::Denied(reason.into()),
                retired_after_commit: None,
                command_receipt: true,
                cycle_failure: None,
            })
            .is_ok();
    }
    let previous = active.take();
    *active = Some(ManualMotion {
        request,
        first: None,
        offset: 0,
        observation: previous.as_ref().map_or(0, |motion| motion.observation),
        completed: false,
        preparing_walk: false,
        last_velocity: previous
            .as_ref()
            .map_or(ZERO_VELOCITY, |motion| motion.last_velocity),
        target: previous.and_then(|motion| motion.target),
    });
    true
}

impl<B: JointControl + Send + 'static> Core<B> {
    pub(super) fn schedule(
        &self,
        source: &SessionSource,
        connection: u64,
        id: u64,
        request: Request,
    ) -> io::Result<Outcome> {
        if matches!(
            &request,
            Request::Submit {
                command: Command::WalkVelocity { .. } | Command::SelectTransition { .. },
                ..
            }
        ) {
            return self.schedule_manual(source, connection, id, request);
        }
        let Request::Submit {
            grant,
            command,
            until,
            ..
        } = request
        else {
            unreachable!()
        };
        let result = (|| {
            let end = self.deadline(&until)?;
            let owner = self.active(source, connection, grant)?;
            if owner.until.is_some_and(|end| until.ns > end) {
                return Err(invalid("reference outlives grant"));
            }
            let stream = owner
                .scheduler
                .ok_or_else(|| invalid("reference requires an active policy"))?;
            if stream.manual() {
                return Err(invalid(
                    "finite reference cannot be used in a manual locomotion grant",
                ));
            }
            let mode = self.binding.config.modes[owner.mode].tracking().unwrap();
            if mode.policy.evaluator.requires_manual_grid() {
                return Err(invalid("policy requires a manual locomotion grant"));
            }
            let (sequence, count, target) =
                self.parse_schedule_target(&owner.scope, mode, command)?;
            let first = stream.reserve(sequence, count, end, &target)?;
            Ok((stream, first, owner.generation, end, count, target))
        })();
        let (stream, first, generation, deadline, count, target) = match result {
            Ok(v) => v,
            Err(e) => {
                let out = Outcome::Denied(e.to_string());
                self.record.save_submission(id, &out, true)?;
                return Ok(out);
            }
        };
        let is_plan = target.is_plan();
        let transaction = DeviceTransaction {
            generation,
            request: SLOT_BASE + first,
        };
        // Record the entire bounded effect range before making any work visible.
        let unconfirmed = Outcome::ReferenceUnconfirmed {
            grant,
            first: transaction,
            slots: count,
        };
        self.record.save_submission(id, &unconfirmed, false)?;
        let reference = Reference {
            operation: id,
            target: Arc::new(target),
            first,
            count,
            deadline,
        };
        let published = if is_plan {
            // The existing device owner orders this check and publication
            // against both preparation and short admission of HoldAndEnable.
            // The durable intent above precedes this section.
            (|| {
                let body = self
                    .ordinary
                    .try_lock()
                    .map_err(|_| io::ErrorKind::WouldBlock)?;
                {
                    let _gate = dispatch_gate(&self.gate, grant, generation, deadline)?;
                    body.require_receipt_capacity(
                        onboard_hardware_sdk::Generation(generation),
                        NonZeroUsize::new(count as usize).expect("nonempty plan"),
                        deadline,
                    )?;
                }
                stream.publish(reference, || drop(body))
            })()
        } else {
            stream.publish(reference, || {})
        };
        let outcome = match published {
            Ok(start) if is_plan => {
                let grid = self.walk_grid(
                    grant,
                    generation,
                    PlanGrid {
                        start,
                        first,
                        count,
                        period: stream.period(),
                    },
                )?;
                return self.record.publish_plan(id, &unconfirmed, grid);
            }
            Ok(_) => Outcome::Scheduled {
                grant,
                first: transaction,
                slots: count,
            },
            Err(error) => Outcome::Denied(error.to_string()),
        };
        self.record.save_submission(id, &outcome, true)?;
        Ok(outcome)
    }

    fn parse_schedule_target(
        &self,
        scope: &crate::binding::JointScope,
        mode: &crate::TrackingMode,
        command: Command,
    ) -> io::Result<(u64, u32, Target)> {
        match (command, &mode.policy.input) {
            (
                Command::Reference {
                    sequence,
                    slots,
                    positions,
                },
                ReferenceInput::Positions,
            ) => {
                self.binding
                    .config
                    .body()
                    .validate_targets(&positions, scope)?;
                Ok((sequence, slots.get(), Target::Positions(positions)))
            }
            (
                Command::Playback {
                    sequence,
                    mut waypoints,
                },
                ReferenceInput::Playback(joints),
            ) => {
                let count = playback::plan(
                    self.binding.config.body(),
                    &self.joints,
                    joints,
                    mode.period,
                    &mut waypoints,
                )?;
                Ok((sequence, count, Target::Playback(waypoints)))
            }
            (
                Command::Walk {
                    sequence,
                    slots,
                    velocity,
                },
                ReferenceInput::Walk(walk),
            ) => {
                if !walk.admits(velocity) {
                    return Err(invalid("walk velocity outside binding"));
                }
                Ok((sequence, slots.get(), Target::Walk(velocity)))
            }
            (Command::WalkPlan { sequence, segments }, ReferenceInput::Walk(walk)) => {
                if segments.is_empty() {
                    return Err(invalid("walk plan has no segments"));
                }
                let mut count = 0u32;
                let mut terminal_zero_slots = 0;
                let mut targets = Vec::with_capacity(segments.len());
                for segment in segments {
                    if !walk.admits(segment.velocity) {
                        return Err(invalid("walk velocity outside binding"));
                    }
                    count = count
                        .checked_add(segment.slots.get())
                        .filter(|count| *count <= mode.slots.get())
                        .ok_or_else(|| invalid("walk plan exceeds activation slot capacity"))?;
                    let velocity = segment.velocity;
                    if velocity.forward_m_per_s == 0.0
                        && velocity.lateral_m_per_s == 0.0
                        && velocity.yaw_rad_per_s == 0.0
                    {
                        terminal_zero_slots += segment.slots.get();
                    } else {
                        terminal_zero_slots = 0;
                    }
                    let end = mode
                        .period
                        .checked_mul(count)
                        .ok_or_else(|| invalid("walk plan duration out of range"))?;
                    targets.push((end, segment.velocity));
                }
                if terminal_zero_slots == count {
                    terminal_zero_slots = 0;
                }
                Ok((
                    sequence,
                    count,
                    Target::WalkPlan {
                        segments: targets,
                        terminal_zero_slots,
                    },
                ))
            }
            (Command::Transition { sequence }, ReferenceInput::Transition(_)) => {
                let schedule = mode
                    .transition_schedule()
                    .ok_or_else(|| invalid("transition schedule differs from the bound grid"))?;
                Ok((sequence, schedule.slots.get(), Target::Transition))
            }
            _ => Err(invalid("reference does not match the active policy")),
        }
    }

    fn schedule_manual(
        &self,
        source: &SessionSource,
        connection: u64,
        id: u64,
        request: Request,
    ) -> io::Result<Outcome> {
        let Request::Submit {
            number,
            grant,
            command,
            until,
        } = request
        else {
            unreachable!();
        };
        let prepared = (|| {
            let deadline = self.deadline(&until)?;
            let owner = self.active(source, connection, grant)?;
            let stream = owner
                .scheduler
                .filter(|stream| stream.manual())
                .ok_or_else(|| invalid("motion requires the original manual locomotion grant"))?;
            let (name, action) = match command {
                Command::WalkVelocity { mode, velocity } => (mode, ManualAction::Walk(velocity)),
                Command::SelectTransition { mode } => (mode, ManualAction::Transition),
                _ => unreachable!(),
            };
            let mode = &self.binding.config.modes[owner.mode];
            if mode.name != name {
                return Err(invalid("motion mode differs from the selected action"));
            }
            match (&mode.tracking().unwrap().policy.input, action) {
                (ReferenceInput::Walk(walk), ManualAction::Walk(velocity))
                    if walk.admits(velocity) => {}
                (ReferenceInput::Transition(_), ManualAction::Transition) => {}
                _ => return Err(invalid("motion command is outside the bound mode")),
            }
            let request = ManualRequest {
                operation: id,
                number,
                action,
                deadline,
            };
            Ok((stream, request))
        })();
        let (stream, request) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                let denied = Outcome::Denied(error.to_string());
                self.record.save_submission(id, &denied, true)?;
                return Ok(denied);
            }
        };
        self.record.save_submission(
            id,
            &Outcome::ManualMotionUnconfirmed {
                grant,
                first_adoption: None,
            },
            false,
        )?;
        if let Err(error) = stream.publish_manual(request) {
            let denied = Outcome::Denied(error.to_string());
            self.record.save_submission(id, &denied, true)?;
            return Ok(denied);
        }
        Ok(Outcome::Pending)
    }

    fn walk_grid(&self, grant: u64, generation: u64, plan: PlanGrid) -> io::Result<WalkGrid> {
        Ok(WalkGrid {
            grant,
            first: DeviceTransaction {
                generation,
                request: SLOT_BASE + plan.first,
            },
            slots: plan.count,
            started_at: self.stamp(plan.start)?,
            period_ns: u64::try_from(plan.period.as_nanos()).map_err(io::Error::other)?,
        })
    }

    pub(super) fn track(self: Arc<Self>, owner: Owner, mut trackers: Vec<Tracking>) {
        let stream = owner.scheduler.as_ref().unwrap();
        if stream.manual() {
            return self.track_manual(&owner, &mut trackers);
        }
        let mode = self.binding.config.modes[owner.mode].tracking().unwrap();
        // Room for every slot, grid closure, and physical protection result.
        let capacity = NonZeroUsize::new(mode.slots.get() as usize + 2).unwrap();
        let (attach, mut results) = cycle_queue::bounded(capacity);
        let writer = Arc::clone(&self);
        let record_owner = owner.clone();
        let record_stream = Arc::clone(stream);
        let ledger = self.spawn_worker(move || {
            let mut protection = None;
            let mut finished = false;
            let mut protection_pending = false;
            let mut plan = None;
            let mut adopted_slots = 0;
            let mut sealed = true;
            while let Some(event) = results.recv() {
                let slot = match event {
                    TrackEvent::Slot(slot) => slot,
                    TrackEvent::GridClosed => {
                        finished = true;
                        protection_pending = true;
                        break;
                    }
                    TrackEvent::End(result) => {
                        protection = result;
                        finished = true;
                        break;
                    }
                };
                let adopted = slot.plan.is_some()
                    && matches!(
                        &slot.outcome,
                        SlotResult::Original {
                            confirmed: true,
                            ..
                        }
                    );
                let outcome = match slot.outcome {
                    SlotResult::Original { receipt, .. } => writer
                        .receipt(slot.transaction, &receipt, &record_owner.scope)
                        .unwrap_or_else(|_| writer.unknown(slot.transaction, &record_owner.scope)),
                    SlotResult::PausedForHandoff => {
                        Outcome::Denied("paused for powered handoff".into())
                    }
                    SlotResult::Skipped(why) => Outcome::Denied(why.into()),
                    SlotResult::Failed(_, e) => Outcome::Denied(e.to_string()),
                };
                if let Some(grid) = slot.plan {
                    plan = Some((slot.operation, grid));
                }
                if writer
                    .record
                    .save_slot(slot.operation, slot.offset, &outcome)
                    .is_err()
                {
                    sealed = false;
                    let _ = writer.close(&record_owner, None);
                } else if adopted {
                    adopted_slots += 1;
                }
            }
            let skipped =
                Outcome::Denied("reference did not win this slot or activation closed".into());
            while let Some(slot) = record_stream.take_skipped() {
                if let Some(grid) = slot.plan {
                    plan = Some((slot.operation, grid));
                }
                if writer
                    .record
                    .save_slot(slot.operation, slot.offset, &skipped)
                    .is_err()
                {
                    sealed = false;
                    let _ = writer.close(&record_owner, None);
                }
            }
            let mut unconfirmed_plan = plan.is_some();
            if sealed
                && finished
                && let (Some((operation, plan)), Some((stopped, reason))) =
                    (plan, record_stream.stopped())
            {
                unconfirmed_plan = writer
                    .save_plan_end(
                        &record_owner,
                        operation,
                        plan,
                        adopted_slots,
                        stopped,
                        reason,
                    )
                    .is_err();
                if unconfirmed_plan {
                    let _ = writer.close(&record_owner, None);
                }
            }
            if protection_pending && let Some(TrackEvent::End(result)) = results.recv() {
                protection = result;
            }
            if let Some(result) = protection {
                let _ = writer.settle_protection(&record_owner, result, None);
            }
            writer
                .record
                .finish_slots(record_owner.grant, unconfirmed_plan || !sealed);
        });
        let mut sender = attach(ledger);
        let protect_at = loop {
            let slot = match stream.next() {
                Wake::Slot(slot) => slot,
                Wake::Missing(cutoff) => break Some(cutoff),
                Wake::Manual { .. } => unreachable!("manual grid has a manual runner"),
                Wake::Closed => break None,
            };
            let transaction = DeviceTransaction {
                generation: owner.device.unwrap(),
                request: SLOT_BASE + slot.index,
            };
            let cutoff = slot.candidate.as_ref().map(|candidate| candidate.deadline);
            let mut missed = false;
            let outcome = match slot.candidate.as_ref() {
                Some(candidate) => match self.feedback_end(candidate.deadline) {
                    Ok(end) => self.cycle(
                        &mut trackers[0],
                        &owner,
                        owner.mode,
                        candidate,
                        transaction,
                        end,
                        None,
                    ),
                    Err(_) => {
                        missed = true;
                        SlotResult::Failed("feedback budget", io::ErrorKind::TimedOut.into())
                    }
                },
                None => SlotResult::Skipped("reference did not win this slot or activation closed"),
            };
            let protect = match &outcome {
                SlotResult::Original { confirmed, .. } => !confirmed,
                SlotResult::PausedForHandoff | SlotResult::Skipped(_) => false,
                SlotResult::Failed(..) => true,
            };
            let final_grid_end = slot
                .plan
                .filter(|plan| {
                    slot.offset + 1 == plan.count
                        && matches!(
                            &outcome,
                            SlotResult::Original {
                                confirmed: true,
                                ..
                            }
                        )
                })
                .map(|plan| plan.start + plan.period * plan.count);
            let failed = sender
                .try_send(TrackEvent::Slot(Slot {
                    operation: slot.operation,
                    offset: slot.offset,
                    transaction,
                    plan: slot.plan,
                    outcome,
                }))
                .is_err();
            if failed || protect {
                let now = Instant::now();
                let started = cutoff.map_or(now, |at| now.min(at));
                stream.close_at(
                    started,
                    if missed {
                        MotionEnd::MissingSlot
                    } else {
                        MotionEnd::Protected
                    },
                );
                break Some(started);
            }
            if let Some(end) = final_grid_end
                && let Some(started) = stream.finish_plan(end)
            {
                break Some(started);
            }
        };
        // The closed grid fences further dispatch. Send its terminal marker
        // after the last slot fact, before any synchronous device protection.
        let _ = sender.try_send(TrackEvent::GridClosed);
        let protection =
            protect_at.and_then(|started| match self.plan_close(&owner, false, started) {
                ClosePlan::Protected(_, result) => Some(result),
                _ => None,
            });
        if let Err(TrackEvent::End(Some(protection))) = sender.try_send(TrackEvent::End(protection))
        {
            let _ = self.settle_protection(&owner, protection, None);
        }
    }

    fn track_manual(self: &Arc<Self>, owner: &Owner, trackers: &mut [Tracking]) {
        let stream = owner.scheduler.as_ref().unwrap();
        let slots = stream.manual_slots().unwrap().get();
        let tracker = &mut trackers[0];
        let mode = self.binding.config.modes[owner.mode].tracking().unwrap();
        let feedback_transition = mode.policy.evaluator.feedback_transition();
        let (mut sender, committed) = self.spawn_manual_ledger_writer(owner, stream);
        let mut active: Option<ManualMotion> = None;
        let mut interrupted = None;
        let mut issued = 0;
        let mut cycle_failure = None;
        let mut pending_retire = std::collections::VecDeque::new();
        let stop = loop {
            let (index, at, deadline, handoff_epoch, next) = match stream.next_manual(&mut issued) {
                Wake::Manual {
                    index,
                    at,
                    deadline,
                    handoff_epoch,
                    request,
                } => (index, at, deadline, handoff_epoch, request),
                Wake::Missing(at) => break Some(at),
                Wake::Closed => break None,
                _ => unreachable!("manual runner only dispatches manual cycles"),
            };
            let handoff_interrupted =
                || stream.is_handoff_paused() || stream.handoff_epoch() != handoff_epoch;
            if handoff_interrupted() {
                issued -= 1;
                if let Some(request) = next {
                    stream.restore_manual_request(request);
                }
                continue;
            }
            if let Some(request) = next
                && !adopt_manual_request(&mut active, request, &mut sender)
            {
                break Some(at);
            }
            let Some(motion) = &mut active else {
                break Some(at);
            };
            let deadline = if motion.first.is_none() {
                deadline.min(motion.request.deadline)
            } else {
                deadline
            };
            let velocity = motion.commanded_velocity(&mode.policy.input, stream.period());
            let transaction = DeviceTransaction {
                generation: owner.device.unwrap(),
                request: SLOT_BASE + index,
            };
            let failure = |stage, detail, stage_deadline, observed_at| ManualCycleFailure {
                transaction,
                slot_deadline: deadline,
                stage_deadline,
                observed_at,
                stage,
                detail,
            };
            pending_retire.extend(committed.try_iter());
            let mut retire_failure = None;
            let mut retire_paused = false;
            while let Some(tx) = pending_retire.front().copied() {
                match self.retire_manual_cycle(owner, tx) {
                    Ok(()) => {
                        pending_retire.pop_front();
                    }
                    Err(error)
                        if error.kind() == io::ErrorKind::WouldBlock && handoff_interrupted() =>
                    {
                        retire_paused = true;
                        break;
                    }
                    Err(error) => {
                        retire_failure = Some((tx, error));
                        break;
                    }
                }
            }
            if retire_paused {
                issued -= 1;
                continue;
            }
            if let Some((tx, error)) = retire_failure {
                cycle_failure = Some(failure(
                    "receipt retirement",
                    ManualFailureDetail::Retirement(
                        DeviceTransaction {
                            generation: tx.generation,
                            request: tx.request,
                        },
                        error.into(),
                    ),
                    deadline,
                    Instant::now(),
                ));
                break Some(at);
            }
            // HWI binds preparation and acceptance to the same deadline.
            // The admission guard checks current authorization for that window.
            let end = match self.feedback_end(deadline) {
                Ok(end) => end,
                Err(_) if handoff_interrupted() => {
                    issued -= 1;
                    continue;
                }
                Err(error) => {
                    cycle_failure = Some(failure(
                        "feedback budget",
                        ManualFailureDetail::Error(error.into()),
                        deadline,
                        Instant::now(),
                    ));
                    break Some(at);
                }
            };
            let mut candidate = motion.candidate(
                deadline,
                stream.period(),
                slots,
                velocity,
                feedback_transition,
            );
            candidate.entry = index == 0;
            let result = self.cycle(
                tracker,
                owner,
                owner.mode,
                &candidate,
                transaction,
                end,
                Some(handoff_epoch),
            );
            let (receipt, control) = match result {
                SlotResult::Original {
                    receipt,
                    confirmed: true,
                    control,
                } => (receipt, control),
                SlotResult::Original { receipt, .. } if !motion.completed => {
                    let observed = self
                        .receipt(transaction, &receipt, &owner.scope)
                        .unwrap_or_else(|_| self.unknown(transaction, &owner.scope));
                    let Outcome::Submitted { axes, .. } = observed else {
                        unreachable!()
                    };
                    interrupted = Some((transaction, axes));
                    break Some(Instant::now().min(deadline));
                }
                SlotResult::PausedForHandoff => {
                    issued -= 1;
                    continue;
                }
                SlotResult::Failed(stage, error) => {
                    let observed_at = Instant::now();
                    cycle_failure = Some(failure(
                        stage,
                        ManualFailureDetail::Error(error.into()),
                        end,
                        observed_at,
                    ));
                    break Some(observed_at.min(deadline));
                }
                SlotResult::Skipped(reason) => {
                    let observed_at = Instant::now();
                    cycle_failure = Some(failure(
                        "dispatch skipped",
                        ManualFailureDetail::Skipped(reason),
                        end,
                        observed_at,
                    ));
                    break Some(observed_at.min(deadline));
                }
                SlotResult::Original { .. } => {
                    break Some(Instant::now().min(deadline));
                }
            };
            let velocity = velocity.map(|command| {
                if control.preparing_walk {
                    ZERO_VELOCITY
                } else {
                    command
                }
            });
            let adoption = ManualAdoption {
                number: motion.request.number,
                transaction,
                adopted_at: receipt
                    .axes
                    .iter()
                    .map(|axis| axis.observed_at)
                    .max()
                    .expect("an adopted locomotion scope contains joints"),
                commanded_velocity: velocity,
            };
            motion.observation += 1;
            if let Some(velocity) = velocity {
                motion.last_velocity = velocity;
            }
            let transition_complete = match control.transition {
                TransitionProgress::Scheduled => motion.offset >= slots,
                TransitionProgress::InProgress => false,
                TransitionProgress::Complete => true,
            };
            let terminal = motion.request.action == ManualAction::Transition
                && transition_complete
                && !motion.completed;
            motion.completed |= terminal;
            motion.offset = motion.offset.saturating_add(1);
            if !feedback_transition {
                motion.offset = motion.offset.min(slots);
            }
            motion.preparing_walk = control.preparing_walk;
            let phase = match motion.request.action {
                ManualAction::Walk(_) if motion.preparing_walk => {
                    ManualLocomotionPhase::AwaitingMotion
                }
                ManualAction::Walk(_) if velocity == Some(ZERO_VELOCITY) => {
                    ManualLocomotionPhase::Supporting
                }
                ManualAction::Walk(_) => ManualLocomotionPhase::Walking,
                ManualAction::Transition if motion.completed => ManualLocomotionPhase::Supporting,
                ManualAction::Transition => ManualLocomotionPhase::Transitioning,
            };
            stream.publish_manual_sample(ManualSample {
                phase,
                adoption: Some(adoption),
                valid_through: deadline + stream.period(),
            });
            let first = motion.first.is_none();
            let original = if let Some(initial) = motion.first {
                if terminal {
                    self.manual_adoption(initial).and_then(|first_adoption| {
                        Ok(Some(Outcome::ManualTransitionFinished {
                            first_adoption,
                            terminal_transaction: transaction,
                            completed_at: self.stamp(adoption.adopted_at)?,
                        }))
                    })
                } else {
                    Ok(None)
                }
            } else {
                motion.first = Some(adoption);
                if terminal {
                    self.manual_adoption(adoption).and_then(|first_adoption| {
                        Ok(Some(Outcome::ManualTransitionFinished {
                            first_adoption,
                            terminal_transaction: transaction,
                            completed_at: self.stamp(adoption.adopted_at)?,
                        }))
                    })
                } else {
                    self.manual_adoption(adoption)
                        .map(|adoption| Some(Outcome::ManualMotionAdopted(adoption)))
                }
            };
            match original {
                Ok(Some(outcome)) => {
                    if sender
                        .try_send(ManualEvent {
                            operation: motion.request.operation,
                            outcome,
                            retired_after_commit: Some(transaction),
                            command_receipt: first,
                            cycle_failure: None,
                        })
                        .is_err()
                    {
                        break Some(Instant::now().min(deadline));
                    }
                }
                Ok(None) => {
                    if let Err(error) = self.retire_manual_cycle(owner, transaction) {
                        if error.kind() == io::ErrorKind::WouldBlock && handoff_interrupted() {
                            pending_retire.push_back(transaction);
                        } else {
                            let observed_at = Instant::now();
                            cycle_failure = Some(failure(
                                "receipt retirement",
                                ManualFailureDetail::Retirement(transaction, error.into()),
                                end,
                                observed_at,
                            ));
                            break Some(observed_at.min(deadline));
                        }
                    }
                }
                Err(_) => break Some(Instant::now().min(deadline)),
            }
        };
        if let Some(started) = stop {
            stream.close_at(started, MotionEnd::Protected);
        }
        let terminal =
            self.build_terminal_manual_event(owner, stream, active, interrupted, cycle_failure);
        sender.finish(terminal);
        if let Some(started) = stop {
            let _ = self.close_at(owner, None, started);
        }
    }

    fn spawn_manual_ledger_writer(
        self: &Arc<Self>,
        owner: &Owner,
        stream: &Arc<crate::tracking::Scheduler>,
    ) -> (
        cycle_queue::Sender<ManualEvent>,
        mpsc::Receiver<DeviceTransaction>,
    ) {
        let (attach, mut events) =
            cycle_queue::bounded::<ManualEvent>(NonZeroUsize::new(3).unwrap());
        let (retire, committed) = mpsc::sync_channel(3);
        let ledger = Arc::clone(self);
        let record_owner = owner.clone();
        let record_stream = Arc::clone(stream);
        let writer = self.spawn_worker(move || {
            let mut failed = false;
            while let Some(event) = events.recv() {
                let saved = if let Some(failure) = event.cycle_failure {
                    let detail = ledger.format_manual_cycle_failure(record_owner.grant, failure);
                    ledger
                        .record
                        .save_manual_end(event.operation, &event.outcome, detail)
                } else {
                    ledger
                        .record
                        .save_submission(event.operation, &event.outcome, true)
                };
                if saved.is_err() {
                    failed = true;
                    let _ = ledger.close(&record_owner, None);
                    break;
                }
                if let Some(transaction) = event.retired_after_commit
                    && let Err(mpsc::TrySendError::Full(_)) = retire.try_send(transaction)
                {
                    let _ = ledger.close(&record_owner, None);
                }
                if event.command_receipt {
                    record_stream.finish_manual_receipt();
                }
            }
            if !failed && let Some(request) = record_stream.take_closed_manual_request() {
                let denied = Outcome::Denied("manual motion closed before dispatch".into());
                let _ = ledger
                    .record
                    .save_submission(request.operation, &denied, true);
            }
            // Any unresolved original becomes visibly unconfirmed when this
            // writer ends, including when persistence itself failed.
            ledger.record.finish_slots(record_owner.grant, true);
        });
        (attach(writer), committed)
    }

    fn format_manual_cycle_failure(
        &self,
        grant: u64,
        failure: ManualCycleFailure,
    ) -> serde_json::Value {
        let (error, skipped, retired_transaction) = match failure.detail {
            ManualFailureDetail::Error(error) => (Some(error), None, None),
            ManualFailureDetail::Skipped(reason) => (None, Some(reason), None),
            ManualFailureDetail::Retirement(transaction, error) => {
                (Some(error), None, Some(transaction))
            }
        };
        let rejection = error.as_ref().and_then(|error| error.rejection.as_deref());
        let reason = skipped.or_else(|| rejection.map(|slot| slot.reason));
        let observation = rejection.and_then(|slot| {
            let body = slot.body?;
            Some(serde_json::json!({
                "elapsed_ns": slot.elapsed.as_nanos(),
                "first_observed": self.stamp(body.first_observed).ok(),
                "last_observed": self.stamp(body.last_observed).ok(),
                "angular_velocity_rad_s": body.angular_velocity_rad_per_s,
                "projected_gravity": body.projected_gravity,
            }))
        });
        let input_overdue_ms = failure
            .observed_at
            .checked_duration_since(failure.slot_deadline)
            .map(|d| d.as_millis() as u64);
        let clock_regressed = failure.stage_deadline < failure.observed_at
            && failure.observed_at < failure.slot_deadline;
        serde_json::json!({
            "grant": grant,
            "slot": failure.transaction.request - SLOT_BASE,
            "transaction": failure.transaction,
            "stage": failure.stage,
            "observed_at": self.stamp(failure.observed_at).ok(),
            "slot_deadline": self.stamp(failure.slot_deadline).ok(),
            "stage_deadline": self.stamp(failure.stage_deadline).ok(),
            "input_overdue_ms": input_overdue_ms,
            "clock_regressed": clock_regressed,
            "error_kind": error.as_ref().map(|error| format!("{:?}", error.kind)),
            "raw_os_error": error.as_ref().and_then(|error| error.raw_os_error),
            "reason": reason,
            "slot_body_observation": observation,
            "retired_transaction": retired_transaction,
        })
    }

    fn build_terminal_manual_event(
        &self,
        owner: &Owner,
        stream: &crate::tracking::Scheduler,
        active: Option<ManualMotion>,
        interrupted: Option<(
            DeviceTransaction,
            Vec<onboard_robot_control_sdk::AxisOutcome>,
        )>,
        cycle_failure: Option<ManualCycleFailure>,
    ) -> Option<ManualEvent> {
        let motion = active.filter(|motion| !motion.completed)?;
        let closure = stream.stopped().and_then(|(at, reason)| {
            Some(ManualMotionClosure {
                grant: owner.grant,
                stopped_at: self.stamp(at).ok()?,
                reason,
            })
        });
        let first_adoption = motion
            .first
            .and_then(|first| self.manual_adoption(first).ok());
        let (outcome, diagnostic) = if let Some((transaction, axes)) = interrupted {
            (
                Outcome::ManualMotionInterrupted {
                    first_adoption,
                    transaction,
                    axes,
                    evidence: "manual cycle was not confirmed".into(),
                    closure,
                },
                None,
            )
        } else {
            let closure = closure?;
            (
                Outcome::ManualMotionEnded {
                    first_adoption,
                    stopped_at: closure.stopped_at,
                    reason: closure.reason,
                },
                cycle_failure.filter(|_| closure.reason == MotionEnd::Protected),
            )
        };
        Some(ManualEvent {
            operation: motion.request.operation,
            outcome,
            retired_after_commit: None,
            command_receipt: motion.first.is_none(),
            cycle_failure: diagnostic,
        })
    }

    fn retire_manual_cycle(&self, owner: &Owner, transaction: DeviceTransaction) -> io::Result<()> {
        let _io = owner.expiration.as_ref().unwrap().device_io()?;
        let mut body = self
            .ordinary
            .try_lock()
            .map_err(|_| io::ErrorKind::WouldBlock)?;
        body.retire_cycle_receipt(hw_tx(transaction))
    }
    fn save_plan_end(
        &self,
        owner: &Owner,
        operation: u64,
        plan: PlanGrid,
        adopted_slots: u32,
        stopped: Instant,
        reason: MotionEnd,
    ) -> io::Result<()> {
        let grid = self.walk_grid(owner.grant, owner.device.unwrap(), plan)?;
        let ended_at = self.stamp(stopped)?;
        self.record.save_submission(
            operation,
            &Outcome::WalkPlanFinished {
                grid,
                adopted_slots,
                ended_at,
                reason,
            },
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cycle(
        &self,
        tracker: &mut Tracking,
        owner: &Owner,
        mode_index: usize,
        candidate: &Candidate,
        tx: DeviceTransaction,
        end: Instant,
        expected_handoff_epoch: Option<u64>,
    ) -> SlotResult {
        let handoff_interrupted = || {
            owner.scheduler.as_ref().is_some_and(|stream| {
                stream.is_handoff_paused()
                    || expected_handoff_epoch.is_some_and(|epoch| stream.handoff_epoch() != epoch)
            })
        };
        // Revocation can fence while a cycle is in flight. Stop readback
        // waits within its original budget until this generation returns I/O.
        let _dispatch = match owner.expiration.as_ref().unwrap().device_io() {
            Ok(dispatch) => dispatch,
            Err(error) if error.kind() == io::ErrorKind::ConnectionAborted => {
                return SlotResult::Skipped("activation closed before device I/O");
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock && handoff_interrupted() => {
                return SlotResult::PausedForHandoff;
            }
            Err(error) => return SlotResult::Failed("device I/O reservation", error),
        };
        let mode = &self.binding.config.modes[mode_index];
        let feedback = {
            let Ok(mut body) = self.ordinary.try_lock() else {
                if handoff_interrupted() {
                    return SlotResult::PausedForHandoff;
                }
                return SlotResult::Failed("feedback lock", io::ErrorKind::WouldBlock.into());
            };
            match self.read_cycle(&mut body, tx, mode, end, &owner.scope, CycleRead::Positions) {
                Ok(feedback) => feedback,
                Err(error) => return SlotResult::Failed("feedback read", error),
            }
        };
        if candidate.entry
            && let Err(error) = super::policy::qualify_entry(
                mode,
                &self.joints,
                &owner.scope,
                &feedback.batch,
                feedback.body.as_ref(),
            )
        {
            if let Ok(mut body) = self.ordinary.try_lock() {
                body.discard_cycle(hw_tx(tx));
            }
            return SlotResult::Failed("entry qualification", error);
        }
        let step = match tracker.evaluate(
            candidate,
            &feedback,
            &self.joints,
            &mode.tracking().unwrap().policy,
            self.binding.config.body().max_feedback_age
                - self.binding.config.body().adoption_margin,
            end,
        ) {
            Ok(step) => step,
            Err(error) => {
                if let Ok(mut body) = self.ordinary.try_lock() {
                    body.discard_cycle(hw_tx(tx));
                }
                if error.kind() == io::ErrorKind::Interrupted {
                    return SlotResult::Skipped("activation closed before policy selection");
                }
                return SlotResult::Failed("policy evaluation", error);
            }
        };
        let mut body = match self.ordinary.try_lock() {
            Ok(body) => body,
            Err(_) => {
                if handoff_interrupted() {
                    return SlotResult::PausedForHandoff;
                }
                return SlotResult::Failed("submission lock", io::ErrorKind::WouldBlock.into());
            }
        };
        let feedback_transition = mode
            .tracking()
            .unwrap()
            .policy
            .evaluator
            .feedback_transition();
        let reported_progress = step.control.transition != TransitionProgress::Scheduled;
        if feedback_transition != reported_progress {
            body.discard_cycle(hw_tx(tx));
            return SlotResult::Failed(
                "policy completion",
                invalid("Transition progress differs from the bound policy"),
            );
        }
        if let onboard_hardware_sdk::joint::Command::Positions(goals) = &step.command
            && let Err(error) = self
                .binding
                .config
                .body()
                .check_tracking_error(&feedback.batch, goals)
        {
            body.discard_cycle(hw_tx(tx));
            return SlotResult::Failed("tracking error", error);
        }
        if step.control.actuation != tracker.applied_actuation() {
            let prepared = self.body_actuation.prepare_actuation(
                &mut body,
                hw_tx(tx),
                end,
                step.control.actuation,
            );
            if let Err(error) = prepared {
                body.discard_cycle(hw_tx(tx));
                return SlotResult::Failed("mode actuation", error);
            }
        }
        let receipt =
            match self.device_submit(&mut body, owner.grant, tx, end, step.command, || {
                feedback
                    .body
                    .as_ref()
                    .map(|body| body.lock_available())
                    .transpose()
            }) {
                Ok(receipt) => receipt,
                Err(error) => return SlotResult::Failed("device submission", error),
            };
        let confirmed = self.confirmed_receipt(tx, &receipt, &owner.scope, end);
        if confirmed {
            tracker.mark_actuation_applied(step.control.actuation);
            tracker.confirm(candidate.observation, tx, step.selection);
            self.body_dynamics
                .capture_confirmation(&mut body, &receipt, |adopted_at| self.stamp(adopted_at));
        }
        SlotResult::Original {
            receipt,
            confirmed,
            control: step.control,
        }
    }
}
