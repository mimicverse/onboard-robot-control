// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::binding::{ReferenceInput, TrackingMode, invalid};
use onboard_robot_control_sdk::{
    BodyVelocity, DeviceTransaction, JointPosition, JointWaypoint, ManualLocomotionPhase,
    MotionEnd, PolicyReference, monotonic_ns,
};
use std::{
    io,
    num::NonZeroU32,
    sync::{
        Arc, Mutex, OnceLock, TryLockError,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    thread::{self, Thread},
    time::{Duration, Instant},
};

/// Slots and discrete operations occupy disjoint halves of the device request number.
pub(super) const SLOT_BASE: u64 = 1 << 63;
const STOP_REASON_SHIFT: u32 = 62;
const STOP_TIME_MASK: u64 = (1 << STOP_REASON_SHIFT) - 1;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ManualAction {
    Walk(BodyVelocity),
    Transition,
}

#[derive(Clone, Copy)]
pub(super) struct ManualRequest {
    pub operation: u64,
    pub number: u64,
    pub action: ManualAction,
    pub deadline: Instant,
}

#[derive(Clone, Copy)]
pub(super) struct ManualAdoption {
    pub number: u64,
    pub transaction: DeviceTransaction,
    pub adopted_at: Instant,
    pub commanded_velocity: Option<BodyVelocity>,
}

#[derive(Clone, Copy)]
pub(super) struct ManualSample {
    pub phase: ManualLocomotionPhase,
    pub adoption: Option<ManualAdoption>,
    pub valid_through: Instant,
}

pub(super) struct Reference {
    pub operation: u64,
    pub target: Arc<Target>,
    pub first: u64,
    pub count: u32,
    pub deadline: Instant,
}

pub(super) enum Target {
    Positions(Vec<JointPosition>),
    Playback(Vec<JointWaypoint>),
    Walk(BodyVelocity),
    WalkPlan {
        segments: Vec<(Duration, BodyVelocity)>,
        terminal_zero_slots: u32,
    },
    Transition,
}

impl Target {
    pub fn is_plan(&self) -> bool {
        matches!(self, Self::WalkPlan { .. } | Self::Transition)
    }

    pub fn view(&self, elapsed: Duration, remaining_slots: u32) -> PolicyReference<'_> {
        match self {
            Self::Positions(positions) => PolicyReference::Positions(positions),
            Self::Playback(waypoints) => PolicyReference::Playback { waypoints, elapsed },
            Self::Walk(velocity) => PolicyReference::Walk(*velocity),
            Self::WalkPlan {
                segments,
                terminal_zero_slots,
            } => {
                let active = segments.partition_point(|(end, _)| *end <= elapsed);
                PolicyReference::WalkPlan {
                    velocity: segments[active].1,
                    remaining_slots,
                    terminal_zero_slots: *terminal_zero_slots,
                }
            }
            Self::Transition => PolicyReference::Transition { elapsed },
        }
    }
}

struct ScheduledReference {
    reference: Reference,
    offset: u32,
    at: Instant,
}

pub(super) struct Slot {
    pub operation: u64,
    pub offset: u32,
    pub index: u64,
    pub plan: Option<PlanGrid>,
    pub candidate: Option<Candidate>,
}

#[derive(Clone, Copy)]
pub(super) struct PlanGrid {
    pub start: Instant,
    pub first: u64,
    pub count: u32,
    pub period: Duration,
}

#[derive(Clone)]
pub(super) struct Candidate {
    pub entry: bool,
    pub expires: Instant,
    pub observation: u64,
    pub target: Arc<Target>,
    pub elapsed: Duration,
    pub remaining_slots: u32,
    pub deadline: Instant,
}

pub(super) enum Wake {
    Slot(Slot),
    Manual {
        index: u64,
        at: Instant,
        deadline: Instant,
        handoff_epoch: u64,
        request: Option<ManualRequest>,
    },
    Missing(Instant),
    Closed,
}

struct Window {
    issued: u64,
    planned: bool,
    last_sequence: Option<u64>,
    selected_walk_first: u64,
    references: std::collections::VecDeque<ScheduledReference>,
    observation: u64,
    manual_pending: Option<ManualRequest>,
}

/// One time grid and cutoff order for the activation.
pub(super) struct Scheduler {
    window: Mutex<Window>,
    // Publication updates this count under the window lock. Enable admission
    // reads it without contending with the tracking runner.
    committed: AtomicU32,
    anchor: (Instant, u64),
    cutoff_ns: AtomicU64,
    grant_end: Option<Instant>,
    stopped_ns: AtomicU64,
    runner: OnceLock<Thread>,
    period: Duration,
    budget: Duration,
    capacity: u32,
    single_reference: bool,
    manual_slots: Option<NonZeroU32>,
    enabled: AtomicBool,
    handoff_paused: AtomicBool,
    handoff_epoch: AtomicU64,
    manual_receipt_pending: AtomicBool,
    manual_sample: Mutex<Option<ManualSample>>,
}

impl Scheduler {
    pub fn new(
        mode: &TrackingMode,
        grant_end: Instant,
        anchor: (Instant, u64),
    ) -> io::Result<Self> {
        Self::with_mode(mode, Some(grant_end), None, anchor)
    }

    pub fn with_manual(
        mode: &TrackingMode,
        slots: NonZeroU32,
        anchor: (Instant, u64),
    ) -> io::Result<Self> {
        Self::with_mode(mode, None, Some(slots), anchor)
    }

    fn with_mode(
        mode: &TrackingMode,
        grant_end: Option<Instant>,
        manual_slots: Option<NonZeroU32>,
        anchor: (Instant, u64),
    ) -> io::Result<Self> {
        let mut references = std::collections::VecDeque::new();
        if grant_end.is_some() {
            references
                .try_reserve_exact(mode.slots.get() as usize)
                .map_err(io::Error::other)?;
        }
        Ok(Self {
            window: Mutex::new(Window {
                issued: 0,
                planned: false,
                last_sequence: None,
                selected_walk_first: 0,
                references,
                observation: 0,
                manual_pending: None,
            }),
            committed: AtomicU32::new(0),
            anchor,
            cutoff_ns: AtomicU64::new(0),
            grant_end,
            stopped_ns: AtomicU64::new(0),
            runner: OnceLock::new(),
            period: mode.period,
            budget: mode.cycle_budget,
            capacity: mode.slots.get(),
            single_reference: matches!(mode.policy.input, ReferenceInput::Playback(_)),
            manual_slots,
            enabled: false.into(),
            handoff_paused: false.into(),
            handoff_epoch: AtomicU64::new(0),
            manual_receipt_pending: false.into(),
            manual_sample: Mutex::new(None),
        })
    }

    pub fn start(&self, startup_until: Instant) {
        self.set_cutoff(startup_until);
        if self.manual() {
            self.publish_manual_sample(ManualSample {
                phase: ManualLocomotionPhase::AwaitingMotion,
                adoption: None,
                valid_through: startup_until,
            });
        }
    }

    pub fn period(&self) -> Duration {
        self.period
    }

    pub fn manual_slots(&self) -> Option<NonZeroU32> {
        self.manual_slots
    }

    pub fn manual(&self) -> bool {
        self.manual_slots.is_some()
    }

    pub fn publish_manual(&self, request: ManualRequest) -> io::Result<()> {
        let mut window = self.window.lock().unwrap();
        if !self.manual() || self.is_closed() || !self.enabled.load(Ordering::Acquire) {
            return Err(invalid("manual locomotion writer is not enabled"));
        }
        if window.manual_pending.is_some()
            || window
                .last_sequence
                .is_some_and(|last| last >= request.number)
        {
            return Err(invalid("manual motion is pending or out of order"));
        }
        if Instant::now() >= request.deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        window.last_sequence = Some(request.number);
        window.manual_pending = Some(request);
        drop(window);
        self.wake();
        Ok(())
    }

    pub fn finish_manual_receipt(&self) {
        self.manual_receipt_pending.store(false, Ordering::Release);
    }

    pub fn take_closed_manual_request(&self) -> Option<ManualRequest> {
        debug_assert!(self.is_closed());
        self.window.lock().unwrap().manual_pending.take()
    }

    pub fn pause_for_handoff(&self) {
        self.handoff_epoch.fetch_add(1, Ordering::AcqRel);
        self.handoff_paused.store(true, Ordering::Release);
    }

    pub fn resume_from_handoff(&self) {
        // Rebase the manual pacing cutoff monotonically so paused qualification time
        // cannot trip a false MissingSlot or be rewound by a preempted cycle tick.
        self.handoff_epoch.fetch_add(1, Ordering::AcqRel);
        self.advance_cutoff(Instant::now());
        self.handoff_paused.store(false, Ordering::Release);
        self.wake();
    }

    pub fn is_handoff_paused(&self) -> bool {
        self.handoff_paused.load(Ordering::Acquire)
    }

    pub fn handoff_epoch(&self) -> u64 {
        self.handoff_epoch.load(Ordering::Acquire)
    }

    pub fn restore_manual_request(&self, request: ManualRequest) {
        let mut window = self.window.lock().unwrap();
        if window.manual_pending.is_none() {
            window.manual_pending = Some(request);
            self.manual_receipt_pending.store(false, Ordering::Release);
        }
    }

    pub fn next_manual(&self, issued: &mut u64) -> Wake {
        loop {
            if self.is_closed() {
                return Wake::Closed;
            }
            let handoff_epoch = self.handoff_epoch.load(Ordering::Acquire);
            if self.handoff_paused.load(Ordering::Acquire) {
                // Woken immediately by `resume_from_handoff()` or `close()` via `self.wake()`.
                thread::park_timeout(Duration::from_millis(50));
                continue;
            }
            let cutoff = self.cutoff();
            let now = Instant::now();
            let first = *issued == 0;
            let due = if first { cutoff } else { cutoff + self.budget };
            if now >= due || *issued == SLOT_BASE {
                if self.handoff_paused.load(Ordering::Acquire)
                    || self.handoff_epoch.load(Ordering::Acquire) != handoff_epoch
                {
                    continue;
                }
                return self.missing(due);
            }
            if !first && now < cutoff {
                thread::park_timeout(cutoff.duration_since(now));
                continue;
            }
            // An in-flight publication may defer a new command. It cannot make
            // an otherwise healthy cycle miss the existing reference.
            let request = if self.manual_receipt_pending.load(Ordering::Acquire) {
                None
            } else {
                match self.window.try_lock() {
                    Ok(mut window) => window.manual_pending.take(),
                    Err(TryLockError::WouldBlock) => None,
                    Err(TryLockError::Poisoned(_)) => return self.missing(now),
                }
            };
            if first && request.is_none() {
                thread::park_timeout(cutoff.duration_since(now));
                continue;
            }
            if self.handoff_paused.load(Ordering::Acquire)
                || self.handoff_epoch.load(Ordering::Acquire) != handoff_epoch
            {
                if let Some(request) = request {
                    self.restore_manual_request(request);
                }
                continue;
            }
            if request.is_some() {
                self.manual_receipt_pending.store(true, Ordering::Release);
            }
            let at = if first { now } else { cutoff };
            let index = *issued;
            *issued += 1;
            if first {
                self.set_cutoff(at + self.period);
            } else {
                self.advance_cutoff(at + self.period);
            }
            let end = at + self.budget;
            let deadline = if first { end.min(cutoff) } else { end };
            return Wake::Manual {
                index,
                at,
                deadline,
                handoff_epoch,
                request,
            };
        }
    }

    pub fn publish_manual_sample(&self, sample: ManualSample) {
        if let Ok(mut latest) = self.manual_sample.try_lock() {
            *latest = Some(sample);
        }
    }

    pub fn manual_sample(&self) -> Option<ManualSample> {
        let sample = (*self.manual_sample.try_lock().ok()?)?;
        (!self.is_closed() && sample.valid_through > Instant::now()).then_some(sample)
    }

    pub fn end(&self) -> Instant {
        self.grant_end.expect("finite tracking deadline")
    }

    fn cutoff(&self) -> Instant {
        self.anchor.0 + Duration::from_nanos(self.cutoff_ns.load(Ordering::Acquire))
    }

    fn set_cutoff(&self, at: Instant) {
        // Every published cutoff is within this grant's monotonic deadline.
        let ns = u64::try_from(at.saturating_duration_since(self.anchor.0).as_nanos())
            .unwrap_or(u64::MAX);
        self.cutoff_ns.store(ns, Ordering::Release);
    }

    fn advance_cutoff(&self, at: Instant) {
        let ns = u64::try_from(at.saturating_duration_since(self.anchor.0).as_nanos())
            .unwrap_or(u64::MAX);
        self.cutoff_ns.fetch_max(ns, Ordering::AcqRel);
    }

    fn next_tick(&self, window: &Window) -> Instant {
        let cutoff = self.cutoff();
        if window.observation == 0 {
            // The first reference supplies the grid origin when the window
            // is available. Until the runner takes it, a busy window still
            // uses the original first-reference cutoff.
            window.references.front().map_or(cutoff, |first| first.at)
        } else {
            cutoff
        }
    }

    pub fn reserve(
        &self,
        sequence: u64,
        count: u32,
        deadline: Instant,
        target: &Target,
    ) -> io::Result<u64> {
        let mut window = self.window.lock().unwrap();
        let committed = self.committed.load(Ordering::Relaxed);
        let planned = target.is_plan();
        if (planned || window.planned) && committed != 0 {
            return Err(invalid("a finite plan occupies the whole activation"));
        }
        if self.single_reference && committed != 0 {
            return Err(invalid("a playback activation already has a trajectory"));
        }
        if window.last_sequence.is_some_and(|last| last >= sequence) {
            return Err(invalid("reference sequence is out of order"));
        }
        self.placement(&window, committed, count, deadline, planned)?;
        committed
            .checked_add(count)
            .filter(|used| *used <= self.capacity)
            .ok_or_else(|| invalid("activation slot capacity exhausted"))?;
        let first = window.issued;
        // A range in the durable ledger keeps its transaction numbers, even
        // when publication misses a cutoff after the storage write.
        window.issued = first
            .checked_add(u64::from(count))
            .filter(|next| *next <= SLOT_BASE)
            .ok_or_else(|| invalid("activation transaction numbers exhausted"))?;
        window.last_sequence = Some(sequence);
        Ok(first)
    }

    fn placement(
        &self,
        window: &Window,
        committed: u32,
        count: u32,
        deadline: Instant,
        planned: bool,
    ) -> io::Result<Instant> {
        if self.is_closed() {
            return Err(invalid("activation closed before scheduling"));
        }
        let now = Instant::now();
        let next = self.next_tick(window);
        let at = match committed {
            0 if now < next => Some(now),
            0 => return Err(invalid("initial reference missed the activation cutoff")),
            _ if now >= next => {
                let elapsed = now.duration_since(next).as_nanos();
                let periods = elapsed / self.period.as_nanos() + 1;
                let periods = u32::try_from(periods).map_err(io::Error::other)?;
                self.period
                    .checked_mul(periods)
                    .and_then(|gap| next.checked_add(gap))
            }
            _ => Some(next),
        }
        .ok_or_else(|| invalid("reference starts beyond the control grid"))?;
        let last_budget = if planned { self.period } else { self.budget };
        let finish = self
            .period
            .checked_mul(count - 1)
            .and_then(|span| span.checked_add(last_budget))
            .and_then(|span| at.checked_add(span))
            .ok_or_else(|| invalid("reference duration out of range"))?;
        if finish > deadline || (planned && finish >= self.end()) {
            return Err(invalid("reference cannot finish before its deadline"));
        }
        Ok(at)
    }

    pub fn publish(
        &self,
        reference: Reference,
        release_device: impl FnOnce(),
    ) -> io::Result<Instant> {
        let mut window = if reference.target.is_plan() {
            // Plan publication holds the device owner and cannot wait on a
            // runner or another publisher while it holds that owner.
            self.window
                .try_lock()
                .map_err(|_| io::ErrorKind::WouldBlock)?
        } else {
            self.window.lock().unwrap()
        };
        let committed = self.committed.load(Ordering::Relaxed);
        let at = self.placement(
            &window,
            committed,
            reference.count,
            reference.deadline,
            reference.target.is_plan(),
        )?;
        if (reference.target.is_plan() || window.planned) && committed != 0 {
            return Err(invalid("a finite plan occupies the whole activation"));
        }
        if reference.target.is_plan() {
            window.planned = true;
        }
        let committed = committed + reference.count;
        window.references.push_back(ScheduledReference {
            reference,
            offset: 0,
            at,
        });
        self.committed.store(committed, Ordering::Release);
        // A visible plan must never contend with its own publisher for the
        // device owner. Enable admission sees the committed count before the
        // publisher releases the device owner.
        release_device();
        drop(window);
        self.wake();
        Ok(at)
    }

    pub fn attach_runner(&self, runner: Thread) {
        self.runner.set(runner).expect("tracking starts once");
        self.wake();
    }

    /// Publication, policy completion and closure all wake the tracking thread.
    pub fn wake(&self) {
        if let Some(runner) = self.runner.get() {
            runner.unpark();
        }
    }

    /// A tick is claimed once. JointPosition references may cover later unclaimed
    /// ticks after an overlap. A selected Walk reference supersedes older
    /// velocities. Each original reference keeps its slot results.
    pub fn next(&self) -> Wake {
        loop {
            if self.is_closed() {
                return Wake::Closed;
            }
            let mut window = match self.window.try_lock() {
                Ok(window) => window,
                Err(TryLockError::WouldBlock) => {
                    let at = self.cutoff();
                    let now = Instant::now();
                    if now >= at {
                        return self.missing(at);
                    }
                    thread::park_timeout(at.duration_since(now));
                    continue;
                }
                Err(TryLockError::Poisoned(_)) => {
                    return self.missing(Instant::now().min(self.cutoff()));
                }
            };
            if self.is_closed() {
                return Wake::Closed;
            }
            let at = self.next_tick(&window);
            let now = Instant::now();
            if let Some(expired) = window.references.iter().position(|r| r.at < at) {
                return Wake::Slot(self.take(&mut window, expired, None));
            }
            if now >= at {
                let Some(chosen) = window
                    .references
                    .iter()
                    .rposition(|r| r.at == at && r.reference.first >= window.selected_walk_first)
                else {
                    return self.missing(at);
                };
                let reference = &window.references[chosen].reference;
                if matches!(reference.target.as_ref(), Target::Walk(_)) {
                    window.selected_walk_first = reference.first;
                }
                let observation = window.observation;
                // Every processed tick belongs to a distinct reserved slot.
                window.observation += 1;
                self.set_cutoff(
                    at.checked_add(self.period)
                        .map_or(self.end(), |next| next.min(self.end())),
                );
                return Wake::Slot(self.take(&mut window, chosen, Some(observation)));
            }
            drop(window);
            thread::park_timeout(at.duration_since(now));
        }
    }

    fn missing(&self, at: Instant) -> Wake {
        if self.close_at(at, MotionEnd::MissingSlot) {
            Wake::Missing(at)
        } else {
            Wake::Closed
        }
    }

    /// Closing the grid ends real-time selection. The receipt writer retires
    /// any remaining references using the same reserved slot numbers.
    pub fn take_skipped(&self) -> Option<Slot> {
        let mut window = self.window.lock().unwrap();
        (!window.references.is_empty()).then(|| self.take(&mut window, 0, None))
    }

    fn take(&self, window: &mut Window, index: usize, observation: Option<u64>) -> Slot {
        let item = &mut window.references[index];
        let offset = item.offset;
        let elapsed = self.period * offset;
        let slot = Slot {
            operation: item.reference.operation,
            offset,
            index: item.reference.first + u64::from(offset),
            plan: item.reference.target.is_plan().then(|| PlanGrid {
                start: item.at - elapsed,
                first: item.reference.first,
                count: item.reference.count,
                period: self.period,
            }),
            candidate: observation.map(|observation| Candidate {
                entry: false,
                observation,
                expires: item.reference.deadline,
                target: Arc::clone(&item.reference.target),
                elapsed,
                remaining_slots: item.reference.count - offset,
                deadline: (item.at + self.budget).min(item.reference.deadline),
            }),
        };
        item.offset += 1;
        if item.offset == item.reference.count {
            window.references.remove(index);
        } else {
            item.at += self.period;
        }
        slot
    }

    pub fn allows_enable(&self) -> bool {
        self.committed.load(Ordering::Acquire) == 0 && !self.enabled.load(Ordering::Acquire)
    }

    pub fn requires_confirmed_enable(&self) -> bool {
        self.manual()
    }

    pub fn confirm_enable(&self) {
        self.enabled.store(true, Ordering::Release);
    }

    pub fn is_closed(&self) -> bool {
        self.stopped_ns.load(Ordering::Acquire) != 0
    }

    pub fn stopped(&self) -> Option<(Instant, MotionEnd)> {
        let state = self.stopped_ns.load(Ordering::Acquire);
        let ns = (state & STOP_TIME_MASK).checked_sub(1)?;
        let reason = match state >> STOP_REASON_SHIFT {
            0 => MotionEnd::Cancelled,
            1 => MotionEnd::Completed,
            2 => MotionEnd::MissingSlot,
            _ => MotionEnd::Protected,
        };
        Some((self.anchor.0 + Duration::from_nanos(ns), reason))
    }

    pub fn finish_plan(&self, end: Instant) -> Option<Instant> {
        while !self.is_closed() {
            let now = Instant::now();
            if now >= end {
                let (at, reason) = if let Some(end) = self.grant_end
                    && now >= end
                {
                    (end, MotionEnd::Protected)
                } else {
                    (now, MotionEnd::Completed)
                };
                return self.close_at(at, reason).then_some(at);
            }
            thread::park_timeout(end.duration_since(now));
        }
        None
    }

    pub fn close(&self) {
        // Record cancellation on the receipt clock at the fence. Using Core's
        // time origin makes its later stamp recover this exact observation.
        let elapsed = Duration::from_nanos(monotonic_ns().saturating_sub(self.anchor.1));
        self.publish_close(elapsed, MotionEnd::Cancelled);
    }

    pub fn close_at(&self, at: Instant, reason: MotionEnd) -> bool {
        self.publish_close(at.saturating_duration_since(self.anchor.0), reason)
    }

    fn publish_close(&self, elapsed: Duration, reason: MotionEnd) -> bool {
        // The device fence must remain reachable while a publisher owns the grid.
        // Zero is open; an encoded observation at the anchor is one.
        let ns = elapsed.as_nanos() + 1;
        let ns = ns.min(u128::from(STOP_TIME_MASK)) as u64;
        let reason = match reason {
            MotionEnd::Cancelled => 0,
            MotionEnd::Completed => 1,
            MotionEnd::MissingSlot => 2,
            MotionEnd::Protected => 3,
        };
        let state = reason << STOP_REASON_SHIFT | ns;
        if self
            .stopped_ns
            .compare_exchange(0, state, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.wake();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::{MissingCandidate, PolicyMode, PrefixEvidence};
    use onboard_robot_control_sdk::{ControlPolicy, FragmentOutput, PolicySnapshot};

    struct UnusedPolicy;

    impl ControlPolicy for UnusedPolicy {
        fn evaluate(&self, _: PolicySnapshot<'_>, _: &mut FragmentOutput<'_>) -> io::Result<()> {
            unreachable!("the test exercises scheduling without a policy worker")
        }
    }

    fn test_mode() -> TrackingMode {
        TrackingMode {
            policy: PolicyMode {
                input: ReferenceInput::Positions,
                evaluator: Arc::new(UnusedPolicy),
                new_state: None,
                snapshot_words: 0,
                action_words: 0,
                horizon: 1.try_into().unwrap(),
                workers: 1.try_into().unwrap(),
                submission_budget: Duration::from_millis(1),
                prefix_evidence: PrefixEvidence::Adoption,
                missing: MissingCandidate::Protect,
            },
            slots: 1.try_into().unwrap(),
            period: Duration::from_millis(20),
            startup_timeout: Duration::from_secs(30),
            cycle_budget: Duration::from_millis(10),
        }
    }

    #[test]
    fn cancelled_boundary_uses_the_boot_clock_even_when_anchor_reads_were_separated() {
        let anchor = (Instant::now() - Duration::from_millis(100), monotonic_ns());
        let scheduler = Scheduler::with_manual(&test_mode(), NonZeroU32::MIN, anchor).unwrap();
        let before = monotonic_ns();
        scheduler.close();
        let after = monotonic_ns();
        assert!(!scheduler.close_at(Instant::now(), MotionEnd::Protected));
        let (closed, reason) = scheduler.stopped().unwrap();
        let stamp = anchor.1 + u64::try_from(closed.duration_since(anchor.0).as_nanos()).unwrap();
        assert_eq!(reason, MotionEnd::Cancelled);
        assert!((before..=after).contains(&stamp));
    }

    #[test]
    fn manual_grid_keeps_its_first_cutoff_and_defers_contended_updates() {
        let mode = test_mode();
        let scheduler =
            Scheduler::with_manual(&mode, NonZeroU32::MIN, (Instant::now(), monotonic_ns()))
                .unwrap();
        let deadline = Instant::now() + mode.startup_timeout;
        scheduler.start(deadline);
        scheduler.confirm_enable();
        scheduler
            .publish_manual(ManualRequest {
                operation: 1,
                number: 1,
                action: ManualAction::Transition,
                deadline,
            })
            .unwrap();
        assert_eq!(scheduler.cutoff(), deadline);
        let mut issued = 0;
        assert!(matches!(scheduler.next_manual(&mut issued),
            Wake::Manual { index: 0, request: Some(request), .. } if request.number == 1));

        scheduler
            .publish_manual(ManualRequest {
                operation: 2,
                number: 2,
                action: ManualAction::Transition,
                deadline,
            })
            .unwrap();
        let window = scheduler.window.lock().unwrap();
        scheduler.finish_manual_receipt();
        scheduler.set_cutoff(Instant::now());
        assert!(matches!(
            scheduler.next_manual(&mut issued),
            Wake::Manual {
                index: 1,
                request: None,
                ..
            }
        ));
        drop(window);
        scheduler.close();
        assert_eq!(scheduler.take_closed_manual_request().unwrap().number, 2);
    }

    #[test]
    fn enable_depends_on_published_references_not_window_ownership() {
        let mode = test_mode();
        let deadline = Instant::now() + mode.startup_timeout;
        let scheduler = Scheduler::new(&mode, deadline, (Instant::now(), monotonic_ns())).unwrap();
        scheduler.start(deadline);

        let runner_window = scheduler.window.lock().unwrap();
        assert!(scheduler.allows_enable());
        drop(runner_window);

        let target = Arc::new(Target::Positions(Vec::new()));
        let first = scheduler.reserve(1, 1, deadline, &target).unwrap();
        assert!(scheduler.allows_enable());

        scheduler
            .publish(
                Reference {
                    operation: 1,
                    target,
                    first,
                    count: 1,
                    deadline,
                },
                || {},
            )
            .unwrap();
        assert!(!scheduler.allows_enable());
        assert!(matches!(scheduler.next(), Wake::Slot(_)));
        assert!(!scheduler.allows_enable());
    }
}
