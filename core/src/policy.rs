// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    binding::{
        BoundJoint, JointPositionCondition, JointScope, MissingCandidate, Mode, PolicyMode,
        PrefixEvidence, ReferenceInput, TrackingMode, invalid,
    },
    body::{BodyFrame, CycleFeedback},
    cycle_queue,
    playback::PlaybackGuard,
    tracking::{Candidate, Scheduler, Target},
};
use onboard_hardware_sdk::joint;
use onboard_robot_control_sdk::{
    ActuationPhase, AdoptedSlot, BodyObservation, ControlPolicy, DeviceTransaction, FragmentOutput,
    JointFeedback, MotionStage, PolicyObservation, PolicySnapshot, PrefixRequirement, Sample,
    StepControl,
};
use std::{
    collections::VecDeque,
    io,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

/// Projects a qualified batch into policy order without copying its samples.
#[derive(Clone)]
struct PolicyAxes {
    writable: Option<Arc<[usize]>>,
}

impl PolicyAxes {
    fn new(layout: &[BoundJoint], scope: &JointScope) -> Self {
        let writable = scope.ids().map(|_| {
            layout
                .iter()
                .enumerate()
                .filter_map(|(index, joint)| scope.covers(joint.device.id).then_some(index))
                .collect()
        });
        Self { writable }
    }

    fn count(&self, body_size: usize) -> usize {
        self.writable.as_deref().map_or(body_size, <[usize]>::len)
    }

    fn index(&self, index: usize) -> Option<usize> {
        match &self.writable {
            Some(indices) => indices.get(index).copied(),
            None => Some(index),
        }
    }

    fn select<'a, T>(&'a self, values: &'a [T]) -> impl ExactSizeIterator<Item = &'a T> {
        (0..self.count(values.len())).map(|index| &values[self.index(index).unwrap()])
    }
}

struct QualifiedBatch<'a> {
    raw: &'a joint::Batch,
    axes: &'a PolicyAxes,
}

impl QualifiedBatch<'_> {
    fn sample_at(&self, index: usize) -> Option<Sample<'_>> {
        let (_, sample) = self.raw.samples.get(index)?;
        let sample = sample.as_ref().ok()?;
        Some(Sample {
            joint: &self.raw.binding.joints[index].name,
            position_rad: sample.position_rad?,
            velocity_rad_per_s: sample.velocity_rad_per_s,
            first_observed: sample.first_observed_at,
            last_observed: sample.last_observed_at,
        })
    }
}

impl JointFeedback for QualifiedBatch<'_> {
    fn joint_count(&self) -> usize {
        self.axes.count(self.raw.samples.len())
    }

    fn sample(&self, index: usize) -> Option<Sample<'_>> {
        self.sample_at(self.axes.index(index)?)
    }
}

pub(super) fn qualify_entry(
    mode: &Mode,
    layout: &[BoundJoint],
    scope: &JointScope,
    batch: &joint::Batch,
    body: Option<&BodyFrame<'_>>,
) -> io::Result<()> {
    let Some(tracking) = mode.tracking() else {
        return Ok(());
    };
    if !matches!(
        tracking.policy.input,
        ReferenceInput::Walk(_) | ReferenceInput::Transition(_)
    ) {
        return Ok(());
    }
    let axes = PolicyAxes::new(layout, scope);
    let feedback = QualifiedBatch {
        raw: batch,
        axes: &axes,
    };
    let sample = body
        .ok_or_else(|| invalid("motion entry requires body evidence"))?
        .sample;
    tracking.policy.evaluator.qualify_entry(&feedback, sample)
}

struct WorkspaceInputs {
    adopted: Vec<AdoptedSlot>,
    previous_action: Vec<f64>,
    previous_targets: Vec<f64>,
}

struct Workspace {
    inputs: WorkspaceInputs,
    state: Vec<f64>,
    positions: Vec<f64>,
    actions: Vec<f64>,
    control: Vec<StepControl>,
}

struct JobHeader {
    sequence: u64,
    target: Arc<Target>,
    elapsed: Duration,
    remaining_slots: u32,
    body: Option<BodyObservation>,
    cutoff: Instant,
    deadline: Instant,
}

impl JobHeader {
    fn observation<'a>(
        &'a self,
        inputs: &'a WorkspaceInputs,
        feedback: &'a QualifiedBatch<'a>,
    ) -> PolicyObservation<'a> {
        PolicyObservation {
            sequence: self.sequence,
            reference: self.target.view(self.elapsed, self.remaining_slots),
            feedback,
            body: self.body,
            adopted: &inputs.adopted,
            previous_action: (!inputs.previous_action.is_empty())
                .then_some(inputs.previous_action.as_slice()),
            previous_targets_rad: &inputs.previous_targets,
            cutoff: self.cutoff,
            deadline: self.deadline,
        }
    }
}

struct Job {
    slot: usize,
    stage: MotionStage,
    batch: Arc<joint::Batch>,
    header: JobHeader,
    work: Workspace,
}

// Only Core's bounded slot rejection labels are persisted by the manual runner.
#[derive(Debug)]
pub(super) struct SlotRejection {
    pub(super) reason: &'static str,
    pub(super) elapsed: Duration,
    pub(super) body: Option<BodyObservation>,
}

impl std::fmt::Display for SlotRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.reason)
    }
}

impl std::error::Error for SlotRejection {}

struct Fragment {
    sequence: u64,
    deadline: Instant,
    available: Instant,
    failure: Option<&'static str>,
    work: Workspace,
}

fn reserved<T>(size: usize) -> io::Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(size).map_err(io::Error::other)?;
    Ok(buffer)
}

fn initialized<T: Clone>(size: usize, value: T) -> io::Result<Vec<T>> {
    let mut buffer = reserved(size)?;
    buffer.resize(size, value);
    Ok(buffer)
}

fn evaluate(
    job: &mut Job,
    policy: &dyn ControlPolicy,
    scheduler: &Scheduler,
    action_width: usize,
    axes: &PolicyAxes,
) -> Option<&'static str> {
    if scheduler.is_closed() || Instant::now() >= job.header.deadline {
        return None;
    }
    let work = &mut job.work;
    let feedback = QualifiedBatch {
        raw: &job.batch,
        axes,
    };
    let observation = job.header.observation(&work.inputs, &feedback);
    let snapshot = PolicySnapshot {
        observation,
        state: &work.state,
        stage: job.stage,
    };
    let mut output = FragmentOutput::new(
        feedback.joint_count(),
        &mut work.positions,
        action_width,
        &mut work.actions,
        &mut work.control,
    );
    policy
        .evaluate(snapshot, &mut output)
        .err()
        .map(|_| "policy evaluation failed for the slot")
}

fn publish_result(
    results: &[Mutex<Option<Fragment>>],
    scheduler: &Scheduler,
    job: Job,
    failure: Option<&'static str>,
) {
    if scheduler.is_closed() {
        return;
    }
    let mut slot = results[job.slot].lock().unwrap();
    *slot = Some(Fragment {
        sequence: job.header.sequence,
        deadline: job.header.deadline,
        available: Instant::now(),
        failure,
        work: job.work,
    });
    drop(slot);
    scheduler.wake();
}

fn slot_values(values: &[f64], offset: usize, width: usize) -> &[f64] {
    let first = offset * width;
    &values[first..first + width]
}

struct JointPrefix {
    valid_for: Duration,
    joints: Vec<(usize, JointPositionCondition)>,
}

impl JointPrefix {
    fn covers(&self, batch: &joint::Batch, end: Instant) -> bool {
        self.joints.iter().all(|(index, condition)| {
            let Ok(sample) = &batch.samples[*index].1 else {
                return false;
            };
            let until_end = end.duration_since(sample.first_observed_at);
            let deviation = condition.max_motion_rad_per_s * until_end.as_secs_f64();
            let [min, max] = condition.range_rad;
            until_end <= self.valid_for
                && sample
                    .velocity_rad_per_s
                    .is_some_and(|velocity| velocity.abs() <= condition.max_motion_rad_per_s)
                && sample
                    .position_rad
                    .is_some_and(|position| (min + deviation..=max - deviation).contains(&position))
        })
    }
}

#[derive(Clone, Copy)]
struct SlotPrefix {
    predecessor: Option<DeviceTransaction>,
    physical: Option<bool>,
}

impl Fragment {
    fn qualified_offset<'a>(
        &self,
        current: &Candidate,
        layout: impl ExactSizeIterator<Item = &'a BoundJoint>,
        action_width: usize,
        prefix: SlotPrefix,
        cutoff: Instant,
        end: Instant,
    ) -> Result<Option<usize>, &'static str> {
        let Some(offset) = current
            .observation
            .checked_sub(self.sequence)
            .and_then(|delta| usize::try_from(delta).ok())
        else {
            return Ok(None);
        };
        if self.available >= cutoff || self.deadline < end {
            return Ok(None);
        }
        if let Some(reason) = self.failure {
            return if offset == 0 { Err(reason) } else { Ok(None) };
        }
        let Some(scope) = self.work.control.get(offset).and_then(|step| step.prefix) else {
            return Ok(None);
        };
        match scope {
            PrefixRequirement::PreviousAdoption(tx) if prefix.predecessor != Some(tx) => {
                return Err("policy candidate has no confirmed predecessor");
            }
            PrefixRequirement::PreviousAdoption(_) if prefix.physical == Some(false) => {
                return Err("physical prefix is not qualified through adoption");
            }
            PrefixRequirement::ObservedState if prefix.physical != Some(true) => {
                return Err("physical prefix is not qualified through adoption");
            }
            _ => {}
        }
        let positions = slot_values(&self.work.positions, offset, layout.len());
        let action = slot_values(&self.work.actions, offset, action_width);
        let bounded = layout.zip(positions).all(|(joint, position)| {
            (joint.range.min_rad..=joint.range.max_rad).contains(position)
        });
        let failure = if !bounded {
            Some("policy candidate position is outside the bound joint range")
        } else if !action.iter().all(|value| value.is_finite()) {
            Some("policy candidate action is not finite")
        } else {
            None
        };
        match failure {
            None => Ok(Some(offset)),
            Some(reason) if offset == 0 => Err(reason),
            Some(_) => Ok(None),
        }
    }
}

pub(super) struct StepSelection {
    fragment: usize,
    offset: usize,
}

pub(super) struct PreparedStep {
    pub command: joint::Command,
    pub selection: Option<StepSelection>,
    pub control: StepControl,
}

pub struct Tracking {
    scheduler: Arc<Scheduler>,
    axes: PolicyAxes,
    send: cycle_queue::Sender<Job>,
    results: Arc<[Mutex<Option<Fragment>>]>,
    free_slots: Vec<usize>,
    horizon: usize,
    lookahead: Duration,
    waiting: Vec<Fragment>,
    free: Vec<Workspace>,
    adopted: VecDeque<AdoptedSlot>,
    joint_prefix: Option<JointPrefix>,
    playback: Option<PlaybackGuard>,
    action_width: usize,
    previous_action: Vec<f64>,
    previous_targets: Vec<f64>,
    goals: Vec<Vec<joint::Goal>>,
    goal_template: Vec<joint::Goal>,
    applied_actuation: ActuationPhase,
}

impl Tracking {
    pub(super) fn prepare(
        mode: &TrackingMode,
        layout: &[BoundJoint],
        scope: &JointScope,
        scheduler: &Arc<Scheduler>,
        powered_state: Option<Box<dyn onboard_robot_control_sdk::PolicyState>>,
    ) -> io::Result<(Self, std::thread::JoinHandle<()>)> {
        let config = &mode.policy;
        let axes = PolicyAxes::new(layout, scope);
        let axis_count = axes.count(layout.len());
        let horizon = config.horizon.get();
        let lookahead_steps =
            u32::try_from(horizon - 1).map_err(|_| invalid("fragment time horizon overflows"))?;
        let lookahead = mode
            .period
            .checked_mul(lookahead_steps)
            .ok_or_else(|| invalid("fragment time horizon overflows"))?;
        let workers = config.workers.get();
        let pool = horizon
            .checked_add(workers)
            .ok_or_else(|| invalid("policy workspace size overflows"))?;
        let width = axis_count
            .checked_mul(horizon)
            .ok_or_else(|| invalid("fragment workspace size overflows"))?;
        let action_width = config.action_words;
        let actions = action_width
            .checked_mul(horizon)
            .ok_or_else(|| invalid("fragment action workspace size overflows"))?;
        let joint_prefix =
            match &config.prefix_evidence {
                PrefixEvidence::Adoption => None,
                PrefixEvidence::JointPositions { valid_for, joints } => {
                    let mut bound = reserved(joints.len())?;
                    bound.extend(layout.iter().enumerate().filter_map(|(index, joint)| {
                        Some((index, *joints.get(&joint.device.name)?))
                    }));
                    Some(JointPrefix {
                        valid_for: *valid_for,
                        joints: bound,
                    })
                }
            };
        let mut free = reserved(pool)?;
        for _ in 0..pool {
            free.push(Workspace {
                inputs: WorkspaceInputs {
                    adopted: reserved(horizon)?,
                    previous_action: reserved(action_width)?,
                    previous_targets: reserved(axis_count)?,
                },
                state: initialized(config.snapshot_words, 0.0)?,
                positions: initialized(width, f64::NAN)?,
                actions: initialized(actions, f64::NAN)?,
                control: initialized(horizon, StepControl::default())?,
            });
        }
        let goal_slots = if scheduler.manual() {
            0
        } else {
            mode.slots.get() as usize
        };
        let mut goal_template = reserved(axis_count)?;
        goal_template.extend(axes.select(layout).map(|j| joint::Goal {
            id: j.device.id,
            position_rad: f64::NAN,
        }));
        let mut goals = reserved(goal_slots)?;
        for _ in 0..goal_slots {
            let mut buffer = reserved(axis_count)?;
            buffer.extend_from_slice(&goal_template);
            goals.push(buffer);
        }

        let (attach, mut jobs) = cycle_queue::bounded::<Job>(config.workers);
        // Each job owns a result slot until collection, so a publisher cannot
        // hide a result already accepted from another job.
        let mut results = reserved(workers)?;
        results.resize_with(workers, || Mutex::new(None));
        let results: Arc<[_]> = results.into();
        let mut free_slots = reserved(workers)?;
        free_slots.extend((0..workers).rev());
        let reply = Arc::clone(&results);
        let playback = match &config.input {
            ReferenceInput::Playback(joints) => {
                Some(PlaybackGuard::new(layout, joints, mode.period))
            }
            ReferenceInput::Positions | ReferenceInput::Walk(_) | ReferenceInput::Transition(_) => {
                None
            }
        };
        let evaluator = Arc::clone(&config.evaluator);
        let stream = Arc::clone(scheduler);
        let worker_axes = axes.clone();
        let mut state =
            powered_state.or_else(|| config.new_state.as_ref().map(|factory| factory()));
        let worker = std::thread::Builder::new()
            .name("control-policy".into())
            .spawn(move || {
                let (compute, prepared) = if workers == 1 {
                    (None, None)
                } else {
                    let (sender, receiver) = mpsc::sync_channel(workers);
                    (Some(sender), Some(Mutex::new(receiver)))
                };
                std::thread::scope(|scope| {
                    if let Some(prepared) = &prepared {
                        for _ in 0..workers {
                            let (ready, policy, scheduler, axes) =
                                (&reply, &evaluator, &stream, &worker_axes);
                            scope.spawn(move || {
                                loop {
                                    let Ok(mut job) = prepared.lock().unwrap().recv() else {
                                        break;
                                    };
                                    let failure = evaluate(
                                        &mut job,
                                        policy.as_ref(),
                                        scheduler,
                                        action_width,
                                        axes,
                                    );
                                    publish_result(ready, scheduler, job, failure);
                                }
                            });
                        }
                    }
                    while let Some(mut job) = jobs.recv() {
                        if stream.is_closed() {
                            break;
                        }
                        if let Some(state) = state.as_mut() {
                            let feedback = QualifiedBatch {
                                raw: &job.batch,
                                axes: &worker_axes,
                            };
                            let observation = job.header.observation(&job.work.inputs, &feedback);
                            match state.advance(observation, &mut job.work.state) {
                                Ok(stage) => job.stage = stage,
                                Err(_) => {
                                    publish_result(
                                        &reply,
                                        &stream,
                                        job,
                                        Some("policy state preparation failed for the slot"),
                                    );
                                    continue;
                                }
                            }
                        }
                        if let Some(compute) = &compute {
                            if compute.send(job).is_err() {
                                break;
                            }
                        } else {
                            let failure = evaluate(
                                &mut job,
                                evaluator.as_ref(),
                                &stream,
                                action_width,
                                &worker_axes,
                            );
                            publish_result(&reply, &stream, job, failure);
                        }
                    }
                    drop(compute);
                });
            })?;
        let send = attach(worker.thread().clone());

        Ok((
            Self {
                scheduler: Arc::clone(scheduler),
                axes,
                send,
                results,
                free_slots,
                horizon,
                lookahead,
                waiting: reserved(pool)?,
                free,
                adopted: VecDeque::from(reserved(horizon)?),
                joint_prefix,
                playback,
                action_width,
                previous_action: reserved(action_width)?,
                previous_targets: reserved(axis_count)?,
                goals,
                goal_template,
                applied_actuation: ActuationPhase::Primary,
            },
            worker,
        ))
    }

    pub(super) fn applied_actuation(&self) -> ActuationPhase {
        self.applied_actuation
    }

    pub(super) fn mark_actuation_applied(&mut self, phase: ActuationPhase) {
        self.applied_actuation = phase;
    }

    pub(super) fn confirm(
        &mut self,
        sequence: u64,
        transaction: DeviceTransaction,
        selection: Option<StepSelection>,
    ) {
        if self.adopted.len() == self.horizon {
            self.adopted.pop_front();
        }
        self.adopted.push_back(AdoptedSlot {
            sequence,
            transaction,
        });
        self.previous_action.clear();
        self.previous_targets.clear();
        if let Some(selection) = selection {
            let work = &self.waiting[selection.fragment].work;
            self.previous_action.extend_from_slice(slot_values(
                &work.actions,
                selection.offset,
                self.action_width,
            ));
            self.previous_targets.extend_from_slice(slot_values(
                &work.positions,
                selection.offset,
                self.goal_template.len(),
            ));
            if let Some(playback) = &mut self.playback {
                playback.confirm(&work.positions);
            }
        }
    }

    fn collect_ready(&mut self) -> usize {
        let first = self.waiting.len();
        if self.free_slots.len() < self.results.len() {
            for (index, slot) in self.results.iter().enumerate() {
                if let Ok(mut slot) = slot.try_lock()
                    && let Some(fragment) = slot.take()
                {
                    self.waiting.push(fragment);
                    self.free_slots.push(index);
                }
            }
        }
        first
    }

    fn retire(&mut self, current: &Candidate, end: Instant) {
        let mut i = 0;
        while i < self.waiting.len() {
            let f = &self.waiting[i];
            let past = current.observation.saturating_sub(f.sequence) >= self.horizon as u64;
            if past || f.deadline < end {
                self.free.push(self.waiting.swap_remove(i).work);
            } else {
                i += 1;
            }
        }
    }

    pub(super) fn evaluate(
        &mut self,
        current: &Candidate,
        feedback: &CycleFeedback<'_>,
        layout: &[BoundJoint],
        config: &PolicyMode,
        feedback_budget: Duration,
        end: Instant,
    ) -> io::Result<PreparedStep> {
        let batch = &feedback.batch;
        let cutoff = end
            .checked_sub(config.submission_budget)
            .filter(|cutoff| *cutoff > Instant::now())
            .ok_or(io::ErrorKind::TimedOut)?;
        self.collect_ready();
        self.retire(current, end);
        if !self.free_slots.is_empty() {
            let last_slot = end
                .checked_add(self.lookahead)
                .ok_or_else(|| invalid("fragment time horizon overflows"))?;
            let deadline = batch
                .started_at
                .checked_add(feedback_budget)
                .ok_or_else(|| invalid("policy snapshot expiration overflows"))?
                .min(current.expires)
                .min(last_slot);
            let mut work = self
                .free
                .pop()
                .ok_or_else(|| invalid("policy workspace exhausted"))?;
            let slot = self.free_slots.pop().unwrap();
            work.inputs.adopted.clear();
            work.inputs.adopted.extend(self.adopted.iter().copied());
            work.inputs.previous_action.clear();
            work.inputs
                .previous_action
                .extend_from_slice(&self.previous_action);
            work.inputs.previous_targets.clear();
            work.inputs
                .previous_targets
                .extend_from_slice(&self.previous_targets);
            work.state.fill(f64::NAN);
            work.control.fill(StepControl::default());
            work.positions.fill(f64::NAN);
            work.actions.fill(f64::NAN);
            if let Err(job) = self.send.try_send(Job {
                slot,
                stage: MotionStage::Actor,
                batch: Arc::clone(batch),
                header: JobHeader {
                    sequence: current.observation,
                    target: Arc::clone(&current.target),
                    elapsed: current.elapsed,
                    remaining_slots: current.remaining_slots,
                    body: feedback.body.as_ref().map(|frame| frame.sample),
                    cutoff,
                    deadline,
                },
                work,
            }) {
                self.free.push(job.work);
                self.free_slots.push(job.slot);
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        let prefix = SlotPrefix {
            predecessor: self.adopted.back().map(|slot| slot.transaction),
            physical: self
                .joint_prefix
                .as_ref()
                .map(|condition| condition.covers(batch, end)),
        };
        while self.free_slots.len() < self.results.len() {
            if self.scheduler.is_closed() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let first = self.collect_ready();
            if self.free_slots.len() == self.results.len()
                || self.waiting[first..].iter().any(|fragment| {
                    fragment.sequence == current.observation
                        && fragment
                            .qualified_offset(
                                current,
                                self.axes.select(layout),
                                self.action_width,
                                prefix,
                                cutoff,
                                end,
                            )
                            .is_ok_and(|row| row.is_some())
                })
            {
                break;
            }
            let wait = cutoff.saturating_duration_since(Instant::now());
            if wait.is_zero() {
                // A late wake still sees results accepted before the cutoff.
                self.collect_ready();
                break;
            }
            thread::park_timeout(wait);
        }
        self.retire(current, end);
        let mut rejected = None;
        // Older eligible rows can still win. Their prefix rejection does not
        // replace a known failure from the current observation.
        let mut current_rejection = None;
        let mut selected: Option<StepSelection> = None;
        for (index, fragment) in self.waiting.iter().enumerate() {
            match fragment.qualified_offset(
                current,
                self.axes.select(layout),
                self.action_width,
                prefix,
                cutoff,
                end,
            ) {
                Ok(Some(offset))
                    if selected.as_ref().is_none_or(|prior| {
                        fragment.sequence > self.waiting[prior.fragment].sequence
                    }) =>
                {
                    selected = Some(StepSelection {
                        fragment: index,
                        offset,
                    });
                }
                Err(reason) if fragment.sequence == current.observation => {
                    current_rejection = Some(reason);
                }
                Err(reason) => {
                    rejected = Some(reason);
                }
                _ => {}
            }
        }

        if Instant::now() >= end {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let mut goals = if self.scheduler.manual() {
            let mut goals = reserved(self.goal_template.len())?;
            goals.extend_from_slice(&self.goal_template);
            goals
        } else {
            self.goals
                .pop()
                .ok_or_else(|| invalid("activation capacity exhausted"))?
        };
        if let Some(selection) = &selected {
            let positions = &self.waiting[selection.fragment].work.positions;
            let row = slot_values(positions, selection.offset, goals.len());
            if self
                .playback
                .as_ref()
                .is_some_and(|playback| !playback.admits(row, batch))
            {
                return Err(invalid("playback candidate outside motion bounds"));
            }
            for (goal, &position) in goals.iter_mut().zip(row) {
                goal.position_rad = position;
            }
        } else if config.missing == MissingCandidate::HoldObserved {
            for ((goal, joint), (_, sample)) in goals
                .iter_mut()
                .zip(self.axes.select(layout))
                .zip(self.axes.select(&batch.samples))
            {
                let observed = sample
                    .as_ref()
                    .ok()
                    .and_then(|feedback| feedback.position_rad)
                    .filter(|position| position.is_finite())
                    .ok_or_else(|| invalid("missing observed joint position for hold"))?;
                goal.position_rad = observed.clamp(joint.range.min_rad, joint.range.max_rad);
            }
        } else {
            let reason = current_rejection
                .or(rejected)
                .unwrap_or("no qualified policy candidate at the cutoff");
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                SlotRejection {
                    reason,
                    elapsed: current.elapsed,
                    body: feedback.body.as_ref().map(|frame| frame.sample),
                },
            ));
        }
        Ok(PreparedStep {
            command: joint::Command::Positions(goals),
            control: selected
                .as_ref()
                .map_or_else(StepControl::default, |selection| {
                    self.waiting[selection.fragment].work.control[selection.offset]
                }),
            selection: selected,
        })
    }
}
