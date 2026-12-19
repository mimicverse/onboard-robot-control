// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Layer-3 dedicated preloaded warmed ONNX inference worker thread (`intra_threads = 1`)
//! communicating with the 50 Hz RT loop via a lock-free-protocol single-flight fixed-slot
//! mailbox tagged with [`InferenceTag`].
//!
//! Real-time guarantees on the 50 Hz RT thread:
//! - ZERO blocking `Mutex::lock()` calls (`try_lock()` only under disjoint atomic ownership)
//! - ZERO `Condvar::wait` / `thread::sleep` calls
//! - ZERO heap allocations (`(0, 0, 0)`)
//! - Late or tag-mismatched outputs are permanently discarded and NEVER applied on a later tick.

mod priority;

pub use priority::{
    NICE_FALLBACK_PRIORITY, ORT_WORKER_FIFO_PRIORITY, RT_LOOP_FIFO_PRIORITY, RtPriorityOutcome,
    boost_current_thread_rt_priority,
};

pub use crate::contract::{MAX_MAILBOX_ACTION_WORDS, MAX_MAILBOX_SNAPSHOT_WORDS};
use crate::execution::{EvaluationFailureKind, ReflexPolicy, SkillPolicy};
use onboard_robot_control_sdk::{InferenceTag, monotonic_ns};
use std::{
    hint, io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering},
        mpsc::{self, SyncSender},
    },
    thread::{self, JoinHandle, Thread},
};

const SLOT_IDLE: u8 = 0;
const SLOT_SUBMITTED: u8 = 1;
const SLOT_RUNNING: u8 = 2;
const SLOT_READY: u8 = 3;

/// Short spin phase (~25-50 us) covering typical 25-70 us warmed ORT inference with zero syscall
/// before parking cleanly so the OS scheduler immediately yields the core to `ort-worker`.
const RT_SPIN_ITERS: u32 = 2048;

/// Lock-free microsecond timing and failure-category breakdown recorded on inference miss/error.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WorkerMissDiagnostics {
    pub wakeup_us: u64,
    pub eval_us: u64,
    pub total_us: u64,
    pub budget_us: u64,
    pub failure_kind: EvaluationFailureKind,
    pub policy_idx: u32,
    pub slot: u64,
}

/// Fixed-size zero-allocation policy evaluator executed exclusively on the warmed worker thread.
pub trait PreloadedPolicySlot: Send + Sync {
    fn snapshot_words(&self) -> usize;
    fn action_words(&self) -> usize;
    fn evaluate_slot(
        &self,
        snapshot: &[f64],
        cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind>;
}

impl PreloadedPolicySlot for ReflexPolicy {
    fn snapshot_words(&self) -> usize {
        self.snapshot_words()
    }

    fn action_words(&self) -> usize {
        self.action_words()
    }

    fn evaluate_slot(
        &self,
        snapshot: &[f64],
        _cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        self.evaluate_direct(snapshot, out_positions, out_raw_action)
    }
}

impl PreloadedPolicySlot for SkillPolicy {
    fn snapshot_words(&self) -> usize {
        self.snapshot_words()
    }

    fn action_words(&self) -> usize {
        self.action_width()
    }

    fn evaluate_slot(
        &self,
        snapshot: &[f64],
        cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        self.evaluate_direct(snapshot, cutoff_ns, out_positions, out_raw_action)
    }
}

/// Zero-allocation error class returned on the 50 Hz RT control thread.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerError {
    /// Mailbox already holds an uncompleted single-flight request (overrun).
    Busy,
    /// Invalid policy index or buffer dimensions exceeding fixed mailbox capacity.
    InvalidRequest,
    /// Inference missed `tag.submit_deadline_ns`; late output is permanently discarded.
    MissedDeadline,
    /// Completed result carried a stale/mismatched `InferenceTag` and was permanently discarded.
    StaleTag,
    /// Underlying ONNX or policy evaluation failed (e.g. non-finite output or bounds violation).
    InferenceFailed,
    /// Worker thread stopped.
    Stopped,
}

/// Borrowed input slice handed from the 50 Hz RT thread to [`InferenceWorker`].
pub struct WorkerSnapshotInput<'a> {
    pub tag: InferenceTag,
    pub snapshot: &'a [f64],
}

/// Fixed-size RT output buffers populated in-place without heap allocation.
pub struct WorkerStepOutput<'a> {
    pub positions_rad: &'a mut [f64],
    pub raw_action: &'a mut [f64],
}

struct ReqSlot {
    tag: InferenceTag,
    snapshot_len: usize,
    snapshot: [f64; MAX_MAILBOX_SNAPSHOT_WORDS],
    /// Registered RT waiter thread carried under strict `SLOT_IDLE -> SLOT_SUBMITTED` single-owner
    /// handoff so `ort-worker` always unparks `rt-50hz` with zero lock contention or missed wakeup.
    waiter: Option<Thread>,
}

impl ReqSlot {
    fn new() -> Self {
        Self {
            tag: InferenceTag::default(),
            snapshot_len: 0,
            snapshot: [0.0; MAX_MAILBOX_SNAPSHOT_WORDS],
            waiter: None,
        }
    }
}

struct RespSlot {
    tag: InferenceTag,
    failure_kind: EvaluationFailureKind,
    action_len: usize,
    positions: [f64; MAX_MAILBOX_ACTION_WORDS],
    raw_action: [f64; MAX_MAILBOX_ACTION_WORDS],
}

impl RespSlot {
    fn new() -> Self {
        Self {
            tag: InferenceTag::default(),
            failure_kind: EvaluationFailureKind::None,
            action_len: 0,
            positions: [0.0; MAX_MAILBOX_ACTION_WORDS],
            raw_action: [0.0; MAX_MAILBOX_ACTION_WORDS],
        }
    }
}

struct SharedMailbox {
    slot_state: AtomicU8,
    shutdown: AtomicBool,
    retired_generation: AtomicU64,
    discarded_late: AtomicU64,
    discarded_mismatch: AtomicU64,
    // Lock-free per-request timestamps (CLOCK_MONOTONIC ns) and latest miss/failure diagnostics.
    last_req_submit_ns: AtomicU64,
    last_req_budget_ns: AtomicU64,
    last_req_wake_ns: AtomicU64,
    last_req_done_ns: AtomicU64,
    last_miss_wakeup_us: AtomicU64,
    last_miss_eval_us: AtomicU64,
    last_miss_total_us: AtomicU64,
    last_miss_budget_us: AtomicU64,
    last_failure_kind: AtomicU8,
    last_failure_policy_idx: AtomicU32,
    last_failure_slot: AtomicU64,
    // Disjoint-ownership fixed slots accessed via non-blocking `try_lock()` ONLY by the side
    // owning `slot_state` — ZERO lock contention, ZERO Condvar.
    req_slot: Mutex<Box<ReqSlot>>,
    resp_slot: Mutex<Box<RespSlot>>,
}

impl SharedMailbox {
    fn new() -> Self {
        Self {
            slot_state: AtomicU8::new(SLOT_IDLE),
            shutdown: AtomicBool::new(false),
            retired_generation: AtomicU64::new(0),
            discarded_late: AtomicU64::new(0),
            discarded_mismatch: AtomicU64::new(0),
            last_req_submit_ns: AtomicU64::new(0),
            last_req_budget_ns: AtomicU64::new(0),
            last_req_wake_ns: AtomicU64::new(0),
            last_req_done_ns: AtomicU64::new(0),
            last_miss_wakeup_us: AtomicU64::new(0),
            last_miss_eval_us: AtomicU64::new(0),
            last_miss_total_us: AtomicU64::new(0),
            last_miss_budget_us: AtomicU64::new(0),
            last_failure_kind: AtomicU8::new(EvaluationFailureKind::None as u8),
            last_failure_policy_idx: AtomicU32::new(0),
            last_failure_slot: AtomicU64::new(0),
            req_slot: Mutex::new(Box::new(ReqSlot::new())),
            resp_slot: Mutex::new(Box::new(RespSlot::new())),
        }
    }

    fn record_diagnostics(&self, miss_now_ns: u64, tag: InferenceTag, kind: EvaluationFailureKind) {
        let submit_ns = self.last_req_submit_ns.load(Ordering::Acquire);
        let budget_ns = self.last_req_budget_ns.load(Ordering::Relaxed);
        let wake_ns = self.last_req_wake_ns.load(Ordering::Acquire);
        let done_ns = self.last_req_done_ns.load(Ordering::Acquire);

        let total_ns = if submit_ns != 0 {
            miss_now_ns.saturating_sub(submit_ns)
        } else {
            0
        };
        let wakeup_ns = if submit_ns != 0 && wake_ns >= submit_ns {
            wake_ns - submit_ns
        } else {
            total_ns
        };
        let eval_ns = if submit_ns != 0 && wake_ns >= submit_ns {
            if done_ns >= wake_ns {
                done_ns - wake_ns
            } else {
                miss_now_ns.saturating_sub(wake_ns)
            }
        } else {
            0
        };

        self.last_miss_wakeup_us
            .store(wakeup_ns / 1_000, Ordering::Relaxed);
        self.last_miss_eval_us
            .store(eval_ns / 1_000, Ordering::Relaxed);
        self.last_miss_total_us
            .store(total_ns / 1_000, Ordering::Relaxed);
        self.last_miss_budget_us
            .store(budget_ns / 1_000, Ordering::Relaxed);
        self.last_failure_kind.store(kind as u8, Ordering::Relaxed);
        self.last_failure_policy_idx
            .store(tag.policy_idx, Ordering::Relaxed);
        self.last_failure_slot.store(tag.slot, Ordering::Relaxed);
    }

    fn last_miss_diagnostics(&self) -> WorkerMissDiagnostics {
        WorkerMissDiagnostics {
            wakeup_us: self.last_miss_wakeup_us.load(Ordering::Relaxed),
            eval_us: self.last_miss_eval_us.load(Ordering::Relaxed),
            total_us: self.last_miss_total_us.load(Ordering::Relaxed),
            budget_us: self.last_miss_budget_us.load(Ordering::Relaxed),
            failure_kind: EvaluationFailureKind::from_u8(
                self.last_failure_kind.load(Ordering::Relaxed),
            ),
            policy_idx: self.last_failure_policy_idx.load(Ordering::Relaxed),
            slot: self.last_failure_slot.load(Ordering::Relaxed),
        }
    }
}

/// Dedicated preloaded warmed inference worker with non-blocking single-flight fixed-slot mailbox.
pub struct InferenceWorker {
    mailbox: Arc<SharedMailbox>,
    policy_count: usize,
    worker_rt_priority: RtPriorityOutcome,
    worker_thread: Thread,
    handle: Option<JoinHandle<()>>,
}

impl InferenceWorker {
    /// Spawns a dedicated worker thread owning preloaded, already-warmed policy slots.
    ///
    /// Captures the worker thread's actual [`RtPriorityOutcome`] via a one-shot startup channel
    /// dropped before the worker enters its RT loop.
    /// No models are ever loaded dynamically on the worker or RT threads after construction.
    pub fn spawn(policies: Vec<Arc<dyn PreloadedPolicySlot>>) -> io::Result<Self> {
        for policy in &policies {
            if policy.snapshot_words() > MAX_MAILBOX_SNAPSHOT_WORDS
                || policy.action_words() > MAX_MAILBOX_ACTION_WORDS
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "preloaded policy exceeds fixed single-flight mailbox capacity",
                ));
            }
        }
        let policy_count = policies.len();
        let mailbox = Arc::new(SharedMailbox::new());
        let worker_mailbox = Arc::clone(&mailbox);
        let (prio_tx, prio_rx) = mpsc::sync_channel::<RtPriorityOutcome>(1);
        let handle = thread::Builder::new()
            .name("ort-worker".to_owned())
            .spawn(move || worker_loop(worker_mailbox, policies, prio_tx))?;
        let worker_rt_priority = prio_rx.recv().map_err(|_| {
            io::Error::other("ort-worker thread exited before reporting RT scheduling outcome")
        })?;
        drop(prio_rx);
        let worker_thread = handle.thread().clone();
        Ok(Self {
            mailbox,
            policy_count,
            worker_rt_priority,
            worker_thread,
            handle: Some(handle),
        })
    }

    pub fn policy_count(&self) -> usize {
        self.policy_count
    }

    /// Returns the explicit RT scheduling outcome attained by the `ort-worker` thread at startup.
    pub const fn worker_rt_priority(&self) -> RtPriorityOutcome {
        self.worker_rt_priority
    }

    /// Wait-free invalidation of any pending/completed response from `retired_generation` or older
    /// (`Stop`/`SwitchTo`/revocation). Zero locks, zero heap allocations.
    pub fn invalidate_generation_rt(&self, retired_generation: u64) {
        self.mailbox
            .retired_generation
            .fetch_max(retired_generation, Ordering::Release);
        if self.mailbox.slot_state.load(Ordering::Acquire) == SLOT_READY
            && let Ok(resp) = self.mailbox.resp_slot.try_lock()
            && resp.tag.generation <= retired_generation
        {
            drop(resp);
            if self
                .mailbox
                .slot_state
                .compare_exchange(SLOT_READY, SLOT_IDLE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.mailbox
                    .discarded_mismatch
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Wait-free `(discarded_late, discarded_mismatch)` telemetry counters. Zero locks, zero alloc.
    pub fn discard_counts_rt(&self) -> (u64, u64) {
        (
            self.mailbox.discarded_late.load(Ordering::Relaxed),
            self.mailbox.discarded_mismatch.load(Ordering::Relaxed),
        )
    }

    /// Wait-free microsecond timing breakdown of the most recent inference deadline miss.
    pub fn last_miss_diagnostics_rt(&self) -> WorkerMissDiagnostics {
        self.mailbox.last_miss_diagnostics()
    }

    fn try_submit_internal(
        &self,
        input: WorkerSnapshotInput<'_>,
        now_ns: u64,
    ) -> Result<(), WorkerError> {
        let policy_idx = input.tag.policy_idx as usize;
        if policy_idx >= self.policy_count || input.snapshot.len() > MAX_MAILBOX_SNAPSHOT_WORDS {
            return Err(WorkerError::InvalidRequest);
        }
        if self.mailbox.shutdown.load(Ordering::Acquire) {
            return Err(WorkerError::Stopped);
        }
        if input.tag.submit_deadline_ns != 0 && now_ns >= input.tag.submit_deadline_ns {
            self.mailbox
                .last_req_submit_ns
                .store(now_ns, Ordering::Relaxed);
            self.mailbox.last_req_budget_ns.store(0, Ordering::Relaxed);
            self.mailbox.last_req_wake_ns.store(0, Ordering::Relaxed);
            self.mailbox.last_req_done_ns.store(0, Ordering::Relaxed);
            self.mailbox
                .record_diagnostics(now_ns, input.tag, EvaluationFailureKind::None);
            self.mailbox.discarded_late.fetch_add(1, Ordering::Relaxed);
            return Err(WorkerError::MissedDeadline);
        }
        // Drain & permanently discard any stale unconsumed response before submitting.
        if self
            .mailbox
            .slot_state
            .compare_exchange(SLOT_READY, SLOT_IDLE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.mailbox
                .discarded_mismatch
                .fetch_add(1, Ordering::Relaxed);
        }
        if self.mailbox.slot_state.load(Ordering::Acquire) != SLOT_IDLE {
            return Err(WorkerError::Busy);
        }
        let Ok(mut req) = self.mailbox.req_slot.try_lock() else {
            return Err(WorkerError::Busy);
        };
        req.tag = input.tag;
        req.snapshot_len = input.snapshot.len();
        req.snapshot[..input.snapshot.len()].copy_from_slice(input.snapshot);
        let cur = thread::current();
        if req.waiter.as_ref().map(Thread::id) != Some(cur.id()) {
            req.waiter = Some(cur);
        }
        drop(req);

        let budget_ns = input.tag.submit_deadline_ns.saturating_sub(now_ns);
        self.mailbox
            .last_req_submit_ns
            .store(now_ns, Ordering::Relaxed);
        self.mailbox
            .last_req_budget_ns
            .store(budget_ns, Ordering::Relaxed);
        self.mailbox.last_req_wake_ns.store(0, Ordering::Relaxed);
        self.mailbox.last_req_done_ns.store(0, Ordering::Relaxed);

        self.mailbox
            .slot_state
            .store(SLOT_SUBMITTED, Ordering::Release);
        self.worker_thread.unpark();
        Ok(())
    }

    /// Non-blocking single-flight poll on the 50 Hz RT thread.
    ///
    /// Returns `Ok(Some(()))` when the exact matching in-budget result is copied into `output`,
    /// `Ok(None)` when the worker is still evaluating within budget, or `Err(...)` on deadline
    /// overrun, tag mismatch, retired generation, or evaluation error. Zero blocking locks.
    pub fn try_poll_result_rt(
        &self,
        expected_tag: InferenceTag,
        output: &mut WorkerStepOutput<'_>,
        now_ns: u64,
    ) -> Result<Option<()>, WorkerError> {
        if self.mailbox.shutdown.load(Ordering::Acquire) {
            return Err(WorkerError::Stopped);
        }
        let state = self.mailbox.slot_state.load(Ordering::Acquire);
        if state == SLOT_READY {
            let Ok(resp) = self.mailbox.resp_slot.try_lock() else {
                return Ok(None);
            };
            let tag = resp.tag;
            let failure_kind = resp.failure_kind;
            let action_len = resp.action_len;
            let retired = self.mailbox.retired_generation.load(Ordering::Acquire);
            let res = if tag != expected_tag || tag.generation <= retired {
                self.mailbox
                    .discarded_mismatch
                    .fetch_add(1, Ordering::Relaxed);
                Err(WorkerError::StaleTag)
            } else if expected_tag.submit_deadline_ns != 0
                && now_ns > expected_tag.submit_deadline_ns
            {
                self.mailbox
                    .record_diagnostics(now_ns, expected_tag, EvaluationFailureKind::None);
                self.mailbox.discarded_late.fetch_add(1, Ordering::Relaxed);
                Err(WorkerError::MissedDeadline)
            } else if failure_kind != EvaluationFailureKind::None {
                self.mailbox
                    .record_diagnostics(now_ns, expected_tag, failure_kind);
                Err(WorkerError::InferenceFailed)
            } else if action_len != output.positions_rad.len() {
                self.mailbox.record_diagnostics(
                    now_ns,
                    expected_tag,
                    EvaluationFailureKind::InvalidObservationDim,
                );
                Err(WorkerError::InferenceFailed)
            } else {
                output
                    .positions_rad
                    .copy_from_slice(&resp.positions[..action_len]);
                output
                    .raw_action
                    .copy_from_slice(&resp.raw_action[..action_len]);
                Ok(Some(()))
            };
            drop(resp);
            // Release slot unconditionally so a rejected result can NEVER leak into a later tick.
            self.mailbox.slot_state.store(SLOT_IDLE, Ordering::Release);
            return res;
        }
        if state == SLOT_IDLE {
            // Worker already dropped an expired/retired result without publishing SLOT_READY.
            return Err(WorkerError::MissedDeadline);
        }
        if expected_tag.submit_deadline_ns != 0 && now_ns >= expected_tag.submit_deadline_ns {
            self.mailbox
                .record_diagnostics(now_ns, expected_tag, EvaluationFailureKind::None);
            self.mailbox.discarded_late.fetch_add(1, Ordering::Relaxed);
            return Err(WorkerError::MissedDeadline);
        }
        Ok(None)
    }

    /// Submits a single-flight inference request and polls up to `input.tag.submit_deadline_ns`
    /// on unified `CLOCK_MONOTONIC` with ZERO blocking `Mutex::lock()`, ZERO `Condvar::wait`,
    /// and `(0, 0, 0)` heap allocations on the RT thread.
    pub fn submit_and_wait_rt(
        &self,
        input: WorkerSnapshotInput<'_>,
        output: WorkerStepOutput<'_>,
    ) -> Result<(), WorkerError> {
        self.submit_and_wait_with_clock_rt(input, output, monotonic_ns)
    }

    /// Deterministic clock-injectable variant of [`Self::submit_and_wait_rt`]. Zero blocking locks.
    pub fn submit_and_wait_with_clock_rt(
        &self,
        input: WorkerSnapshotInput<'_>,
        mut output: WorkerStepOutput<'_>,
        clock_ns: fn() -> u64,
    ) -> Result<(), WorkerError> {
        if output.positions_rad.len() > MAX_MAILBOX_ACTION_WORDS
            || output.positions_rad.len() != output.raw_action.len()
        {
            return Err(WorkerError::InvalidRequest);
        }
        let tag = input.tag;
        self.try_submit_internal(input, clock_ns())?;
        let mut spins = 0u32;
        loop {
            let now = clock_ns();
            if self.try_poll_result_rt(tag, &mut output, now)?.is_some() {
                return Ok(());
            }
            if spins < RT_SPIN_ITERS {
                spins += 1;
                hint::spin_loop();
                continue;
            }
            if tag.submit_deadline_ns == 0 {
                thread::park_timeout(std::time::Duration::from_millis(10));
                continue;
            }
            let rem_ns = tag.submit_deadline_ns.saturating_sub(now);
            if rem_ns > 0 {
                // Single bounded futex wait until exact `submit_deadline_ns`;
                // `ort-worker` unparks us immediately on completion.
                thread::park_timeout(std::time::Duration::from_nanos(rem_ns));
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        self.mailbox.shutdown.store(true, Ordering::Release);
        self.worker_thread.unpark();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(
    mailbox: Arc<SharedMailbox>,
    policies: Vec<Arc<dyn PreloadedPolicySlot>>,
    prio_tx: SyncSender<RtPriorityOutcome>,
) {
    let prio = boost_current_thread_rt_priority(ORT_WORKER_FIFO_PRIORITY);
    let _ = prio_tx.send(prio);
    // Drop startup channel sender before allocating scratch or entering the RT worker loop.
    drop(prio_tx);

    // Worker-local pre-allocated fixed scratch buffers (allocated once before loop; zero alloc in loop!).
    let mut local_snapshot = Box::new([0.0f64; MAX_MAILBOX_SNAPSHOT_WORDS]);
    let mut local_positions = [0.0f64; MAX_MAILBOX_ACTION_WORDS];
    let mut local_raw_action = [0.0f64; MAX_MAILBOX_ACTION_WORDS];

    loop {
        if mailbox.shutdown.load(Ordering::Acquire) {
            return;
        }
        if mailbox.slot_state.load(Ordering::Acquire) != SLOT_SUBMITTED {
            thread::park();
            continue;
        }

        let wake_ns = monotonic_ns();
        mailbox.last_req_wake_ns.store(wake_ns, Ordering::Release);

        let (tag, snap_len, waiter) = {
            let Ok(req) = mailbox.req_slot.try_lock() else {
                thread::yield_now();
                continue;
            };
            let snap_len = req.snapshot_len;
            local_snapshot[..snap_len].copy_from_slice(&req.snapshot[..snap_len]);
            (req.tag, snap_len, req.waiter.clone())
        };
        mailbox.slot_state.store(SLOT_RUNNING, Ordering::Release);

        let (failure_kind, action_len) = match policies.get(tag.policy_idx as usize) {
            Some(policy) => {
                let n = policy.action_words();
                match policy.evaluate_slot(
                    &local_snapshot[..snap_len],
                    tag.submit_deadline_ns,
                    &mut local_positions[..n],
                    &mut local_raw_action[..n],
                ) {
                    Ok(()) => (EvaluationFailureKind::None, n),
                    Err(kind) => (kind, n),
                }
            }
            None => (EvaluationFailureKind::RuntimeError, 0),
        };
        let done_ns = monotonic_ns();
        mailbox.last_req_done_ns.store(done_ns, Ordering::Release);

        // If deadline elapsed or generation was retired while evaluating, discard immediately.
        let retired = mailbox.retired_generation.load(Ordering::Acquire);
        if tag.generation <= retired {
            mailbox.discarded_mismatch.fetch_add(1, Ordering::Relaxed);
            mailbox.slot_state.store(SLOT_IDLE, Ordering::Release);
            if let Some(t) = waiter {
                t.unpark();
            }
            continue;
        }
        if tag.submit_deadline_ns != 0 && done_ns > tag.submit_deadline_ns {
            mailbox.record_diagnostics(done_ns, tag, EvaluationFailureKind::None);
            mailbox.discarded_late.fetch_add(1, Ordering::Relaxed);
            mailbox.slot_state.store(SLOT_IDLE, Ordering::Release);
            if let Some(t) = waiter {
                t.unpark();
            }
            continue;
        }

        if let Ok(mut resp) = mailbox.resp_slot.try_lock() {
            resp.tag = tag;
            resp.failure_kind = failure_kind;
            resp.action_len = action_len;
            resp.positions[..action_len].copy_from_slice(&local_positions[..action_len]);
            resp.raw_action[..action_len].copy_from_slice(&local_raw_action[..action_len]);
            drop(resp);
            mailbox.slot_state.store(SLOT_READY, Ordering::Release);
        } else {
            mailbox.discarded_mismatch.fetch_add(1, Ordering::Relaxed);
            mailbox.slot_state.store(SLOT_IDLE, Ordering::Release);
        }
        if let Some(t) = waiter {
            t.unpark();
        }
    }
}
