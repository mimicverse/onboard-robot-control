// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Unit tests for the preloaded warmed `InferenceWorker` single-flight mailbox and late-result discard.

use onboard_robot_control_policy::{
    EvaluationFailureKind, InferenceWorker, PreloadedPolicySlot, WorkerError, WorkerSnapshotInput,
    WorkerStepOutput,
};
use onboard_robot_control_sdk::{InferenceTag, monotonic_ns};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

struct DelayPolicy {
    delay_ms: Arc<AtomicU64>,
    bias: f64,
}

impl PreloadedPolicySlot for DelayPolicy {
    fn snapshot_words(&self) -> usize {
        4
    }
    fn action_words(&self) -> usize {
        2
    }
    fn evaluate_slot(
        &self,
        snapshot: &[f64],
        _cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        let ms = self.delay_ms.load(Ordering::Acquire);
        if ms > 0 {
            thread::sleep(Duration::from_millis(ms));
        }
        out_positions[0] = snapshot[0] + self.bias;
        out_positions[1] = snapshot[1] - self.bias;
        out_raw_action[0] = snapshot[0];
        out_raw_action[1] = snapshot[1];
        Ok(())
    }
}

#[test]
fn worker_executes_in_budget_and_permanently_discards_late_results() {
    let delay = Arc::new(AtomicU64::new(0));
    let worker = InferenceWorker::spawn(vec![Arc::new(DelayPolicy {
        delay_ms: Arc::clone(&delay),
        bias: 0.25,
    })])
    .unwrap();

    let now = monotonic_ns();
    let mut pos = [0.0; 2];
    let mut raw = [0.0; 2];
    worker
        .submit_and_wait_rt(
            WorkerSnapshotInput {
                tag: InferenceTag {
                    generation: 1,
                    policy_idx: 0,
                    slot: 1,
                    submit_deadline_ns: now + 50_000_000,
                },
                snapshot: &[1.0, 2.0, 0.0, 0.0],
            },
            WorkerStepOutput {
                positions_rad: &mut pos,
                raw_action: &mut raw,
            },
        )
        .unwrap();
    assert_eq!(pos, [1.25, 1.75]);

    // Inject a stall that misses the 5ms deadline; result MUST be rejected and discarded.
    delay.store(30, Ordering::Release);
    let t_late = monotonic_ns();
    let mut late_pos = [9.0, 9.0];
    let mut late_raw = [9.0, 9.0];
    let err = worker
        .submit_and_wait_rt(
            WorkerSnapshotInput {
                tag: InferenceTag {
                    generation: 1,
                    policy_idx: 0,
                    slot: 2,
                    submit_deadline_ns: t_late + 5_000_000,
                },
                snapshot: &[99.0, 99.0, 0.0, 0.0],
            },
            WorkerStepOutput {
                positions_rad: &mut late_pos,
                raw_action: &mut late_raw,
            },
        )
        .unwrap_err();
    assert_eq!(err, WorkerError::MissedDeadline);
    // Output buffers were NOT mutated by the late result.
    assert_eq!(late_pos, [9.0, 9.0]);
    let diag = worker.last_miss_diagnostics_rt();
    assert!(
        (4_000..=5_000).contains(&diag.budget_us),
        "expected recorded miss budget_us in 4000..=5000 us, got {diag:?}"
    );
    assert!(
        diag.total_us >= 4_500,
        "expected recorded miss total_us near 5ms budget, got {diag:?}"
    );
    assert!(
        diag.wakeup_us + diag.eval_us >= 4_000,
        "expected wakeup_us + eval_us breakdown to account for elapsed time, got {diag:?}"
    );

    // Bounded condition poll waiting for the stalled evaluation to finish and be discarded by the
    // worker, then submit a brand-new generation: stale output from generation 1 must never bleed
    // into generation 2.
    delay.store(0, Ordering::Release);
    let discard_deadline = Instant::now() + Duration::from_secs(1);
    while worker.discard_counts_rt().0 < 2 {
        assert!(
            Instant::now() < discard_deadline,
            "stalled worker did not finish and discard late evaluation within 1s"
        );
        thread::sleep(Duration::from_millis(1));
    }
    let submit_deadline = Instant::now() + Duration::from_secs(1);
    loop {
        let t_next = monotonic_ns();
        match worker.submit_and_wait_rt(
            WorkerSnapshotInput {
                tag: InferenceTag {
                    generation: 2,
                    policy_idx: 0,
                    slot: 3,
                    submit_deadline_ns: t_next + 50_000_000,
                },
                snapshot: &[0.5, -0.5, 0.0, 0.0],
            },
            WorkerStepOutput {
                positions_rad: &mut pos,
                raw_action: &mut raw,
            },
        ) {
            Ok(()) => break,
            Err(WorkerError::Busy) if Instant::now() < submit_deadline => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(err) => panic!("generation 2 submission failed unexpectedly: {err:?}"),
        }
    }
    assert_eq!(pos, [0.75, -0.75]);
    let (late_count, _) = worker.discard_counts_rt();
    assert!(late_count >= 2);
}

#[test]
fn worker_unparks_waiting_rt_thread_promptly_after_spin_phase() {
    // Delay slightly beyond the short spin window (~2 ms) so `submit_and_wait_rt` enters the
    // clean park path and is woken immediately by `ort-worker`'s `unpark_rt_waiter()` well
    // inside the 15 ms budget without busy-spinning.
    let delay = Arc::new(AtomicU64::new(2));
    let worker = InferenceWorker::spawn(vec![Arc::new(DelayPolicy {
        delay_ms: Arc::clone(&delay),
        bias: 0.5,
    })])
    .unwrap();

    for slot in 1..=5u64 {
        let start = monotonic_ns();
        let mut pos = [0.0; 2];
        let mut raw = [0.0; 2];
        worker
            .submit_and_wait_rt(
                WorkerSnapshotInput {
                    tag: InferenceTag {
                        generation: 1,
                        policy_idx: 0,
                        slot,
                        submit_deadline_ns: start + 15_000_000,
                    },
                    snapshot: &[1.0, 2.0, 0.0, 0.0],
                },
                WorkerStepOutput {
                    positions_rad: &mut pos,
                    raw_action: &mut raw,
                },
            )
            .expect("parked RT waiter must wake cleanly before 15 ms budget");
        assert_eq!(pos, [1.5, 1.5]);
    }
}

struct ClassifiedErrorPolicy {
    next_error: Arc<AtomicU64>,
}

impl PreloadedPolicySlot for ClassifiedErrorPolicy {
    fn snapshot_words(&self) -> usize {
        4
    }
    fn action_words(&self) -> usize {
        2
    }
    fn evaluate_slot(
        &self,
        _snapshot: &[f64],
        _cutoff_ns: u64,
        _out_positions: &mut [f64],
        _out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        let raw = self.next_error.load(Ordering::Acquire) as u8;
        let kind = EvaluationFailureKind::from_u8(raw);
        if kind == EvaluationFailureKind::None {
            Ok(())
        } else {
            Err(kind)
        }
    }
}

#[test]
fn worker_propagates_structured_evaluation_failure_kind_across_boundary() {
    let next_err = Arc::new(AtomicU64::new(0));
    let worker = InferenceWorker::spawn(vec![Arc::new(ClassifiedErrorPolicy {
        next_error: Arc::clone(&next_err),
    })])
    .unwrap();

    for (idx, kind) in [
        EvaluationFailureKind::InvalidObservationDim,
        EvaluationFailureKind::NonFiniteInput,
        EvaluationFailureKind::RuntimeError,
        EvaluationFailureKind::NonFiniteOutput,
        EvaluationFailureKind::ActionBoundsViolation,
    ]
    .into_iter()
    .enumerate()
    {
        next_err.store(u64::from(kind as u8), Ordering::Release);
        let now = monotonic_ns();
        let slot = (idx as u64) + 10;
        let mut pos = [0.0; 2];
        let mut raw = [0.0; 2];
        let err = worker
            .submit_and_wait_rt(
                WorkerSnapshotInput {
                    tag: InferenceTag {
                        generation: 1,
                        policy_idx: 0,
                        slot,
                        submit_deadline_ns: now + 50_000_000,
                    },
                    snapshot: &[0.0; 4],
                },
                WorkerStepOutput {
                    positions_rad: &mut pos,
                    raw_action: &mut raw,
                },
            )
            .unwrap_err();
        assert_eq!(err, WorkerError::InferenceFailed);
        let diag = worker.last_miss_diagnostics_rt();
        assert_eq!(diag.failure_kind, kind);
        assert_eq!(diag.policy_idx, 0);
        assert_eq!(diag.slot, slot);
    }
}
