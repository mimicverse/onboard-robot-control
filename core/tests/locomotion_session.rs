// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_hardware_sdk::{
    Adoption, CommandBackend, Generation, HardwareBackend, RequestNumber, Transaction,
    Transmission,
    joint::{
        self, Command as JointCommand, Control as JointControl, Receipt as JointReceipt,
        Revocation as JointRevocation,
    },
};
use onboard_robot_control_core::{
    BodyActuation, BodyBinding, BodyFeedback, BodyHandbackNotice, BodyMode, BodyObservationBinding,
    BodyScope, BodyStopConfirmation, BodyStopTime, CommitPoweredHandoff, Core, DeviceBinding,
    JointRange, MissingCandidate, Mode, ModeScope, ObservationPermit, ObservedBodyFeedback,
    PolicyMode, PoweredHandoffPreparation, PrefixEvidence, ReferenceInput, RunBinding, RunConfig,
    Source, SourceRole, TrackingMode, TransitionInput, WalkAcceleration, WalkInput, read_host_stop,
};
#[cfg(feature = "simulation")]
use onboard_robot_control_core::{BodyCancelReset, ResetProgress};
use onboard_robot_control_sdk::{
    ActuationPhase, BodyObservation, BodyVelocity, BootTime, Client, Command, ControlPolicy,
    ExecutionBinding, FragmentOutput, JointFeedback, LocomotionPredecessor, ManagedState,
    Management, MotionEnd, Observation, Operation, OperationKind, Outcome, PolicyObservation,
    PolicyReference, PolicySnapshot, PolicyState, PoweredEntryAxis, PrefixRequirement,
    ReleaseTarget, Request, RequestFrame, TransitionSchedule, WaitCondition, read_outcome,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, io,
    num::NonZeroUsize,
    os::unix::{
        fs::{DirBuilderExt, MetadataExt},
        net::UnixStream,
    },
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const PERIOD: Duration = Duration::from_millis(20);
const ADOPTION_MARGIN: Duration = Duration::from_millis(1);
const MODES: [&str; 4] = ["walk-up", "descent", "walk-down", "rise"];
const SETTLEMENT: &str = "settlement";
const HOLD_OBSERVED: &str = "hold-observed";

fn authorized_modes() -> BTreeSet<String> {
    MODES
        .into_iter()
        .chain([SETTLEMENT, HOLD_OBSERVED])
        .map(str::to_owned)
        .collect()
}

struct Policy {
    transition: bool,
    reject_candidate: bool,
    prepare_walk_slots: u64,
}

#[derive(Default)]
struct SequentialPolicyState(u64);

impl PolicyState for SequentialPolicyState {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        _: &mut [f64],
    ) -> io::Result<onboard_robot_control_sdk::MotionStage> {
        if self.0 != observation.sequence {
            return Err(io::Error::other(
                "fixture policy observation is not consecutive",
            ));
        }
        self.0 += 1;
        Ok(onboard_robot_control_sdk::MotionStage::Actor)
    }
}

fn sequential_policy_state() -> Box<dyn PolicyState> {
    Box::<SequentialPolicyState>::default()
}

impl ControlPolicy for Policy {
    fn requires_manual_grid(&self) -> bool {
        self.prepare_walk_slots != 0
    }

    fn powered_entry(&self) -> Option<Vec<PoweredEntryAxis>> {
        Some(vec![
            PoweredEntryAxis {
                joint: "joint-1".into(),
                position_rad: 0.0,
                hold_target_rad: 0.0,
                limits_rad: [-1.0, 1.0],
                tolerance_rad: 0.1,
            },
            PoweredEntryAxis {
                joint: "joint-2".into(),
                position_rad: 0.0,
                hold_target_rad: 0.0,
                limits_rad: [-1.0, 1.0],
                tolerance_rad: 0.1,
            },
        ])
    }

    fn transition_schedule(&self) -> Option<TransitionSchedule> {
        self.transition.then_some(TransitionSchedule {
            period: PERIOD,
            slots: 2.try_into().unwrap(),
        })
    }

    fn support_tail_slots(&self) -> Option<std::num::NonZeroU32> {
        2.try_into().ok()
    }

    fn qualify_entry(&self, feedback: &dyn JointFeedback, _: BodyObservation) -> io::Result<()> {
        if self.transition && feedback.sample(0).unwrap().position_rad > 0.5 {
            return Err(io::Error::other(
                "continuation joint is outside the entry window",
            ));
        }
        Ok(())
    }

    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let sample = snapshot.observation.feedback.sample(0).unwrap();
        assert_eq!(snapshot.observation.feedback.joint_count(), 2);
        let step = output.step(0).unwrap();
        let position = match snapshot.observation.reference {
            PolicyReference::Transition { elapsed } if elapsed == PERIOD * 2 => 0.25,
            _ => sample.position_rad + 0.01,
        };
        step.positions_rad
            .fill(if self.reject_candidate { 2.0 } else { position });
        step.raw_action.fill(0.0);
        step.control.prefix = Some(PrefixRequirement::Any);
        step.control.preparing_walk = snapshot.observation.sequence < self.prepare_walk_slots;
        Ok(())
    }
}

#[derive(Default)]
struct State {
    generation: u64,
    torque: bool,
    enables: usize,
    revokes: usize,
    revoke_all_attempts: Vec<u64>,
    strict_generation_match: bool,
    #[cfg(feature = "simulation")]
    reset_generation: Option<u64>,
    #[cfg(feature = "simulation")]
    resets: usize,
    retired: usize,
    last_write_ns: u64,
    writes: Vec<(Transaction, f64)>,
    admission_attempts: Vec<(Transaction, Instant)>,
    admission_checks: Vec<(Transaction, u64, Result<(), io::ErrorKind>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PauseAt {
    Read,
    Admission(Transaction),
    InFlight,
    Adopted,
    BeforeRevoke,
    #[cfg(feature = "simulation")]
    Reset,
}

#[derive(Default)]
struct PausedCycle {
    next: Option<PauseAt>,
    reached: bool,
    resume: bool,
}

type StopFeedbackOverride = fn(&mut joint::Batch);

#[derive(Clone, Default)]
struct DeviceState {
    operations: Arc<Mutex<State>>,
    revoked: Arc<Condvar>,
    sequential_policy: bool,
    reject_candidate: bool,
    prepare_walk_slots: u64,
    admission_interleave: bool,
    fail_initial_cycle: Arc<AtomicBool>,
    manual_acceleration: Option<WalkAcceleration>,
    uncertain_enable: Arc<AtomicBool>,
    uncertain_slot: Option<u64>,
    displaced: Arc<AtomicBool>,
    faulted: Arc<AtomicBool>,
    moving_after_stop: Arc<AtomicBool>,
    feedback_limit_margin_rad: f64,
    #[cfg(feature = "simulation")]
    fail_reset: Arc<AtomicBool>,
    fail_stop_read: Arc<AtomicBool>,
    cancel_settlement_max_wait: Option<Duration>,
    stop_reads: Arc<AtomicUsize>,
    stop_feedback: Arc<Mutex<Option<StopFeedbackOverride>>>,
    cycle_feedback: Arc<Mutex<Option<StopFeedbackOverride>>>,
    paused: Arc<(Mutex<PausedCycle>, Condvar)>,
}

#[derive(Debug)]
struct InitialCycleError;

impl fmt::Display for InitialCycleError {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        panic!("manual diagnostic must not format the provider error")
    }
}

impl std::error::Error for InitialCycleError {}

impl DeviceState {
    #[cfg(feature = "simulation")]
    fn reset_cancel(
        &self,
        generation: u64,
        protection_end: Instant,
        progress: &mut ResetProgress,
        authorize_reset: &mut dyn FnMut() -> io::Result<Instant>,
    ) -> io::Result<()> {
        if !progress.fenced {
            self.revoke(Generation(generation), protection_end)?;
            assert!(Instant::now() < protection_end);
            progress.fenced = true;
        }
        let reset_end = authorize_reset()?;
        self.pause_cycle(PauseAt::Reset);
        if Instant::now() >= reset_end {
            return Err(io::ErrorKind::TimedOut.into());
        }
        progress.started = true;
        let mut state = self.operations.lock().unwrap();
        assert_eq!(state.generation, generation);
        assert!(!state.torque);
        if self.fail_reset.load(Ordering::Acquire) {
            return Err(io::Error::other("fixture stand reset failed"));
        }
        if state.reset_generation != Some(generation) {
            state.reset_generation = Some(generation);
            state.resets += 1;
        }
        Ok(())
    }

    fn pause_at(&self, point: PauseAt) {
        let (paused, _) = &*self.paused;
        paused.lock().unwrap().next = Some(point);
    }

    fn pause_cycle(&self, point: PauseAt) {
        let (paused, signal) = &*self.paused;
        let mut paused = paused.lock().unwrap();
        if paused.next != Some(point) {
            return;
        }
        paused.next = None;
        paused.reached = true;
        signal.notify_one();
        let (guard, timed_out) = signal
            .wait_timeout_while(paused, Duration::from_secs(1), |pause| !pause.resume)
            .unwrap();
        drop(guard);
        assert!(
            !timed_out.timed_out(),
            "stop did not release the fixture cycle"
        );
    }

    fn wait_for_pause(&self) {
        let (paused, signal) = &*self.paused;
        let (guard, timed_out) = signal
            .wait_timeout_while(paused.lock().unwrap(), Duration::from_secs(1), |pause| {
                !pause.reached
            })
            .unwrap();
        drop(guard);
        assert!(
            !timed_out.timed_out(),
            "cycle did not reach the stop interleave"
        );
    }

    fn resume(&self) {
        let (paused, signal) = &*self.paused;
        paused.lock().unwrap().resume = true;
        signal.notify_one();
    }

    fn wait_for_revoke(&self) {
        let (state, _) = self
            .revoked
            .wait_timeout_while(
                self.operations.lock().unwrap(),
                Duration::from_secs(1),
                |state| state.revokes == 0,
            )
            .unwrap();
        assert_eq!(state.revokes, 1);
    }
}

impl JointRevocation for DeviceState {
    fn revoke(&self, generation: Generation, _: Instant) -> io::Result<()> {
        self.pause_cycle(PauseAt::BeforeRevoke);
        let mut state = self.operations.lock().unwrap();
        assert_eq!(state.generation, generation.get());
        state.torque = false;
        state.revokes += 1;
        self.revoked.notify_all();
        Ok(())
    }

    fn revoke_all(&self, generation: Generation, _: Instant) -> io::Result<()> {
        self.pause_cycle(PauseAt::BeforeRevoke);
        let mut state = self.operations.lock().unwrap();
        state.revoke_all_attempts.push(generation.get());
        if state.generation != generation.get() {
            if state.strict_generation_match {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            assert_eq!(state.generation, generation.get());
        }
        state.torque = false;
        state.revokes += 1;
        self.revoked.notify_all();
        Ok(())
    }
}

struct Body {
    state: DeviceState,
    body: Arc<BodyFeedback>,
    layout: Arc<joint::Binding>,
    receipts: BTreeMap<Transaction, JointReceipt>,
    prepared: Option<(Transaction, Instant)>,
}

fn fixture_stop_read(body: &mut Body, end: Instant) -> io::Result<(joint::Batch, BodyStopTime)> {
    body.state.stop_reads.fetch_add(1, Ordering::AcqRel);
    if body.state.fail_stop_read.load(Ordering::Acquire) {
        return Err(io::Error::other("fixture stop feedback is unavailable"));
    }
    let (mut batch, time) = read_host_stop(body, end)?;
    if let Some(override_feedback) = *body.state.stop_feedback.lock().unwrap() {
        override_feedback(&mut batch);
    }
    Ok((batch, time))
}

impl HardwareBackend for Body {
    type Capabilities = joint::Binding;
    type Observation = joint::Batch;

    fn capabilities(&self) -> &joint::Binding {
        &self.layout
    }

    fn read(&mut self, _: Instant) -> io::Result<joint::Batch> {
        let observed = Instant::now();
        self.body.publish(Some(BodyObservation {
            angular_velocity_rad_per_s: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
            first_observed: observed,
            last_observed: observed,
        }))?;
        let state = self.state.operations.lock().unwrap();
        let velocity = if !state.torque && self.state.moving_after_stop.load(Ordering::Acquire) {
            1.0
        } else {
            0.0
        };
        let position = if self.state.displaced.load(Ordering::Acquire) {
            0.7
        } else {
            0.1
        };
        Ok(joint::Batch {
            binding: Arc::clone(&self.layout),
            started_at: observed,
            finished_at: observed,
            synchronized: true,
            samples: self
                .layout
                .joints
                .iter()
                .map(|joint| {
                    (
                        joint.id,
                        Ok(joint::Feedback {
                            torque_enabled: joint.id < 3 && state.torque,
                            torque_verified_at: Some(observed),
                            alarm: false,
                            first_observed_at: observed,
                            last_observed_at: observed,
                            position_rad: Some(position),
                            velocity_rad_per_s: Some(velocity),
                            current_a: None,
                            voltage_v: None,
                            temperature_c: None,
                            status_flags: None,
                        }),
                    )
                })
                .collect(),
        })
    }
}

impl CommandBackend for Body {
    type Command = JointCommand;
    type Receipt = JointReceipt;

    fn acquire(&mut self, _: Instant) -> io::Result<Generation> {
        let mut state = self.state.operations.lock().unwrap();
        state.generation += 1;
        Ok(Generation(state.generation))
    }

    fn submit(
        &mut self,
        tx: Transaction,
        command: JointCommand,
        end: Instant,
    ) -> io::Result<JointReceipt> {
        self.submit_guarded(tx, command, end, || Ok(()))
    }

    fn query(&mut self, tx: Transaction) -> Option<&JointReceipt> {
        self.receipts.get(&tx)
    }

    fn revoke(&mut self, generation: Generation, end: Instant) -> io::Result<()> {
        self.state.revoke(generation, end)
    }
}

impl JointControl for Body {
    type Revocation = DeviceState;

    fn revocation(&self) -> DeviceState {
        self.state.clone()
    }

    fn acquire_joints(&mut self, ids: &[u8], end: Instant) -> io::Result<Generation> {
        assert_eq!(ids, &[1, 2]);
        self.acquire(end)
    }

    fn require_receipt_capacity(
        &self,
        generation: Generation,
        count: NonZeroUsize,
        _: Instant,
    ) -> io::Result<()> {
        assert_eq!(
            generation.get(),
            self.state.operations.lock().unwrap().generation
        );
        assert!(count.get() == 3 || count.get() > 8);
        Ok(())
    }

    fn read_cycle(
        &mut self,
        tx: Transaction,
        _: &[u8],
        end: Instant,
    ) -> io::Result<Arc<joint::Batch>> {
        if self.state.fail_initial_cycle.load(Ordering::Acquire) {
            return Err(io::Error::other(InitialCycleError));
        }
        if self.state.faulted.load(Ordering::Acquire) {
            return Err(io::Error::other("feedback unavailable"));
        }
        assert!(self.prepared.replace((tx, end)).is_none());
        self.state.pause_cycle(PauseAt::Read);
        let mut batch = self.read(end)?;
        if let Some(override_fn) = *self.state.cycle_feedback.lock().unwrap() {
            override_fn(&mut batch);
        }
        Ok(Arc::new(batch))
    }

    fn discard_cycle(&mut self, tx: Transaction) {
        if self.prepared.is_some_and(|(prepared, _)| prepared == tx) {
            self.prepared = None;
        }
    }

    fn retire_cycle_receipt(&mut self, tx: Transaction) -> io::Result<()> {
        let receipt = self
            .receipts
            .remove(&tx)
            .expect("retirement needs original receipt");
        assert!(
            receipt
                .axes
                .iter()
                .all(|axis| axis.adoption == Adoption::Adopted)
        );
        self.state.operations.lock().unwrap().retired += 1;
        Ok(())
    }

    fn submit_guarded<G>(
        &mut self,
        tx: Transaction,
        command: JointCommand,
        end: Instant,
        guard: impl FnOnce() -> io::Result<G>,
    ) -> io::Result<JointReceipt> {
        assert_eq!(self.prepared, Some((tx, end)));
        let checked_at =
            if self.state.admission_interleave && matches!(&command, JointCommand::Positions(_)) {
                self.state
                    .operations
                    .lock()
                    .unwrap()
                    .admission_attempts
                    .push((tx, end));
                self.state.pause_cycle(PauseAt::Admission(tx));
                if Instant::now() >= end {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                Some(onboard_robot_control_sdk::monotonic_ns())
            } else {
                None
            };
        let result = guard();
        if let Some(checked_at) = checked_at {
            let verdict = result.as_ref().map(|_| ()).map_err(io::Error::kind);
            self.state
                .operations
                .lock()
                .unwrap()
                .admission_checks
                .push((tx, checked_at, verdict));
        }
        let gate = result?;
        if self.state.admission_interleave && Instant::now() >= end {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.prepared = None;
        if self.state.uncertain_slot == Some(tx.request.get()) {
            drop(gate);
            self.state.pause_cycle(PauseAt::InFlight);
            let kind = if self.state.operations.lock().unwrap().torque {
                thread::sleep(end.saturating_duration_since(Instant::now()));
                io::ErrorKind::TimedOut
            } else {
                io::ErrorKind::Interrupted
            };
            let receipt = JointReceipt {
                transaction: tx,
                axes: (1..=2)
                    .map(|id| joint::AxisReceipt {
                        id,
                        transmission: Transmission::PartialOrUnknown,
                        adoption: Adoption::Unknown,
                        observed_at: Instant::now(),
                        evidence: io::Error::from(kind).to_string(),
                    })
                    .collect(),
            };
            assert!(self.receipts.insert(tx, receipt).is_none());
            return Err(kind.into());
        }
        let mut state = self.state.operations.lock().unwrap();
        assert_eq!(state.generation, tx.generation.get());
        let adoption = if matches!(&command, JointCommand::HoldAndEnable)
            && self.state.uncertain_enable.load(Ordering::Acquire)
        {
            Adoption::Unknown
        } else {
            Adoption::Adopted
        };
        let receipt = JointReceipt {
            transaction: tx,
            axes: (1..=2)
                .map(|id| joint::AxisReceipt {
                    id,
                    transmission: Transmission::Sent,
                    adoption,
                    observed_at: Instant::now(),
                    evidence: "fixture adoption".into(),
                })
                .collect(),
        };
        assert!(self.receipts.insert(tx, receipt.clone()).is_none());
        drop(gate);
        match command {
            JointCommand::HoldAndEnable => {
                state.torque = true;
                state.enables += 1;
            }
            JointCommand::Positions(goals) => {
                assert!(state.torque);
                assert_eq!(goals.iter().map(|goal| goal.id).collect::<Vec<_>>(), [1, 2]);
                state.writes.push((tx, goals[0].position_rad));
                state.last_write_ns = onboard_robot_control_sdk::monotonic_ns();
            }
        }
        drop(state);
        self.state.pause_cycle(PauseAt::Adopted);
        Ok(receipt)
    }
}

fn layout() -> Arc<joint::Binding> {
    Arc::new(joint::Binding {
        joints: (1..=3)
            .map(|id| joint::Joint {
                id,
                name: format!("joint-{id}"),
                position_limits_rad: Some([-1.0, 1.0]),
                identified: true,
            })
            .collect(),
    })
}

fn resources() -> Vec<String> {
    vec!["joint-1".into(), "joint-2".into()]
}

fn open(
    path: &Path,
    state: DeviceState,
    notice: Option<Arc<BodyHandbackNotice>>,
) -> (Arc<Core<Body>>, Arc<BodyFeedback>) {
    let mut options =
        onboard_robot_control_core::BodyOptions::default().with_body_observations(true);
    options.handback = notice;
    open_with_options(path, state, options)
}

#[cfg(feature = "simulation")]
fn open_fixture(
    path: &Path,
    state: DeviceState,
    notice: Option<Arc<BodyHandbackNotice>>,
    reset: Option<BodyCancelReset<DeviceState>>,
) -> (Arc<Core<Body>>, Arc<BodyFeedback>) {
    let mut options =
        onboard_robot_control_core::BodyOptions::default().with_body_observations(true);
    options.handback = notice;
    if let Some(reset) = reset {
        options = options.with_cancel_reset(reset);
    }
    open_with_options(path, state, options)
}

fn open_with_options(
    path: &Path,
    state: DeviceState,
    options: onboard_robot_control_core::BodyOptions<Body>,
) -> (Arc<Core<Body>>, Arc<BodyFeedback>) {
    let body = Arc::new(BodyFeedback::new(0.01).unwrap());
    let layout = layout();
    let mut modes = MODES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let transition = index % 2 != 0;
            let max_observation_age = Duration::from_millis(80);
            let max_observation_span = max_observation_age;
            let body = Arc::clone(&body);
            Mode {
                name: (*name).into(),
                priority: 1,
                preempts: BTreeSet::new(),
                scope: ModeScope::Body(BodyMode {
                    scope: BodyScope::Joints(resources()),
                    synchronized_feedback: true,
                    tracking: Some(Box::new(TrackingMode {
                        slots: 2.try_into().unwrap(),
                        period: PERIOD,
                        startup_timeout: Duration::from_millis(500),
                        cycle_budget: PERIOD,
                        policy: PolicyMode {
                            input: if transition {
                                ReferenceInput::Transition(TransitionInput {
                                    body,
                                    max_observation_age,
                                    max_observation_span,
                                })
                            } else {
                                ReferenceInput::Walk(WalkInput {
                                    forward_m_per_s: -1.0..=1.0,
                                    lateral_m_per_s: -1.0..=1.0,
                                    yaw_rad_per_s: -1.0..=1.0,
                                    manual_acceleration: state.manual_acceleration,
                                    body,
                                    max_observation_age,
                                    max_observation_span,
                                })
                            },
                            evaluator: Arc::new(Policy {
                                transition,
                                reject_candidate: state.reject_candidate,
                                prepare_walk_slots: if transition {
                                    0
                                } else {
                                    state.prepare_walk_slots
                                },
                            }),
                            new_state: if state.sequential_policy {
                                Some(Box::new(sequential_policy_state))
                            } else {
                                None
                            },
                            snapshot_words: 0,
                            action_words: 1,
                            horizon: 1.try_into().unwrap(),
                            workers: 1.try_into().unwrap(),
                            submission_budget: Duration::from_millis(3),
                            prefix_evidence: PrefixEvidence::Adoption,
                            missing: MissingCandidate::Protect,
                        },
                    })),
                }),
            }
        })
        .collect::<Vec<_>>();
    modes.push(Mode {
        name: HOLD_OBSERVED.into(),
        priority: 1,
        preempts: BTreeSet::new(),
        scope: ModeScope::Body(BodyMode {
            scope: BodyScope::Joints(resources()),
            synchronized_feedback: true,
            tracking: Some(Box::new(TrackingMode {
                slots: 2.try_into().unwrap(),
                period: PERIOD,
                startup_timeout: Duration::from_millis(500),
                cycle_budget: PERIOD,
                policy: PolicyMode {
                    input: ReferenceInput::Positions,
                    evaluator: Arc::new(Policy {
                        transition: false,
                        reject_candidate: true,
                        prepare_walk_slots: 0,
                    }),
                    new_state: None,
                    snapshot_words: 0,
                    action_words: 1,
                    horizon: 1.try_into().unwrap(),
                    workers: 1.try_into().unwrap(),
                    submission_budget: Duration::from_millis(3),
                    prefix_evidence: PrefixEvidence::Adoption,
                    missing: MissingCandidate::HoldObserved,
                },
            })),
        }),
    });
    modes.push(Mode {
        name: SETTLEMENT.into(),
        priority: 1,
        preempts: BTreeSet::new(),
        scope: ModeScope::Body(BodyMode {
            scope: BodyScope::Joints(resources()),
            synchronized_feedback: true,
            tracking: None,
        }),
    });
    let config = RunConfig {
        identity: "fixture".into(),
        device: DeviceBinding::Body(BodyBinding {
            locomotion_session: true,
            joints: layout
                .joints
                .iter()
                .map(|joint| {
                    (
                        joint.name.clone(),
                        JointRange {
                            device_id: joint.id,
                            min_rad: -1.0,
                            max_rad: 1.0,
                        },
                    )
                })
                .collect(),
            max_feedback_age: Duration::from_millis(75),
            max_sample_span: Duration::from_millis(5),
            adoption_margin: ADOPTION_MARGIN,
            stopped_velocity_rad_per_s: 0.05,
            feedback_limit_margin_rad: state.feedback_limit_margin_rad,
            max_active_velocity_rad_per_s: None,
            max_tracking_error_rad: None,
            stop_confirmation: BodyStopConfirmation {
                minimum_duration: Duration::from_millis(3),
                max_sample_gap: Duration::from_millis(90),
                cancel_settlement_max_wait: state.cancel_settlement_max_wait,
            },
        }),
        sources: [(
            (
                std::fs::metadata(path.parent().unwrap()).unwrap().uid(),
                SourceRole::SkillRuntime,
            ),
            Source {
                identity: "fixture-skill".into(),
                generation: 1,
                role: SourceRole::SkillRuntime,
                modes: authorized_modes(),
            },
        )]
        .into(),
        modes,
        observation_readers: 1,
        max_grant: Duration::from_secs(5),
        protection_budget: Duration::from_millis(200),
    };
    let binding = RunBinding {
        config,
        valid_for: Duration::from_secs(20),
        reclaim_after: Duration::from_secs(20),
    };
    let open = || {
        Ok((
            Body {
                state,
                body: Arc::clone(&body),
                layout,
                receipts: BTreeMap::new(),
                prepared: None,
            },
            fixture_stop_read as onboard_robot_control_core::BodyStopRead<Body>,
        ))
    };
    let core = Core::open_body(binding, path, open, options).unwrap();
    (core, body)
}

fn session(core: &Arc<Core<Body>>) -> (UnixStream, thread::JoinHandle<io::Result<()>>) {
    session_with_claim(
        core,
        &execution_claim(BootTime::after(Duration::from_secs(10)).unwrap()),
    )
}

fn execution_claim(until: BootTime) -> ExecutionBinding {
    ExecutionBinding {
        run_binding: "fixture".into(),
        execution: "execution".into(),
        step: "control".into(),
        target_revision: 1,
        modes: authorized_modes(),
        until,
    }
}

fn session_with_claim(
    core: &Arc<Core<Body>>,
    claim: &ExecutionBinding,
) -> (UnixStream, thread::JoinHandle<io::Result<()>>) {
    let (client, server) = UnixStream::pair().unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let core = Arc::clone(core);
    let worker = thread::spawn(move || core.serve_execution(server, Duration::from_secs(1)));
    Client::bind_execution(client.try_clone().unwrap(), claim).unwrap();
    (client, worker)
}

fn call(client: &mut UnixStream, request: Request) -> Outcome {
    RequestFrame::encode(&request)
        .unwrap()
        .write_to(client)
        .unwrap();
    read_outcome(client).unwrap()
}

fn query(client: &mut UnixStream, kind: OperationKind, number: u64) -> Outcome {
    call(client, Request::Query(Operation { kind, number }))
}

fn wait<T>(mut sample: impl FnMut() -> Option<T>) -> T {
    let end = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(outcome) = sample() {
            return outcome;
        }
        assert!(Instant::now() < end, "outcome did not settle");
        thread::sleep(Duration::from_millis(2));
    }
}

fn wait_for_drain(core: &Core<Body>) {
    let end = Instant::now() + Duration::from_secs(1);
    let mut state = core.drain().unwrap();
    while state == ManagedState::Draining {
        assert!(Instant::now() < end, "control did not finish draining");
        thread::sleep(Duration::from_millis(2));
        state = core.managed_state();
    }
    assert_eq!(state, ManagedState::Drained);
}

fn acquire_manual(owner: &mut UnixStream) -> (u64, u64) {
    acquire_manual_mode(
        owner,
        MODES[0],
        BootTime::after(Duration::from_millis(300)).unwrap(),
    )
}

fn acquire_manual_request(number: u64, modes: Vec<String>, until: BootTime) -> Request {
    Request::AcquireManualLocomotion {
        number,
        binding: "fixture".into(),
        modes,
        resources: resources(),
        until,
    }
}

fn acquire_manual_mode(owner: &mut UnixStream, mode: &str, until: BootTime) -> (u64, u64) {
    let opened = call(owner, acquire_manual_request(1, vec![mode.into()], until));
    let Outcome::ManualLocomotionGranted {
        grant,
        device_generation,
        ..
    } = opened
    else {
        panic!("{opened:?}");
    };
    (grant, device_generation)
}

fn manual_enable(grant: u64, number: u64) -> Request {
    Request::Submit {
        number,
        grant,
        command: Command::HoldAndEnable,
        until: BootTime::after(Duration::from_millis(100)).unwrap(),
    }
}

fn manual_motion(grant: u64, number: u64, command: Command) -> Request {
    Request::Submit {
        number,
        grant,
        command,
        until: BootTime::after(Duration::from_secs(1)).unwrap(),
    }
}

fn manual_walk(mode: &str, speed: f64) -> Command {
    Command::WalkVelocity {
        mode: mode.into(),
        velocity: BodyVelocity {
            forward_m_per_s: speed,
            lateral_m_per_s: 0.0,
            yaw_rad_per_s: 0.0,
        },
    }
}

#[test]
fn configured_manual_rates_apply_to_adopted_motion_and_zero_is_immediate() {
    let root = std::env::temp_dir().join(format!("rc-manual-acceleration-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState {
        manual_acceleration: Some(WalkAcceleration {
            forward_m_per_s2: 0.1,
            lateral_m_per_s2: 0.05,
            yaw_rad_per_s2: 0.25,
        }),
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("control.sqlite"), state, None);
    let (mut owner, owner_thread) = session_with_claim(
        &core,
        &execution_claim(BootTime::after(Duration::from_secs(3)).unwrap()),
    );
    let (grant, generation) = acquire_manual(&mut owner);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let requested = BodyVelocity {
        forward_m_per_s: 0.3,
        lateral_m_per_s: -0.005,
        yaw_rad_per_s: 0.25,
    };
    let zero = BodyVelocity {
        forward_m_per_s: 0.0,
        lateral_m_per_s: 0.0,
        yaw_rad_per_s: 0.0,
    };
    for (number, velocity, expected) in [
        (2, requested, [0.002, -0.001, 0.005]),
        (3, zero, [0.0, 0.0, 0.0]),
        (4, requested, [0.002, -0.001, 0.005]),
    ] {
        assert_eq!(
            call(
                &mut owner,
                manual_motion(
                    grant,
                    number,
                    Command::WalkVelocity {
                        mode: MODES[0].into(),
                        velocity,
                    }
                )
            ),
            Outcome::Pending
        );
        let outcome = wait(|| {
            let result = query(&mut owner, OperationKind::Submit, number);
            (result != Outcome::Pending).then_some(result)
        });
        let Outcome::ManualMotionAdopted(first) = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(first.transaction.generation, generation);
        let adopted = first.commanded_velocity.unwrap();
        let actual = [
            adopted.forward_m_per_s,
            adopted.lateral_m_per_s,
            adopted.yaw_rad_per_s,
        ];
        assert!(
            actual
                .into_iter()
                .zip(expected)
                .all(|(value, target)| (value - target).abs() < 1e-12),
            "adopted manual command {actual:?}, expected {expected:?}"
        );
    }
    let closed = call(
        &mut owner,
        Request::Release {
            number: 1,
            target: ReleaseTarget::Grant(grant),
        },
    );
    assert!(
        matches!(closed, Outcome::Closed { handed_back: true, device_generation: Some(actual), .. }
        if actual == generation)
    );
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_locomotion_stays_on_one_writer_and_retires_only_confirmed_cycles() {
    let root = std::env::temp_dir().join(format!("rc-manual-locomotion-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState {
        sequential_policy: true,
        ..DeviceState::default()
    };
    let notice = Arc::new(BodyHandbackNotice::default());
    let (core, _) = open(
        &root.join("control.sqlite"),
        state.clone(),
        Some(Arc::clone(&notice)),
    );
    let (mut owner, owner_thread) = session(&core);
    let (mut reader, reader_thread) = session(&core);
    let multi = acquire_manual_request(
        90,
        vec![MODES[0].into(), MODES[2].into()],
        BootTime::after(Duration::from_millis(300)).unwrap(),
    );
    assert!(matches!(call(&mut owner, multi), Outcome::Denied(_)));
    assert_eq!(state.operations.lock().unwrap().generation, 0);
    let (grant, device_generation) = acquire_manual(&mut owner);
    let enable = manual_enable(grant, 1);
    let enabled = call(&mut owner, enable.clone());
    assert!(matches!(
        &enabled, Outcome::Submitted { transaction, axes }
        if transaction.generation == device_generation
            && axes.iter().all(|axis| axis.adoption == onboard_robot_control_sdk::Adoption::Adopted)
    ));
    assert_eq!(call(&mut owner, enable), enabled);
    assert_eq!(
        call(&mut owner, manual_enable(grant, 10)),
        Outcome::Denied("invalid discrete command for mode".into())
    );
    assert_eq!(state.operations.lock().unwrap().enables, 1);

    let walk = |speed| Command::WalkVelocity {
        mode: MODES[0].into(),
        velocity: BodyVelocity {
            forward_m_per_s: speed,
            lateral_m_per_s: -speed,
            yaw_rad_per_s: speed,
        },
    };
    let apply = |owner: &mut UnixStream, number, command| {
        call(owner, manual_motion(grant, number, command))
    };
    let read_submit = |reader: &mut UnixStream, number| {
        wait(|| {
            let outcome = query(reader, OperationKind::Submit, number);
            (outcome != Outcome::Pending).then_some(outcome)
        })
    };
    assert_eq!(apply(&mut owner, 2, walk(0.2)), Outcome::Pending);
    let first = read_submit(&mut reader, 2);
    assert!(matches!(&first, Outcome::ManualMotionAdopted(adopted)
        if adopted.transaction.generation == device_generation && adopted.commanded_velocity.unwrap().forward_m_per_s == 0.2));
    thread::sleep(Duration::from_millis(360));
    assert!(state.operations.lock().unwrap().retired >= 8);
    assert_eq!(apply(&mut owner, 3, walk(0.0)), Outcome::Pending);
    assert!(
        matches!(read_submit(&mut reader, 3), Outcome::ManualMotionAdopted(adopted)
        if adopted.transaction.generation == device_generation && adopted.commanded_velocity == Some(BodyVelocity {
            forward_m_per_s: 0.0, lateral_m_per_s: 0.0, yaw_rad_per_s: 0.0
        }))
    );
    assert_eq!(query(&mut reader, OperationKind::Submit, 2), first);
    let status = wait(|| {
        let status = call(&mut reader, Request::QueryLocomotion { number: 1 });
        matches!(&status, Outcome::ManualLocomotionStatus(view)
            if view.phase == onboard_robot_control_sdk::ManualLocomotionPhase::Supporting
                && view.last_adoption.as_ref().is_some_and(|adopted| adopted.number == 3))
        .then_some(status)
    });
    assert!(matches!(&status, Outcome::ManualLocomotionStatus(view)
        if view.mode == MODES[0] && view.grant == grant && view.device_generation == device_generation));

    assert!(matches!(
        apply(&mut owner, 4, manual_walk(MODES[2], 0.2)),
        Outcome::Denied(_)
    ));
    assert_eq!(apply(&mut owner, 5, walk(0.3)), Outcome::Pending);
    assert!(
        matches!(read_submit(&mut reader, 5), Outcome::ManualMotionAdopted(adopted)
        if adopted.transaction.generation == device_generation
            && adopted.commanded_velocity.unwrap().forward_m_per_s == 0.3)
    );

    drop(owner);
    owner_thread.join().unwrap().unwrap();
    let closed = wait(|| {
        let out = query(&mut reader, OperationKind::Acquire, 1);
        matches!(out, Outcome::Closed { .. }).then_some(out)
    });
    assert!(matches!(closed, Outcome::Closed {
        handed_back: true, device_generation: Some(generation), ..
    } if generation == device_generation));
    assert_eq!(state.operations.lock().unwrap().revokes, 1);
    assert_eq!(notice.generation(), None);
    drop(reader);
    reader_thread.join().unwrap().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn home_preparation_keeps_the_original_and_rejects_speed_updates() {
    use onboard_robot_control_sdk::ManualLocomotionPhase::{AwaitingMotion, Walking};

    let root = std::env::temp_dir().join(format!("rc-home-preparation-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState {
        prepare_walk_slots: 24,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("control.sqlite"), state.clone(), None);
    let (mut owner, owner_thread) = session(&core);
    let (grant, generation) = acquire_manual(&mut owner);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let update = |owner: &mut UnixStream, number, speed| {
        call(
            owner,
            manual_motion(grant, number, manual_walk(MODES[0], speed)),
        )
    };
    let receipt = |owner: &mut UnixStream, number| {
        wait(|| {
            let outcome = query(owner, OperationKind::Submit, number);
            (outcome != Outcome::Pending).then_some(outcome)
        })
    };
    assert_eq!(update(&mut owner, 2, 0.1), Outcome::Pending);
    let first = receipt(&mut owner, 2);
    assert!(matches!(&first, Outcome::ManualMotionAdopted(adopted)
        if adopted.number == 2 && adopted.transaction.generation == generation
            && adopted.commanded_velocity.is_some_and(|speed| speed.forward_m_per_s == 0.0)));
    assert!(
        matches!(call(&mut owner, Request::QueryLocomotion { number: 1 }),
        Outcome::ManualLocomotionStatus(status) if status.phase == AwaitingMotion)
    );
    for (number, speed) in [(3, 0.0), (4, 0.2)] {
        assert_eq!(update(&mut owner, number, speed), Outcome::Pending);
        assert_eq!(
            receipt(&mut owner, number),
            Outcome::Denied("walk velocity can change after home pose preparation".into(),)
        );
    }
    wait(|| {
        let status = call(&mut owner, Request::QueryLocomotion { number: 1 });
        matches!(&status, Outcome::ManualLocomotionStatus(view) if view.phase == Walking
            && view.last_adoption.as_ref().is_some_and(|adopted| adopted.number == 2
                && adopted.commanded_velocity.is_some_and(|speed| speed.forward_m_per_s == 0.1)))
        .then_some(status)
    });
    assert_eq!(query(&mut owner, OperationKind::Submit, 2), first);
    assert!(matches!(call(&mut owner, Request::Release {
        number: 1, target: ReleaseTarget::CancelLocomotion(grant),
    }), Outcome::Closed { handed_back: true, device_generation: Some(actual), .. } if actual == generation));
    assert_eq!(state.operations.lock().unwrap().revokes, 1);
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    core.drain().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn finite_walk_rejects_a_manual_home_preparation_policy() {
    let root = std::env::temp_dir().join(format!("rc-finite-home-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState {
        prepare_walk_slots: 24,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("control.sqlite"), state.clone(), None);
    let (mut owner, owner_thread) = session(&core);
    let Outcome::Granted { grant, .. } = call(
        &mut owner,
        Request::Acquire {
            number: 1,
            binding: "fixture".into(),
            mode: MODES[0].into(),
            resources: resources(),
            until: BootTime::after(Duration::from_secs(2)).unwrap(),
        },
    ) else {
        panic!("finite fixture requires an ordinary grant")
    };
    let slots = 4.try_into().unwrap();
    let velocity = BodyVelocity {
        forward_m_per_s: 0.1,
        lateral_m_per_s: 0.0,
        yaw_rad_per_s: 0.0,
    };
    for (number, command) in [
        (
            1,
            Command::Walk {
                sequence: 0,
                slots,
                velocity,
            },
        ),
        (
            2,
            Command::WalkPlan {
                sequence: 0,
                segments: vec![onboard_robot_control_sdk::WalkSegment { slots, velocity }],
            },
        ),
    ] {
        assert_eq!(
            call(&mut owner, manual_motion(grant, number, command)),
            Outcome::Denied("policy requires a manual locomotion grant".into())
        );
        assert_eq!(
            query(&mut owner, OperationKind::Submit, number),
            Outcome::Denied("policy requires a manual locomotion grant".into())
        );
    }
    assert!(state.operations.lock().unwrap().writes.is_empty());
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    core.drain().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn out_of_range_cancel_keeps_the_owning_writer_live() {
    let root = std::env::temp_dir().join(format!("rc-cancel-range-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState::default();
    let notice = Arc::new(BodyHandbackNotice::default());
    let (core, _) = open(
        &root.join("control.sqlite"),
        state.clone(),
        Some(Arc::clone(&notice)),
    );
    let (mut owner, owner_thread) = session(&core);
    let (grant, generation) = acquire_manual(&mut owner);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let update = |owner: &mut UnixStream, number, velocity| {
        assert_eq!(
            call(
                owner,
                manual_motion(grant, number, manual_walk(MODES[0], velocity))
            ),
            Outcome::Pending
        );
        let receipt = wait(|| {
            let receipt = query(owner, OperationKind::Submit, number);
            (receipt != Outcome::Pending).then_some(receipt)
        });
        assert!(matches!(&receipt, Outcome::ManualMotionAdopted(adoption)
            if adoption.transaction.generation == generation
                && adoption.commanded_velocity.unwrap().forward_m_per_s == velocity));
    };
    update(&mut owner, 2, 0.2);
    let cancel = |number, target| Request::Release {
        number,
        target: ReleaseTarget::CancelLocomotion(target),
    };
    assert_eq!(
        call(&mut owner, cancel(1, u64::MAX)),
        Outcome::Denied("cancel requires the original manual Skill grant".into())
    );
    update(&mut owner, 3, 0.3);
    assert_eq!(state.operations.lock().unwrap().revokes, 0);
    assert_eq!(notice.generation(), None);

    let request = cancel(2, grant);
    let closed = call(&mut owner, request.clone());
    assert!(matches!(&closed, Outcome::Closed {
        grant: actual_grant, device_generation: Some(actual_generation), handed_back: true, ..
    } if *actual_grant == grant && *actual_generation == generation));
    assert_eq!(query(&mut owner, OperationKind::Release, 2), closed);
    assert_eq!(query(&mut owner, OperationKind::Acquire, 1), closed);
    assert_eq!(notice.generation(), Some(generation));
    assert_eq!(call(&mut owner, request), closed);
    assert_eq!(state.operations.lock().unwrap().revokes, 1);
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_transition_runs_once_and_holds_the_selected_terminal_reference() {
    let root = std::env::temp_dir().join(format!("rc-manual-transition-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState {
        sequential_policy: true,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("control.sqlite"), state.clone(), None);
    let (mut owner, owner_thread) = session(&core);
    let (grant, generation) = acquire_manual_mode(
        &mut owner,
        MODES[1],
        BootTime::after(Duration::from_millis(300)).unwrap(),
    );
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let transition = || Command::SelectTransition {
        mode: MODES[1].into(),
    };
    let request = manual_motion(grant, 2, transition());
    assert_eq!(call(&mut owner, request.clone()), Outcome::Pending);
    let (mut waiter, wait_thread) = session(&core);
    let finished = call(
        &mut waiter,
        Request::Wait {
            operation: Operation {
                kind: OperationKind::Submit,
                number: 2,
            },
            condition: WaitCondition::TransitionFinished,
            until: BootTime::after(Duration::from_secs(2)).unwrap(),
        },
    );
    let Outcome::ManualTransitionFinished {
        terminal_transaction,
        ..
    } = &finished
    else {
        panic!("Expected the original transition end: {finished:?}");
    };
    assert_eq!(terminal_transaction.generation, generation);
    drop(waiter);
    wait_thread.join().unwrap().unwrap();
    assert_eq!(call(&mut owner, request), finished);
    assert_eq!(
        call(&mut owner, manual_motion(grant, 3, transition())),
        Outcome::Pending
    );
    wait(|| {
        let outcome = query(&mut owner, OperationKind::Submit, 3);
        matches!(&outcome, Outcome::Denied(_)).then_some(outcome)
    });
    assert!(matches!(
        call(
            &mut owner,
            manual_motion(grant, 4, manual_walk(MODES[1], 0.0))
        ),
        Outcome::Denied(_)
    ));
    wait(|| {
        let outcome = call(&mut owner, Request::QueryLocomotion { number: 1 });
        matches!(&outcome, Outcome::ManualLocomotionStatus(view)
            if view.phase == onboard_robot_control_sdk::ManualLocomotionPhase::Supporting
                && view.mode == MODES[1] && view.device_generation == generation
                && view.last_adoption.as_ref().is_some_and(|receipt| receipt.number == 2
                    && receipt.transaction.request > terminal_transaction.request))
        .then_some(outcome)
    });
    assert!(
        state
            .operations
            .lock()
            .unwrap()
            .writes
            .iter()
            .any(|(transaction, position)| {
                transaction.request.get() > terminal_transaction.request && *position == 0.25
            })
    );
    let terminal_position = state
        .operations
        .lock()
        .unwrap()
        .writes
        .iter()
        .find(|(transaction, _)| transaction.request.get() == terminal_transaction.request)
        .map(|(_, position)| *position)
        .expect("the original terminal transaction was written");
    assert_ne!(terminal_position, 0.25);
    assert!(matches!(call(&mut owner, Request::Release {
        number: 1, target: ReleaseTarget::CancelLocomotion(grant),
    }), Outcome::Closed { handed_back: true, device_generation: Some(actual), .. } if actual == generation));
    assert_eq!(query(&mut owner, OperationKind::Submit, 2), finished);
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_locomotion_fences_uncertain_enable_before_returning_its_original() {
    let root = std::env::temp_dir().join(format!("rc-manual-enable-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState::default();
    state.uncertain_enable.store(true, Ordering::Release);
    let (core, _) = open(&root.join("control.sqlite"), state.clone(), None);
    let (mut owner, owner_thread) = session(&core);
    let (grant, device_generation) = acquire_manual(&mut owner);
    let request = manual_enable(grant, 1);
    let original = call(&mut owner, request.clone());
    assert!(matches!(
        &original, Outcome::Submitted { transaction, axes }
        if transaction.generation == device_generation && axes.len() == 2
            && axes.iter().all(|axis| axis.adoption == onboard_robot_control_sdk::Adoption::Unknown)
    ));
    {
        let device = state.operations.lock().unwrap();
        assert_eq!((device.enables, device.revokes), (1, 1));
        assert!(!device.torque && device.writes.is_empty());
    }
    let closed = query(&mut owner, OperationKind::Acquire, 1);
    assert!(matches!(
        closed, Outcome::Closed { handed_back: true, device_generation: Some(generation), .. }
        if generation == device_generation
    ));
    assert_eq!(call(&mut owner, request), original);
    assert_eq!(query(&mut owner, OperationKind::Submit, 1), original);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 2)),
        Outcome::Denied(_)
    ));
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    assert_eq!(state.operations.lock().unwrap().enables, 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_renewal_extends_one_writer_and_expires_with_the_socket_open() {
    let root = std::env::temp_dir().join(format!("rc-manual-renew-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState::default();
    let (core, _) = open(&root.join("control.sqlite"), state.clone(), None);
    let original_end = BootTime::after(Duration::from_millis(800)).unwrap();
    let (mut owner, owner_thread) =
        session_with_claim(&core, &execution_claim(original_end.clone()));
    let (mut reader, reader_thread) = session(&core);
    let opening_end = BootTime::after(Duration::from_millis(150)).unwrap();
    let (grant, generation) = acquire_manual_mode(&mut owner, MODES[0], opening_end.clone());
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    thread::sleep(
        Duration::from_nanos(
            opening_end
                .ns
                .saturating_sub(onboard_robot_control_sdk::monotonic_ns()),
        ) + Duration::from_millis(10),
    );
    assert_eq!(
        call(
            &mut owner,
            manual_motion(grant, 2, manual_walk(MODES[0], 0.0))
        ),
        Outcome::Pending
    );
    let active = wait(|| {
        let outcome = call(&mut owner, Request::QueryLocomotion { number: 1 });
        matches!(&outcome, Outcome::ManualLocomotionStatus(status) if status.last_adoption.is_some())
            .then_some(outcome)
    });
    assert!(matches!(active, Outcome::ManualLocomotionStatus(status)
        if status.authorized_until == original_end && status.device_generation == generation));

    let renewed_end = BootTime::after(Duration::from_millis(1600)).unwrap();
    let claim = execution_claim(renewed_end.clone());
    let renew = Request::RenewManualLocomotion {
        grant,
        claim: claim.clone(),
    };
    assert!(matches!(
        call(&mut reader, renew.clone()),
        Outcome::Denied(_)
    ));
    let mut changed_claim = claim;
    changed_claim.modes.remove(MODES[1]);
    assert!(matches!(
        call(
            &mut owner,
            Request::RenewManualLocomotion {
                grant,
                claim: changed_claim
            }
        ),
        Outcome::Denied(_)
    ));
    let renewed = Outcome::ManualLocomotionRenewed {
        grant,
        authorized_until: renewed_end.clone(),
    };
    assert_eq!(call(&mut owner, renew.clone()), renewed);
    assert_eq!(call(&mut owner, renew), renewed);
    thread::sleep(
        Duration::from_nanos(
            original_end
                .ns
                .saturating_sub(onboard_robot_control_sdk::monotonic_ns()),
        ) + Duration::from_millis(60),
    );
    assert!(
        matches!(call(&mut owner, Request::QueryLocomotion { number: 1 }),
        Outcome::ManualLocomotionStatus(status)
            if status.authorized_until == renewed_end && status.device_generation == generation)
    );
    assert_eq!(
        call(
            &mut owner,
            manual_motion(grant, 3, manual_walk(MODES[0], 0.2))
        ),
        Outcome::Pending
    );

    let closed = wait(|| match query(&mut owner, OperationKind::Acquire, 1) {
        outcome @ Outcome::Closed { .. } => Some(outcome),
        _ => None,
    });
    assert!(
        matches!(closed, Outcome::Closed { handed_back: true, device_generation: Some(actual), .. }
        if actual == generation)
    );
    {
        let device = state.operations.lock().unwrap();
        assert!(device.last_write_ns > original_end.ns && device.last_write_ns < renewed_end.ns);
        assert_eq!(
            (device.generation, device.enables, device.revokes),
            (generation, 1, 1)
        );
    }
    let late = execution_claim(BootTime::after(Duration::from_secs(1)).unwrap());
    assert!(matches!(
        call(
            &mut owner,
            Request::RenewManualLocomotion { grant, claim: late }
        ),
        Outcome::Denied(_)
    ));
    assert_eq!(query(&mut reader, OperationKind::Acquire, 1), closed);
    drop(owner);
    drop(reader);
    owner_thread.join().unwrap().unwrap();
    reader_thread.join().unwrap().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_renewal_before_device_acceptance_preserves_the_original_slot() {
    use onboard_robot_control_sdk::monotonic_ns;

    let root = std::env::temp_dir().join(format!("rc-manual-admission-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for renewal_wins in [true, false] {
        let state = DeviceState {
            sequential_policy: true,
            admission_interleave: true,
            ..DeviceState::default()
        };
        let path = root.join(format!("{renewal_wins}.sqlite"));
        let (core, _) = open(&path, state.clone(), None);
        let initial = BootTime::after(Duration::from_millis(350)).unwrap();
        let (mut owner, owner_thread) =
            session_with_claim(&core, &execution_claim(initial.clone()));
        let (grant, generation) = acquire_manual(&mut owner);
        assert!(matches!(
            call(
                &mut owner,
                Request::Submit {
                    number: 1,
                    grant,
                    command: Command::HoldAndEnable,
                    until: initial.clone(),
                },
            ),
            Outcome::Submitted { .. }
        ));
        let motion = manual_motion(grant, 2, manual_walk(MODES[0], 0.2));
        assert_eq!(call(&mut owner, motion.clone()), Outcome::Pending);
        let receipt = wait(|| {
            let receipt = query(&mut owner, OperationKind::Submit, 2);
            (receipt != Outcome::Pending).then_some(receipt)
        });
        let Outcome::ManualMotionAdopted(first) = receipt else {
            panic!("{receipt:?}");
        };
        let (first_slot, first_end) = state.operations.lock().unwrap().admission_attempts[0];
        assert_eq!(first.transaction.generation, generation);
        assert_eq!(first.transaction.request, first_slot.request.get());

        // Derive the old authority from the live grid after the original
        // Submit is durable. Pause the same later transaction in both cases.
        let offset = 25;
        let original = Transaction {
            request: RequestNumber(first_slot.request.get() + u64::from(offset)),
            ..first_slot
        };
        let expected_end = first_end + PERIOD * offset;
        let old = BootTime::after(
            (expected_end - PERIOD / 2)
                .checked_duration_since(Instant::now())
                .expect("the selected slot must still be in the future"),
        )
        .unwrap();
        assert!(old.ns > initial.ns);
        state.pause_at(PauseAt::Admission(original));
        assert_eq!(
            call(
                &mut owner,
                Request::RenewManualLocomotion {
                    grant,
                    claim: execution_claim(old.clone()),
                },
            ),
            Outcome::ManualLocomotionRenewed {
                grant,
                authorized_until: old.clone(),
            }
        );
        state.wait_for_pause();
        let (paused, slot_end) = *state
            .operations
            .lock()
            .unwrap()
            .admission_attempts
            .last()
            .unwrap();
        assert_eq!((paused, slot_end), (original, expected_end));
        let now = Instant::now();
        let remaining = old
            .ns
            .checked_sub(monotonic_ns())
            .filter(|remaining| *remaining > 0)
            .expect("the provider must pause before the original authority expires");
        assert!(
            now + Duration::from_nanos(remaining) < slot_end,
            "the original authority must expire before the prepared slot ends"
        );
        let renewed = BootTime::after(Duration::from_secs(3)).unwrap();
        let refresh = Request::RenewManualLocomotion {
            grant,
            claim: execution_claim(renewed.clone()),
        };
        if renewal_wins {
            assert_eq!(
                call(&mut owner, refresh.clone()),
                Outcome::ManualLocomotionRenewed {
                    grant,
                    authorized_until: renewed
                }
            );
            while let Some(remaining) = old.ns.checked_sub(monotonic_ns()) {
                thread::sleep(Duration::from_nanos(remaining));
            }
        } else {
            // Expiry can fence while the provider is paused before acceptance.
            state.wait_for_revoke();
        }
        state.resume();
        if renewal_wins {
            wait(|| {
                let outcome = call(&mut owner, Request::QueryLocomotion { number: 1 });
                matches!(&outcome, Outcome::ManualLocomotionStatus(status)
                    if status.last_adoption.as_ref().is_some_and(|adoption|
                        adoption.number == first.number
                        && adoption.transaction.generation == original.generation.get()
                        && adoption.transaction.request >= original.request.get()
                        && adoption.adopted_at.ns > old.ns))
                .then_some(outcome)
            });
        } else {
            assert!(matches!(call(&mut owner, refresh), Outcome::Denied(_)));
        }
        let release = Request::Release {
            number: 90,
            target: ReleaseTarget::Grant(grant),
        };
        let closed = if renewal_wins {
            call(&mut owner, release.clone())
        } else {
            wait(|| {
                let receipt = query(&mut owner, OperationKind::Acquire, 1);
                matches!(&receipt, Outcome::Closed { .. }).then_some(receipt)
            })
        };
        assert!(matches!(
            &closed,
            Outcome::Closed { grant: actual_grant, handed_back: true, device_generation: Some(actual), .. }
            if *actual_grant == grant && *actual == generation
        ));
        assert_eq!(call(&mut owner, release), closed);
        assert_eq!(query(&mut owner, OperationKind::Acquire, 1), closed);
        {
            let device = state.operations.lock().unwrap();
            assert_eq!(device.generation, generation);
            assert_eq!((device.enables, device.revokes), (1, 1));
            assert_eq!(
                device
                    .admission_attempts
                    .iter()
                    .filter(|(tx, _)| *tx == original)
                    .count(),
                1
            );
            let mut checks = device
                .admission_checks
                .iter()
                .filter(|(tx, _, _)| *tx == original);
            let (_, checked_at, verdict) = checks
                .next()
                .expect("the original transaction must reach the guard");
            assert!(checks.next().is_none());
            assert!(*checked_at > old.ns);
            assert_eq!(
                *verdict,
                if renewal_wins {
                    Ok(())
                } else {
                    Err(io::ErrorKind::PermissionDenied)
                }
            );
            assert_eq!(
                device
                    .writes
                    .iter()
                    .filter(|(tx, _)| *tx == original)
                    .count(),
                usize::from(renewal_wins)
            );
            if !renewal_wins {
                assert!(
                    device
                        .writes
                        .iter()
                        .all(|(tx, _)| tx.request < original.request)
                );
            }
        }
        drop(owner);
        owner_thread.join().unwrap().unwrap();
        core.drain().unwrap();
        core.join_workers().unwrap();
        let db = rusqlite::Connection::open_with_flags(
            &path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let (request, encoded_outcome): (Vec<u8>, Vec<u8>) = db
            .query_row(
                "SELECT request,outcome FROM operations WHERE kind='submit' AND number='2'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(serde_json::from_slice::<Request>(&request).unwrap(), motion);
        let outcome = serde_json::from_slice::<Outcome>(&encoded_outcome).unwrap();
        let expected_reason = if renewal_wins {
            MotionEnd::Cancelled
        } else {
            MotionEnd::Protected
        };
        assert!(
            matches!(
                &outcome,
                Outcome::ManualMotionEnded { first_adoption: Some(adopted), reason, .. }
                    if adopted == &first && *reason == expected_reason
            ),
            "{outcome:?}"
        );
        if !renewal_wins {
            let raw: serde_json::Value = serde_json::from_slice(&encoded_outcome).unwrap();
            let failure = &raw["ManualMotionEnded"]["cycle_failure"];
            assert_eq!(failure["transaction"]["request"], original.request.get());
            assert_eq!(
                failure["transaction"]["generation"],
                original.generation.get()
            );
            assert_eq!(failure["stage"], "device submission");
            assert_eq!(failure["error_kind"], "PermissionDenied");
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_transition_wait_keeps_first_adoption_when_terminal_persistence_fails() {
    let root =
        std::env::temp_dir().join(format!("rc-manual-terminal-write-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let path = root.join("control.sqlite");
    let state = DeviceState::default();
    let (core, _) = open(&path, state.clone(), None);
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(
        "CREATE TRIGGER reject_transition_result BEFORE UPDATE OF outcome ON operations
         WHEN instr(CAST(NEW.outcome AS TEXT), 'ManualTransitionFinished') > 0
         BEGIN SELECT RAISE(ABORT, 'fixture transition terminal write failed'); END;",
    )
    .unwrap();
    let (mut owner, owner_thread) = session(&core);
    let (grant, generation) = acquire_manual_mode(
        &mut owner,
        MODES[1],
        BootTime::after(Duration::from_millis(300)).unwrap(),
    );
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let request = manual_motion(
        grant,
        2,
        Command::SelectTransition {
            mode: MODES[1].into(),
        },
    );
    assert_eq!(call(&mut owner, request.clone()), Outcome::Pending);
    let wait_on_transition = |reader: &mut UnixStream| {
        call(
            reader,
            Request::Wait {
                operation: Operation {
                    kind: OperationKind::Submit,
                    number: 2,
                },
                condition: WaitCondition::TransitionFinished,
                until: BootTime::after(Duration::from_secs(2)).unwrap(),
            },
        )
    };
    let (mut waiter, waiter_thread) = session(&core);
    let terminal = wait_on_transition(&mut waiter);
    assert!(matches!(
        &terminal,
        Outcome::ManualMotionUnconfirmed { grant: actual, first_adoption: Some(first) }
        if *actual == grant && first.number == 2 && first.transaction.generation == generation
    ));
    assert_eq!(query(&mut owner, OperationKind::Submit, 2), terminal);
    let writes = state.operations.lock().unwrap().writes.len();
    assert_eq!(call(&mut owner, request.clone()), terminal);
    assert_eq!(state.operations.lock().unwrap().writes.len(), writes);
    assert!(matches!(
        query(&mut owner, OperationKind::Acquire, 1),
        Outcome::Closed { handed_back: true, device_generation: Some(actual), .. }
        if actual == generation
    ));
    drop(waiter);
    waiter_thread.join().unwrap().unwrap();
    drop(owner);
    owner_thread.join().unwrap().unwrap();
    drop(db);
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);

    let (restarted, _) = open(&path, state.clone(), None);
    let (mut reader, reader_thread) = session(&restarted);
    assert_eq!(query(&mut reader, OperationKind::Submit, 2), terminal);
    assert_eq!(call(&mut reader, request), terminal);
    drop(reader);
    reader_thread.join().unwrap().unwrap();
    let (mut waiter, waiter_thread) = session(&restarted);
    assert_eq!(wait_on_transition(&mut waiter), terminal);
    assert_eq!(state.operations.lock().unwrap().writes.len(), writes);
    drop(waiter);
    waiter_thread.join().unwrap().unwrap();
    drop(restarted);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn initial_cycle_failure_is_saved_on_the_original_submit_before_handback() {
    check_initial_cycle_failure(false);
}

#[test]
fn rejected_manual_policy_candidate_keeps_its_reason_on_the_original_submit() {
    check_initial_cycle_failure(true);
}

fn check_initial_cycle_failure(reject_candidate: bool) {
    let root = std::env::temp_dir().join(format!(
        "rc-initial-cycle-{}-{reject_candidate}",
        std::process::id()
    ));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let path = root.join("control.sqlite");
    let state = DeviceState {
        reject_candidate,
        ..Default::default()
    };
    let (core, _) = open(&path, state.clone(), None);
    let (mut owner, worker) = session(&core);
    let (grant, generation) = acquire_manual(&mut owner);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { axes, .. }
            if axes.iter().all(|axis| axis.adoption == onboard_robot_control_sdk::Adoption::Adopted)
    ));
    state
        .fail_initial_cycle
        .store(!reject_candidate, Ordering::Release);
    state.pause_at(PauseAt::BeforeRevoke);
    let (mut reader, reader_thread) = session(&core);
    let submit = manual_motion(grant, 2, manual_walk(MODES[0], 0.1));
    assert_eq!(call(&mut owner, submit.clone()), Outcome::Pending);
    state.wait_for_pause();
    let ended = call(
        &mut reader,
        Request::Wait {
            operation: Operation {
                kind: OperationKind::Submit,
                number: 2,
            },
            condition: WaitCondition::Receipt,
            until: BootTime::after(Duration::from_millis(80)).unwrap(),
        },
    );
    let revokes = state.operations.lock().unwrap().revokes;
    state.resume();
    assert_eq!(revokes, 0);
    assert!(
        matches!(
            &ended,
            Outcome::ManualMotionEnded {
                first_adoption: None,
                reason: onboard_robot_control_sdk::MotionEnd::Protected,
                ..
            }
        ),
        "{ended:?}"
    );
    drop(reader);
    reader_thread.join().unwrap().unwrap();
    let acquired = wait(|| {
        let outcome = query(&mut owner, OperationKind::Acquire, 1);
        matches!(outcome, Outcome::Closed { .. }).then_some(outcome)
    });
    assert!(matches!(
        &acquired,
        Outcome::Closed { handed_back: true, device_generation: Some(actual), .. }
            if *actual == generation
    ));
    assert_eq!(call(&mut owner, submit), ended);
    drop(owner);
    worker.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);

    let db = rusqlite::Connection::open(&path).unwrap();
    let bytes: Vec<u8> = db
        .query_row(
            "SELECT outcome FROM operations WHERE kind='submit' AND number='2'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(serde_json::from_slice::<Outcome>(&bytes).unwrap(), ended);
    let raw: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let failure = &raw["ManualMotionEnded"]["cycle_failure"];
    assert_eq!(failure["grant"], grant);
    assert_eq!(failure["slot"], 0);
    assert_eq!(failure["transaction"]["generation"], generation);
    if reject_candidate {
        assert_eq!(failure["stage"], "policy evaluation");
        assert_eq!(failure["error_kind"], "InvalidInput");
        let frame = &failure["slot_body_observation"];
        assert_eq!(frame["elapsed_ns"], 0);
        assert_eq!(
            frame["angular_velocity_rad_s"],
            serde_json::json!([0.0, 0.0, 0.0])
        );
        assert!(frame["last_observed"]["ns"].as_u64().is_some());
        assert_eq!(
            failure["reason"],
            "policy candidate position is outside the bound joint range"
        );
    } else {
        assert_eq!(failure["stage"], "feedback read");
        assert_eq!(failure["error_kind"], "Other");
        assert!(failure["reason"].is_null());
    }
    assert!(failure["observed_at"]["ns"].as_u64().is_some());
    drop(db);

    let (core, _) = open(&path, state.clone(), None);
    let (mut reader, worker) = session(&core);
    assert_eq!(query(&mut reader, OperationKind::Submit, 2), ended);
    assert_eq!(query(&mut reader, OperationKind::Acquire, 1), acquired);
    drop(reader);
    worker.join().unwrap().unwrap();
    drop(core);
    let device = state.operations.lock().unwrap();
    assert_eq!((device.enables, device.revokes), (1, 1));
    assert!(device.writes.is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn manual_release_resolves_a_waiting_original_before_it_reaches_the_device() {
    let root = std::env::temp_dir().join(format!("rc-manual-pending-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for pause in [PauseAt::Read, PauseAt::Adopted] {
        let state = DeviceState::default();
        let notice = Arc::new(BodyHandbackNotice::default());
        let (core, _) = open(
            &root.join(format!("{pause:?}.sqlite")),
            state.clone(),
            Some(Arc::clone(&notice)),
        );
        let (mut owner, owner_thread) = session(&core);
        let (mut releaser, release_thread) = session(&core);
        let (mut waiter, wait_thread) = session(&core);
        let (grant, generation) = acquire_manual(&mut owner);
        assert!(matches!(
            call(&mut owner, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        assert_eq!(
            call(
                &mut owner,
                manual_motion(grant, 2, manual_walk(MODES[0], 0.0))
            ),
            Outcome::Pending
        );
        wait(|| match query(&mut owner, OperationKind::Submit, 2) {
            outcome @ Outcome::ManualMotionAdopted(_) => Some(outcome),
            _ => None,
        });
        state.pause_at(pause);
        state.wait_for_pause();
        let writes = state.operations.lock().unwrap().writes.len();
        assert_eq!(
            call(
                &mut owner,
                manual_motion(grant, 3, manual_walk(MODES[0], 0.2))
            ),
            Outcome::Pending
        );
        let waiting = thread::spawn(move || {
            call(
                &mut waiter,
                Request::Wait {
                    operation: Operation {
                        kind: OperationKind::Submit,
                        number: 3,
                    },
                    condition: WaitCondition::Receipt,
                    until: BootTime::after(Duration::from_secs(2)).unwrap(),
                },
            )
        });
        let releasing = thread::spawn(move || {
            call(
                &mut releaser,
                Request::Release {
                    number: 1,
                    target: ReleaseTarget::CancelLocomotion(grant),
                },
            )
        });
        state.wait_for_revoke();
        state.resume();
        assert!(
            matches!(releasing.join().unwrap(), Outcome::Closed { handed_back: true, device_generation: Some(actual), .. }
            if actual == generation)
        );
        let cancelled = Outcome::Denied("manual motion closed before dispatch".into());
        assert_eq!(waiting.join().unwrap(), cancelled);
        assert_eq!(query(&mut owner, OperationKind::Submit, 3), cancelled);
        assert_eq!(notice.generation(), Some(generation));
        assert!(matches!(
            call(
                &mut owner,
                manual_motion(grant, 4, manual_walk(MODES[0], 0.2))
            ),
            Outcome::Denied(_)
        ));
        assert!(matches!(
            query(&mut owner, OperationKind::Acquire, 1),
            Outcome::Closed {
                handed_back: true,
                ..
            }
        ));
        assert_eq!(state.operations.lock().unwrap().writes.len(), writes);
        drop(owner);
        owner_thread.join().unwrap().unwrap();
        release_thread.join().unwrap().unwrap();
        wait_thread.join().unwrap().unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn management_reads_the_bound_body_port_and_drains_after_withdrawal() {
    let root = std::env::temp_dir().join(format!("rc-body-status-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let uid = root.metadata().unwrap().uid();
    let state = DeviceState::default();
    let (core, body) = open(&root.join("control.sqlite"), state.clone(), None);
    let manage = |request| {
        let (client, server) = UnixStream::pair().unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        client
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        thread::scope(|scope| {
            let worker = scope.spawn(|| core.serve_management(server, uid, |_| unreachable!()));
            let report = Client::from(client).manage(request).unwrap();
            worker.join().unwrap().unwrap();
            report
        })
    };
    let available = || manage(Management::Status).body_feedback_available;
    assert_eq!(available(), Some(false));
    let stale = Instant::now() - Duration::from_secs(1);
    let mut sample = BodyObservation {
        first_observed: stale,
        last_observed: stale,
        angular_velocity_rad_per_s: [0.0; 3],
        projected_gravity: [0.0, 0.0, -1.0],
        orientation_wxyz: None,
    };
    body.publish(Some(sample)).unwrap();
    assert_eq!(available(), Some(false));
    sample.last_observed = Instant::now();
    sample.first_observed = sample.last_observed;
    body.publish(Some(sample)).unwrap();
    assert_eq!(available(), Some(true));
    thread::scope(|scope| {
        let (stop, running) = std::sync::mpsc::channel::<()>();
        let port = Arc::clone(&body);
        scope.spawn(move || {
            let end = Instant::now() + Duration::from_millis(250);
            while Instant::now() < end
                && matches!(
                    running.try_recv(),
                    Err(std::sync::mpsc::TryRecvError::Empty)
                )
            {
                let now = Instant::now();
                if now > sample.last_observed {
                    sample.first_observed = now;
                    sample.last_observed = now;
                    port.publish(Some(sample)).unwrap();
                }
            }
        });
        for _ in 0..32 {
            assert!(available().is_some());
        }
        drop(stop);
    });
    body.publish(None).unwrap();
    assert_eq!(available(), Some(false));
    let drained = manage(Management::Drain);
    assert_eq!(drained.state, ManagedState::Drained);
    assert_eq!(drained.body_feedback_available, None);
    assert!(state.operations.lock().unwrap().writes.is_empty());
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn observation_reports_the_bound_body_sample_and_clears_it_on_loss() {
    let root = std::env::temp_dir().join(format!("rc-body-observation-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState::default();
    let (core, body) = open(&root.join("control.sqlite"), state.clone(), None);
    let binding = core.observation_binding();
    let permit = ObservationPermit {
        uid: root.metadata().unwrap().uid(),
        binding: binding.to_owned(),
        feedback: false,
        body_feedback: true,
        receipts: false,
        standby_feedback: false,
        active: Mutex::new(true),
        capacity: 8.try_into().unwrap(),
        check_period: Duration::from_millis(2),
    };
    let (client, server) = UnixStream::pair().unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    thread::scope(|scope| {
        let worker = scope.spawn(|| core.serve_observations(server, &permit));
        let mut client = Client::from(client);
        let Observation::Started { next_sequence, .. } = client.next_observation().unwrap() else {
            panic!("Expected the observation stream header");
        };
        let mut sequence = next_sequence;
        let mut next_sample = || {
            let Observation::BodyFeedback {
                sequence: observed,
                binding: target,
                sample,
            } = client.next_observation().unwrap()
            else {
                panic!("Expected a body feedback frame");
            };
            assert_eq!(target, binding);
            assert_eq!(observed, sequence);
            sequence += 1;
            sample
        };
        assert!(next_sample().is_none());
        for withdraw in [false, true] {
            let last = Instant::now();
            body.publish(Some(BodyObservation {
                first_observed: last - Duration::from_millis(3),
                last_observed: last,
                angular_velocity_rad_per_s: [0.2, -0.3, 0.4],
                projected_gravity: [0.0, 0.6, -0.8],
                orientation_wxyz: Some([0.8, 0.6, 0.0, 0.0]),
            }))
            .unwrap();
            let sample = next_sample().expect("Fresh body feedback");
            assert_eq!(
                sample.last_observed_at.ns - sample.first_observed_at.ns,
                3_000_000
            );
            assert_eq!(
                sample.valid_until.ns - sample.first_observed_at.ns,
                80_000_000
            );
            assert_eq!(sample.valid_until.boot, sample.first_observed_at.boot);
            assert_eq!(sample.angular_velocity_rad_per_s, [0.2, -0.3, 0.4]);
            assert_eq!(sample.projected_gravity, [0.0, 0.6, -0.8]);
            assert_eq!(sample.orientation_wxyz, Some([0.8, 0.6, 0.0, 0.0]));
            if withdraw {
                body.publish(None).unwrap();
            }
            assert!(next_sample().is_none());
        }
        drop(client);
        worker.join().unwrap().unwrap();
    });
    assert!(state.operations.lock().unwrap().writes.is_empty());
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn failed_stop_feedback_is_saved_on_each_original_release() {
    let root = std::env::temp_dir().join(format!("rc-stop-feedback-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let path = root.join("control.sqlite");
    let state = DeviceState::default();
    let notice = Arc::new(BodyHandbackNotice::default());
    let (core, _) = open(&path, state.clone(), Some(Arc::clone(&notice)));
    let (mut owner, worker) = session(&core);
    let (grant, generation) = acquire_manual(&mut owner);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));

    let cases: [(StopFeedbackOverride, &str); 4] = [
        (
            |batch| {
                batch.samples[0].1.as_mut().unwrap().velocity_rad_per_s = Some(1.0);
                batch.samples[1].1.as_mut().unwrap().position_rad = Some(-1.25);
            },
            "Body stop feedback for joint-2: position -1.25 rad is outside binding [-1, 1] rad",
        ),
        (
            |batch| {
                let sample = batch.samples[0].1.as_mut().unwrap();
                sample.alarm = true;
                sample.position_rad = Some(1.25);
            },
            "Body stop feedback for joint-1: joint alarm is active",
        ),
        (
            |batch| {
                let old = batch.started_at - Duration::from_secs(1);
                batch.started_at = old;
                batch.finished_at = old;
                for (_, feedback) in &mut batch.samples {
                    let sample = feedback.as_mut().unwrap();
                    sample.first_observed_at = old;
                    sample.last_observed_at = old;
                    sample.torque_enabled = true;
                }
            },
            "Body stop feedback for joint-1: observation exceeds the configured feedback age",
        ),
        (
            |batch| {
                batch.samples[1].1.as_mut().unwrap().torque_enabled = true;
            },
            "Body stop feedback for joint-2: torque is still enabled",
        ),
    ];
    let mut originals = Vec::new();
    for (number, (override_feedback, evidence)) in (2..).zip(cases) {
        *state.stop_feedback.lock().unwrap() = Some(override_feedback);
        let request = Request::Release {
            number,
            target: if number == 2 {
                ReleaseTarget::Grant(grant)
            } else {
                ReleaseTarget::CancelLocomotion(grant)
            },
        };
        let outcome = call(&mut owner, request.clone());
        assert_eq!(
            outcome,
            Outcome::Closed {
                grant,
                device_generation: Some(generation),
                handed_back: false,
                world_reset_verified: false,
                evidence: evidence.into(),
            }
        );
        assert_eq!(query(&mut owner, OperationKind::Release, number), outcome);
        assert_eq!(call(&mut owner, request), outcome);
        assert_eq!(notice.generation(), None);
        originals.push((number, outcome));
    }
    *state.stop_feedback.lock().unwrap() = None;
    let recovered = call(
        &mut owner,
        Request::Release {
            number: 6,
            target: ReleaseTarget::CancelLocomotion(grant),
        },
    );
    assert!(matches!(&recovered, Outcome::Closed {
        grant: actual_grant, device_generation: Some(actual_generation), handed_back: true, ..
    } if *actual_grant == grant && *actual_generation == generation));
    assert_eq!(notice.generation(), Some(generation));
    assert_eq!(query(&mut owner, OperationKind::Acquire, 1), recovered);
    originals.push((6, recovered.clone()));
    drop(owner);
    worker.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);

    let (core, _) = open(&path, state.clone(), None);
    let (mut reader, worker) = session(&core);
    for (number, outcome) in originals {
        assert_eq!(query(&mut reader, OperationKind::Release, number), outcome);
    }
    assert_eq!(query(&mut reader, OperationKind::Acquire, 1), recovered);
    drop(reader);
    worker.join().unwrap().unwrap();
    drop(core);
    let device = state.operations.lock().unwrap();
    assert_eq!(
        (device.generation, device.enables, device.revokes),
        (1, 1, 1)
    );
    assert!(device.writes.is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn simulation_cancel_uses_verified_reset_after_an_ordinary_release() {
    let root = std::env::temp_dir().join(format!("rc-simulation-reset-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for (file, prior_stopped) in [("moving.sqlite", false), ("stopped.sqlite", true)] {
        let path = root.join(file);
        let state = DeviceState::default();
        let open = || open_fixture(&path, state.clone(), None, Some(DeviceState::reset_cancel)).0;
        let core = open();
        let (mut owner, owner_worker) = session(&core);
        let (grant, generation) = acquire_manual_mode(
            &mut owner,
            MODES[0],
            BootTime::after(Duration::from_secs(3)).unwrap(),
        );
        assert!(matches!(
            call(&mut owner, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        state
            .moving_after_stop
            .store(!prior_stopped, Ordering::Release);
        let ordinary = call(
            &mut owner,
            Request::Release {
                number: 2,
                target: ReleaseTarget::Grant(grant),
            },
        );
        assert!(
            matches!(&ordinary, Outcome::Closed { handed_back, .. } if *handed_back == prior_stopped)
        );
        let cancel = |number| Request::Release {
            number,
            target: ReleaseTarget::CancelLocomotion(grant),
        };
        drop(owner);
        owner_worker.join().unwrap().unwrap();
        let mut expired = execution_claim(BootTime::after(Duration::from_secs(1)).unwrap());
        expired.until.ns = onboard_robot_control_sdk::monotonic_ns().saturating_sub(1);
        let (mut expired_peer, expired_worker) = session_with_claim(&core, &expired);
        assert!(matches!(
            call(&mut expired_peer, cancel(3)),
            Outcome::Denied(_)
        ));
        drop(expired_peer);
        expired_worker.join().unwrap().unwrap();
        assert_eq!(state.operations.lock().unwrap().resets, 0);

        state.pause_at(PauseAt::Reset);
        let (mut cancelling, cancel_worker) = session(&core);
        RequestFrame::encode(&cancel(4))
            .unwrap()
            .write_to(&mut cancelling)
            .unwrap();
        state.wait_for_pause();
        let (mut reader, reader_worker) = session(&core);
        assert_eq!(
            query(&mut reader, OperationKind::Release, 4),
            Outcome::Pending
        );
        assert_eq!(call(&mut reader, cancel(4)), Outcome::Pending);
        assert_eq!(query(&mut reader, OperationKind::Release, 2), ordinary);
        assert!(matches!(
            call(
                &mut reader,
                acquire_manual_request(
                    8,
                    vec![MODES[0].into()],
                    BootTime::after(Duration::from_millis(100)).unwrap()
                )
            ),
            Outcome::Denied(_)
        ));
        let db = rusqlite::Connection::open(&path).unwrap();
        let (release_row, outcome): (i64, Vec<u8>) = db
            .query_row(
                "SELECT id,outcome FROM operations WHERE kind='release' AND number='4'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Outcome>(&outcome).unwrap(),
            Outcome::Pending
        );
        db.execute_batch(
            "CREATE TRIGGER reject_reset_receipt BEFORE UPDATE OF outcome ON operations
             WHEN NEW.kind = 'release' AND NEW.number = '4'
             BEGIN SELECT RAISE(ABORT, 'fixture reset ledger write failed'); END;",
        )
        .unwrap();
        let reads = state.stop_reads.load(Ordering::Acquire);
        state.resume();
        assert_eq!(read_outcome(&mut cancelling).unwrap(), Outcome::Pending);
        assert_eq!(
            query(&mut reader, OperationKind::Release, 4),
            Outcome::Pending
        );
        assert_eq!(state.operations.lock().unwrap().resets, 1);
        db.execute_batch("DROP TRIGGER reject_reset_receipt;")
            .unwrap();
        let finished = wait(|| {
            let result = query(&mut reader, OperationKind::Release, 4);
            (result != Outcome::Pending).then_some(result)
        });
        assert_eq!(
            db.query_row(
                "SELECT id FROM operations WHERE kind='release' AND number='4'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap(),
            release_row,
        );
        drop(db);
        assert!(
            matches!(&finished, Outcome::Closed { handed_back: true, world_reset_verified: true, device_generation: Some(device), evidence, .. }
            if *device == generation && evidence.contains("initial pose verified"))
        );
        assert_eq!(query(&mut reader, OperationKind::Release, 2), ordinary);
        assert_eq!(call(&mut reader, cancel(4)), finished);
        assert_eq!(call(&mut reader, cancel(5)), finished);
        assert_eq!(state.stop_reads.load(Ordering::Acquire), reads);
        assert_eq!(state.operations.lock().unwrap().resets, 1);
        assert_eq!(state.operations.lock().unwrap().revokes, 1);

        state.moving_after_stop.store(false, Ordering::Release);
        let next = call(
            &mut reader,
            acquire_manual_request(
                9,
                vec![MODES[0].into()],
                BootTime::after(Duration::from_millis(200)).unwrap(),
            ),
        );
        assert!(
            matches!(next, Outcome::ManualLocomotionGranted { device_generation, .. } if device_generation > generation)
        );
        assert!(matches!(call(&mut reader, cancel(6)), Outcome::Denied(_)));
        assert_eq!(state.operations.lock().unwrap().resets, 1);
        drop(reader);
        reader_worker.join().unwrap().unwrap();
        drop(cancelling);
        cancel_worker.join().unwrap().unwrap();
        wait_for_drain(&core);
        core.join_workers().unwrap();
        drop(core);

        let core = open();
        let (mut reader, worker) = session(&core);
        assert_eq!(query(&mut reader, OperationKind::Release, 2), ordinary);
        assert_eq!(call(&mut reader, cancel(4)), finished);
        assert!(matches!(call(&mut reader, cancel(7)), Outcome::Denied(_)));
        drop(reader);
        worker.join().unwrap().unwrap();
        assert_eq!(state.operations.lock().unwrap().resets, 1);
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn interrupted_submit_preserves_the_first_scheduler_close_and_device_original() {
    let root = std::env::temp_dir().join(format!("rc-interrupted-close-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for (reason, offset) in [
        (MotionEnd::Cancelled, 5),
        (MotionEnd::Protected, 5),
        (MotionEnd::Protected, 0),
    ] {
        let slot = (1 << 63) + offset;
        let path = root.join(format!("{reason:?}-{offset}.sqlite"));
        let state = DeviceState {
            uncertain_slot: Some(slot),
            ..Default::default()
        };
        state.pause_at(PauseAt::InFlight);
        let (core, _) = open_fixture(&path, state.clone(), None, Some(DeviceState::reset_cancel));
        let (mut owner, owner_thread) = session(&core);
        let until = BootTime::after(Duration::from_secs(3)).unwrap();
        let (grant, generation) = acquire_manual_mode(&mut owner, MODES[2], until.clone());
        assert!(matches!(
            call(&mut owner, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        let motion = manual_motion(grant, 2, manual_walk(MODES[2], 0.1));
        let mut earliest_close = onboard_robot_control_sdk::monotonic_ns();
        assert_eq!(call(&mut owner, motion.clone()), Outcome::Pending);
        let first = (offset > 0).then(|| {
            wait(|| match query(&mut owner, OperationKind::Submit, 2) {
                Outcome::ManualMotionAdopted(first) if first.number == 2 => Some(first),
                _ => None,
            })
        });
        state.wait_for_pause();
        let mut revoked_by = None;
        if reason == MotionEnd::Cancelled {
            let (mut releaser, worker) = session(&core);
            let release = Request::Release {
                number: 4,
                target: ReleaseTarget::CancelLocomotion(grant),
            };
            earliest_close = onboard_robot_control_sdk::monotonic_ns();
            let cancel = thread::spawn(move || call(&mut releaser, release));
            state.wait_for_revoke();
            revoked_by = Some(onboard_robot_control_sdk::monotonic_ns());
            state.resume();
            let closed = cancel.join().unwrap();
            assert!(
                matches!(closed, Outcome::Closed { handed_back: true, device_generation: Some(g), .. } if g == generation)
            );
            assert_eq!(query(&mut owner, OperationKind::Release, 4), closed);
            worker.join().unwrap().unwrap();
        } else {
            state.resume();
        }
        let saved = wait(|| {
            let out = query(&mut owner, OperationKind::Submit, 2);
            matches!(out, Outcome::ManualMotionInterrupted { .. }).then_some(out)
        });
        let Outcome::ManualMotionInterrupted {
            first_adoption,
            transaction,
            closure: Some(close),
            axes,
            ..
        } = &saved
        else {
            panic!("missing original closure: {saved:?}");
        };
        assert_eq!(first_adoption, &first);
        assert_eq!(
            (transaction.generation, transaction.request),
            (generation, slot)
        );
        assert_eq!(
            (close.grant, close.reason, &close.stopped_at.boot),
            (grant, reason, &until.boot)
        );
        let latest_close = revoked_by.unwrap_or_else(onboard_robot_control_sdk::monotonic_ns);
        assert!(
            (earliest_close..=latest_close).contains(&close.stopped_at.ns),
            "{reason:?} slot {offset} closed at {}, expected {earliest_close}..={latest_close}",
            close.stopped_at.ns
        );
        let error = if reason == MotionEnd::Cancelled {
            io::ErrorKind::Interrupted
        } else {
            io::ErrorKind::TimedOut
        };
        assert_eq!(axes.len(), 2);
        assert!(axes.iter().all(|axis| axis.transmission
            == onboard_robot_control_sdk::Transmission::PartialOrUnknown
            && axis.adoption == onboard_robot_control_sdk::Adoption::Unknown
            && axis.evidence == io::Error::from(error).to_string()));
        assert_eq!(query(&mut owner, OperationKind::Submit, 2), saved);
        assert_eq!(call(&mut owner, motion.clone()), saved);
        drop(owner);
        owner_thread.join().unwrap().unwrap();
        wait_for_drain(&core);
        core.join_workers().unwrap();
        drop(core);
        let db = rusqlite::Connection::open(&path).unwrap();
        let (request, outcome): (Vec<u8>, Vec<u8>) = db
            .query_row(
                "SELECT request,outcome FROM operations WHERE kind='submit' AND number='2'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(serde_json::from_slice::<Request>(&request).unwrap(), motion);
        assert_eq!(serde_json::from_slice::<Outcome>(&outcome).unwrap(), saved);
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn active_simulation_cancel_fences_without_sampling_and_preserves_reset_failure() {
    let root =
        std::env::temp_dir().join(format!("rc-active-simulation-reset-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState::default();
    let (core, _) = open_fixture(
        &root.join("control.sqlite"),
        state.clone(),
        None,
        Some(DeviceState::reset_cancel),
    );
    let (mut owner, owner_worker) = session(&core);
    let (grant, generation) = acquire_manual_mode(
        &mut owner,
        MODES[0],
        BootTime::after(Duration::from_secs(3)).unwrap(),
    );
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    state.moving_after_stop.store(true, Ordering::Release);
    state.fail_reset.store(true, Ordering::Release);
    let cancel = |number| Request::Release {
        number,
        target: ReleaseTarget::CancelLocomotion(grant),
    };
    let failed = call(&mut owner, cancel(4));
    assert!(
        matches!(&failed, Outcome::Closed { handed_back: false, evidence, .. }
        if evidence.contains("fixture stand reset failed"))
    );
    assert_eq!(core.managed_state(), ManagedState::NeedsSettlement);
    assert_eq!(state.stop_reads.load(Ordering::Acquire), 0);
    assert_eq!(state.operations.lock().unwrap().resets, 0);
    assert_eq!(state.operations.lock().unwrap().revokes, 1);
    assert!(matches!(
        call(
            &mut owner,
            manual_motion(grant, 2, manual_walk(MODES[0], 0.1))
        ),
        Outcome::Denied(_)
    ));
    state.fail_reset.store(false, Ordering::Release);
    assert_eq!(call(&mut owner, cancel(4)), failed);
    let recovered = call(&mut owner, cancel(5));
    assert!(
        matches!(&recovered, Outcome::Closed { handed_back: true, device_generation: Some(value), .. } if *value == generation)
    );
    assert_eq!(query(&mut owner, OperationKind::Release, 4), failed);
    assert_eq!(state.stop_reads.load(Ordering::Acquire), 0);
    let operations = state.operations.lock().unwrap();
    assert_eq!((operations.revokes, operations.resets), (1, 1));
    assert!(operations.writes.is_empty());
    drop(operations);
    drop(owner);
    owner_worker.join().unwrap().unwrap();
    wait_for_drain(&core);
    core.join_workers().unwrap();
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn an_unverified_reset_of_a_released_simulation_can_be_recovered_or_drained() {
    let root = std::env::temp_dir().join(format!("rc-unverified-reset-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for (file, released, recover) in [
        ("recover.sqlite", true, true),
        ("drain.sqlite", true, false),
        ("active.sqlite", false, true),
        ("active-drain.sqlite", false, false),
    ] {
        let path = root.join(file);
        let state = DeviceState::default();
        let open = || open_fixture(&path, state.clone(), None, Some(DeviceState::reset_cancel)).0;
        let core = open();
        let (mut owner, worker) = session(&core);
        let (grant, generation) = acquire_manual_mode(
            &mut owner,
            MODES[0],
            BootTime::after(Duration::from_secs(3)).unwrap(),
        );
        assert!(matches!(
            call(&mut owner, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        let release = Request::Release {
            number: 2,
            target: ReleaseTarget::Grant(grant),
        };
        let ordinary = released.then(|| call(&mut owner, release.clone()));
        let cancel = |number| Request::Release {
            number,
            target: ReleaseTarget::CancelLocomotion(grant),
        };
        state.fail_reset.store(true, Ordering::Release);
        let failed = call(&mut owner, cancel(4));
        assert!(matches!(&failed, Outcome::Closed {
            handed_back: false, device_generation: Some(value), ..
        } if *value == generation));
        let ordinary = ordinary.or_else(|| recover.then(|| call(&mut owner, release)));
        if let Some(ordinary) = &ordinary {
            assert!(matches!(
                ordinary,
                Outcome::Closed {
                    handed_back: true,
                    ..
                }
            ));
        }
        assert_eq!(core.managed_state(), ManagedState::NeedsSettlement);
        assert!(matches!(
            call(
                &mut owner,
                acquire_manual_request(
                    8,
                    vec![MODES[0].into()],
                    BootTime::after(Duration::from_secs(1)).unwrap()
                )
            ),
            Outcome::Denied(_)
        ));
        state.fail_reset.store(false, Ordering::Release);
        assert_eq!(call(&mut owner, cancel(4)), failed);
        assert_eq!(state.operations.lock().unwrap().resets, 0);
        if recover {
            assert!(matches!(call(&mut owner, cancel(5)), Outcome::Closed {
                handed_back: true, device_generation: Some(value), ..
            } if value == generation));
            assert_eq!(state.operations.lock().unwrap().resets, 1);
        }
        if let Some(ordinary) = &ordinary {
            assert_eq!(&query(&mut owner, OperationKind::Release, 2), ordinary);
        }
        state.fail_stop_read.store(!recover, Ordering::Release);
        let stop_reads = state.stop_reads.load(Ordering::Acquire);
        drop(owner);
        worker.join().unwrap().unwrap();
        wait_for_drain(&core);
        if !recover {
            assert_eq!(state.stop_reads.load(Ordering::Acquire), stop_reads);
        }
        core.join_workers().unwrap();
        drop(core);

        let core = open();
        let (mut reader, worker) = session(&core);
        assert_eq!(call(&mut reader, cancel(4)), failed);
        if let Some(ordinary) = ordinary {
            assert_eq!(query(&mut reader, OperationKind::Release, 2), ordinary);
        }
        drop(reader);
        worker.join().unwrap().unwrap();
        if !recover && !released {
            assert_eq!(core.managed_state(), ManagedState::NeedsSettlement);
            assert_eq!(core.drain().unwrap(), ManagedState::Drained);
            assert_eq!(state.stop_reads.load(Ordering::Acquire), stop_reads);
            core.join_workers().unwrap();
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn expired_simulation_cancel_keeps_the_original_fence_and_cannot_reset_a_retired_run() {
    let root = std::env::temp_dir().join(format!(
        "rc-expiring-simulation-reset-{}",
        std::process::id()
    ));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for (file, original_expires) in [("cancel-cutoff.sqlite", false), ("run-cutoff.sqlite", true)] {
        let state = DeviceState::default();
        let (core, _) = open_fixture(
            &root.join(file),
            state.clone(),
            None,
            Some(DeviceState::reset_cancel),
        );
        let lifetime = if original_expires {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(3)
        };
        let authority_end = BootTime::after(lifetime).unwrap();
        let (mut owner, owner_worker) =
            session_with_claim(&core, &execution_claim(authority_end.clone()));
        let (grant, generation) = acquire_manual_mode(
            &mut owner,
            MODES[0],
            BootTime::after(Duration::from_millis(150)).unwrap(),
        );
        assert!(matches!(
            call(&mut owner, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        let request = Request::Release {
            number: 4,
            target: ReleaseTarget::CancelLocomotion(grant),
        };
        if original_expires {
            let (mut reader, worker) = session(&core);
            let natural = wait(|| {
                let actual = query(&mut reader, OperationKind::Acquire, 1);
                matches!(
                    &actual,
                    Outcome::Closed {
                        handed_back: true,
                        ..
                    }
                )
                .then_some(actual)
            });
            assert!(
                matches!(&natural, Outcome::Closed { device_generation: Some(value), .. } if *value == generation)
            );
            while onboard_robot_control_sdk::monotonic_ns() < authority_end.ns {
                thread::sleep(Duration::from_millis(1));
            }
            let expired = call(&mut reader, request);
            assert!(
                matches!(&expired, Outcome::Denied(reason)
                if reason.contains("original simulation authorization expired")),
                "{expired:?}"
            );
            assert_eq!(query(&mut reader, OperationKind::Acquire, 1), natural);
            drop(reader);
            worker.join().unwrap().unwrap();
        } else {
            state.pause_at(PauseAt::BeforeRevoke);
            let cutoff = BootTime::after(Duration::from_millis(60)).unwrap();
            let (mut peer, worker) = session_with_claim(&core, &execution_claim(cutoff.clone()));
            RequestFrame::encode(&request)
                .unwrap()
                .write_to(&mut peer)
                .unwrap();
            state.wait_for_pause();
            while onboard_robot_control_sdk::monotonic_ns() < cutoff.ns {
                thread::sleep(Duration::from_millis(1));
            }
            state.resume();
            assert!(matches!(read_outcome(&mut peer).unwrap(),
                Outcome::Closed { handed_back: false, device_generation: Some(value), .. } if value == generation));
            drop(peer);
            worker.join().unwrap().unwrap();
        }
        let operations = state.operations.lock().unwrap();
        assert!(!operations.torque);
        assert_eq!((operations.revokes, operations.resets), (1, 0));
        drop(operations);
        drop(owner);
        owner_worker.join().unwrap().unwrap();
        core.drain().unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn first_release_recovers_an_automatically_fenced_simulation_grant() {
    let root = std::env::temp_dir().join(format!("rc-original-stop-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let state = DeviceState {
        cancel_settlement_max_wait: Some(Duration::from_millis(750)),
        ..DeviceState::default()
    };
    let (core, _) = open_fixture(
        &root.join("control.sqlite"),
        state.clone(),
        None,
        Some(DeviceState::reset_cancel),
    );
    let authority = execution_claim(BootTime::after(Duration::from_millis(250)).unwrap());
    let (mut owner, worker) = session_with_claim(&core, &authority);
    let (grant, generation) = acquire_manual_mode(
        &mut owner,
        MODES[0],
        BootTime::after(Duration::from_millis(150)).unwrap(),
    );
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    state.moving_after_stop.store(true, Ordering::Release);
    let (mut reader, reader_worker) = session(&core);
    wait(|| {
        matches!(query(&mut reader, OperationKind::Acquire, 1), Outcome::Closed {
        device_generation: Some(device), handed_back: false, ..
    } if device == generation)
        .then_some(())
    });
    let cancel = Request::Release {
        number: 4,
        target: ReleaseTarget::CancelLocomotion(grant),
    };
    let rejection = call(&mut reader, cancel);
    assert!(
        matches!(&rejection, Outcome::Denied(reason) if reason.contains("original simulation authorization expired"))
    );
    let recovery = Request::Release {
        number: 3,
        target: ReleaseTarget::Grant(grant),
    };
    assert_eq!(call(&mut reader, recovery.clone()), Outcome::Pending);
    thread::sleep(Duration::from_millis(275));
    assert_eq!(
        query(&mut reader, OperationKind::Release, 3),
        Outcome::Pending
    );
    state.moving_after_stop.store(false, Ordering::Release);
    let confirmed = wait(|| {
        let outcome = query(&mut reader, OperationKind::Release, 3);
        (outcome != Outcome::Pending).then_some(outcome)
    });
    assert!(
        matches!(&confirmed, Outcome::Closed { device_generation: Some(device), handed_back: true, evidence, .. }
        if *device == generation && evidence.contains("continuous qualified torque-off"))
    );
    assert_eq!(call(&mut reader, recovery), confirmed);
    assert_eq!(query(&mut reader, OperationKind::Acquire, 1), confirmed);
    assert_eq!(query(&mut reader, OperationKind::Release, 4), rejection);
    drop(owner);
    worker.join().unwrap().unwrap();
    drop(reader);
    reader_worker.join().unwrap().unwrap();
    wait_for_drain(&core);
    core.join_workers().unwrap();
    let operations = state.operations.lock().unwrap();
    assert_eq!(
        (operations.enables, operations.revokes, operations.resets),
        (1, 1, 0)
    );
    assert!(operations.writes.is_empty());
    drop(operations);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn simulation_cancel_preserves_an_ordinary_stop_waiting_for_its_ledger_write() {
    let root =
        std::env::temp_dir().join(format!("rc-simulation-stop-writer-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    ordinary_stop_and_cancel_race(&root.join("busy.sqlite"), CancelRace::Busy);
    ordinary_stop_and_cancel_race(&root.join("failed.sqlite"), CancelRace::Rejected);
    ordinary_stop_and_cancel_race(&root.join("long-wait.sqlite"), CancelRace::SlowReset);
    ordinary_stop_and_cancel_race(&root.join("expired.sqlite"), CancelRace::Expired);
    std::fs::remove_dir_all(root).unwrap();
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "simulation")]
enum CancelRace {
    Busy,
    Rejected,
    SlowReset,
    Expired,
}

#[cfg(feature = "simulation")]
fn ordinary_stop_and_cancel_race(path: &Path, case: CancelRace) {
    let reject_commit = case == CancelRace::Rejected;
    let state = DeviceState::default();
    let reset = if case == CancelRace::SlowReset {
        |state: &DeviceState,
         generation,
         protection_end,
         progress: &mut ResetProgress,
         authorize_reset: &mut dyn FnMut() -> io::Result<Instant>| {
            assert!(progress.fenced);
            state.reset_cancel(generation, protection_end, progress, &mut || {
                let end = authorize_reset()?;
                thread::sleep(Duration::from_millis(120));
                Ok(end)
            })
        }
    } else {
        DeviceState::reset_cancel
    };
    let (core, _) = open_fixture(path, state.clone(), None, Some(reset));
    let (mut owner, owner_worker) = session(&core);
    let (grant, generation) = acquire_manual_mode(
        &mut owner,
        MODES[0],
        BootTime::after(Duration::from_secs(3)).unwrap(),
    );
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    state.moving_after_stop.store(true, Ordering::Release);
    let db = rusqlite::Connection::open(path).unwrap();
    if reject_commit {
        db.execute_batch(
            "CREATE TRIGGER reject_ordinary_receipt BEFORE INSERT ON operations
             WHEN NEW.kind = 'release' AND NEW.number = '2'
             BEGIN SELECT RAISE(ABORT, 'fixture ordinary Release write failed'); END;",
        )
        .unwrap();
    } else {
        db.execute_batch("BEGIN IMMEDIATE;").unwrap();
    }
    let ordinary = Request::Release {
        number: 2,
        target: ReleaseTarget::Grant(grant),
    };
    RequestFrame::encode(&ordinary)
        .unwrap()
        .write_to(&mut owner)
        .unwrap();
    if reject_commit {
        assert_eq!(read_outcome(&mut owner).unwrap(), Outcome::Pending);
        assert_eq!(
            db.query_row(
                "SELECT COUNT(*) FROM operations WHERE kind='release' AND number='2'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
            0
        );
    }
    let until = Instant::now() + Duration::from_secs(1);
    while core.managed_state() != ManagedState::NeedsSettlement {
        assert!(
            Instant::now() < until,
            "ordinary stop did not publish feedback"
        );
        thread::sleep(Duration::from_millis(1));
    }
    let canceller_authority = if case == CancelRace::Expired {
        Duration::from_millis(100)
    } else {
        Duration::from_secs(3)
    };
    let (mut canceller, cancel_worker) = session_with_claim(
        &core,
        &execution_claim(BootTime::after(canceller_authority).unwrap()),
    );
    let cancel = Request::Release {
        number: 4,
        target: ReleaseTarget::CancelLocomotion(grant),
    };
    RequestFrame::encode(&cancel)
        .unwrap()
        .write_to(&mut canceller)
        .unwrap();
    let (mut reader, reader_worker) = session(&core);
    if reject_commit {
        assert_eq!(
            query(&mut reader, OperationKind::Release, 2),
            Outcome::Pending
        );
        assert_eq!(call(&mut reader, ordinary.clone()), Outcome::Pending);
    }
    assert_eq!(
        wait(
            || (query(&mut reader, OperationKind::Release, 4) == Outcome::Pending)
                .then_some(Outcome::Pending)
        ),
        Outcome::Pending
    );
    assert_eq!(state.operations.lock().unwrap().resets, 0);
    if matches!(case, CancelRace::SlowReset | CancelRace::Expired) {
        // The previous attempt already fenced the world. Its receipt still
        // owns the gate while this explicit request waits for the WAL.
        thread::sleep(Duration::from_millis(350));
    }
    db.execute_batch(if reject_commit {
        "DROP TRIGGER reject_ordinary_receipt;"
    } else {
        "ROLLBACK;"
    })
    .unwrap();
    drop(db);
    let stopped = if reject_commit {
        wait(|| {
            let actual = query(&mut reader, OperationKind::Release, 2);
            (actual != Outcome::Pending).then_some(actual)
        })
    } else {
        read_outcome(&mut owner).unwrap()
    };
    assert!(
        matches!(&stopped, Outcome::Closed { handed_back: false, device_generation: Some(value), evidence, .. }
        if *value == generation && evidence.contains("still moving"))
    );
    let reset = read_outcome(&mut canceller).unwrap();
    if case == CancelRace::Expired {
        assert!(
            matches!(&reset, Outcome::Denied(reason) if reason.contains("admission expired")),
            "unexpected original cancellation result: {reset:?}"
        );
    } else {
        assert!(
            matches!(&reset, Outcome::Closed { handed_back: true, device_generation: Some(value), .. } if *value == generation),
            "unexpected original cancellation result: {reset:?}"
        );
    }
    assert_eq!(query(&mut reader, OperationKind::Release, 2), stopped);
    assert_eq!(call(&mut reader, ordinary), stopped);
    assert_eq!(query(&mut reader, OperationKind::Release, 4), reset);
    assert_eq!(call(&mut reader, cancel), reset);
    let operations = state.operations.lock().unwrap();
    assert_eq!(operations.revokes, 1);
    assert_eq!(operations.resets, usize::from(case != CancelRace::Expired));
    drop(operations);
    drop(owner);
    drop(canceller);
    drop(reader);
    owner_worker.join().unwrap().unwrap();
    cancel_worker.join().unwrap().unwrap();
    reader_worker.join().unwrap().unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn simulation_release_commit_remains_in_drain_after_a_joined_handback() {
    let root =
        std::env::temp_dir().join(format!("rc-simulation-reset-drain-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let path = root.join("control.sqlite");
    let state = DeviceState::default();
    let (core, _) = open_fixture(&path, state.clone(), None, Some(DeviceState::reset_cancel));
    let (mut owner, owner_worker) = session(&core);
    let (grant, generation) = acquire_manual_mode(
        &mut owner,
        MODES[0],
        BootTime::after(Duration::from_secs(3)).unwrap(),
    );
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(
        "CREATE TRIGGER reject_first_release BEFORE INSERT ON operations
         WHEN NEW.kind = 'release' AND NEW.number = '2'
         BEGIN SELECT RAISE(ABORT, 'fixture pending original Release'); END;",
    )
    .unwrap();
    let release = |number| Request::Release {
        number,
        target: ReleaseTarget::Grant(grant),
    };
    assert_eq!(call(&mut owner, release(2)), Outcome::Pending);
    let (mut peer, peer_worker) = session(&core);
    let joined = call(&mut peer, release(3));
    assert!(
        matches!(&joined, Outcome::Closed { handed_back: true, device_generation: Some(value), .. } if *value == generation)
    );
    let reads = state.stop_reads.load(Ordering::Acquire);
    assert_eq!(core.drain().unwrap(), ManagedState::Draining);
    assert_eq!(
        query(&mut peer, OperationKind::Release, 2),
        Outcome::Pending
    );
    assert_eq!(query(&mut peer, OperationKind::Release, 3), joined);
    assert_eq!(
        core.join_workers().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    db.execute_batch("DROP TRIGGER reject_first_release;")
        .unwrap();
    drop(db);
    let saved = wait(|| {
        let actual = query(&mut peer, OperationKind::Release, 2);
        (actual != Outcome::Pending).then_some(actual)
    });
    assert_eq!(saved, joined);
    assert_eq!(state.stop_reads.load(Ordering::Acquire), reads);
    drop(owner);
    drop(peer);
    owner_worker.join().unwrap().unwrap();
    peer_worker.join().unwrap().unwrap();
    wait_for_drain(&core);
    core.join_workers().unwrap();
    let operations = state.operations.lock().unwrap();
    assert_eq!((operations.revokes, operations.resets), (1, 0));
    drop(operations);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn fenced_simulation_release_requires_a_new_in_range_window() {
    fn outside(batch: &mut joint::Batch) {
        batch.samples[0].1.as_mut().unwrap().position_rad = Some(-1.001);
    }
    fn outside_with_fault(batch: &mut joint::Batch) {
        outside(batch);
        batch.samples[1].1.as_mut().unwrap().alarm = true;
    }
    let root = std::env::temp_dir().join(format!("rc-stop-range-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for (file, after, expected) in [
        (
            "returns.sqlite",
            None,
            "continuous qualified torque-off feedback",
        ),
        (
            "outside.sqlite",
            Some(outside as StopFeedbackOverride),
            "position -1.001 rad is outside binding",
        ),
        (
            "fault.sqlite",
            Some(outside_with_fault as StopFeedbackOverride),
            "joint-2: joint alarm is active",
        ),
    ] {
        let state = DeviceState {
            cancel_settlement_max_wait: Some(Duration::from_millis(400)),
            ..DeviceState::default()
        };
        let (core, _) = open_fixture(
            &root.join(file),
            state.clone(),
            None,
            Some(DeviceState::reset_cancel),
        );
        let (mut peer, worker) = session(&core);
        let (grant, generation) = acquire_manual(&mut peer);
        assert!(matches!(
            call(&mut peer, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        let release = |number| Request::Release {
            number,
            target: ReleaseTarget::Grant(grant),
        };
        *state.stop_feedback.lock().unwrap() = Some(outside);
        let initial = call(&mut peer, release(2));
        assert!(
            matches!(&initial, Outcome::Closed { handed_back: false, evidence, .. } if evidence.contains("outside binding"))
        );
        let reads = state.stop_reads.load(Ordering::Acquire);
        assert_eq!(call(&mut peer, release(3)), Outcome::Pending);
        wait(|| (state.stop_reads.load(Ordering::Acquire) >= reads + 4).then_some(()));
        assert_eq!(
            query(&mut peer, OperationKind::Release, 3),
            Outcome::Pending
        );
        *state.stop_feedback.lock().unwrap() = after;
        let outcome = wait(|| {
            let result = query(&mut peer, OperationKind::Release, 3);
            (result != Outcome::Pending).then_some(result)
        });
        assert!(
            matches!(&outcome, Outcome::Closed {
            grant: original, device_generation: Some(device), handed_back, evidence, ..
        } if *original == grant && *device == generation && *handed_back == after.is_none() && evidence.contains(expected)),
            "{outcome:?}"
        );
        assert_eq!(query(&mut peer, OperationKind::Release, 2), initial);
        assert_eq!(call(&mut peer, release(3)), outcome);
        *state.stop_feedback.lock().unwrap() = None;
        drop(peer);
        worker.join().unwrap().unwrap();
        wait_for_drain(&core);
        core.join_workers().unwrap();
        let device = state.operations.lock().unwrap();
        assert_eq!((device.revokes, device.enables, device.resets), (1, 1, 0));
        assert!(device.writes.is_empty());
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "simulation")]
#[test]
fn numbered_stop_recovery_waits_online_for_later_stopped_feedback() {
    let root = std::env::temp_dir().join(format!("rc-online-cancel-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    for (file, simulation, settles, fail_commit, drain_pending) in [
        ("stopped.sqlite", false, true, false, false),
        ("moving.sqlite", false, false, false, false),
        ("write-fault.sqlite", false, true, true, false),
        ("drain.sqlite", false, true, false, true),
        ("simulation-stopped.sqlite", true, true, false, false),
        ("simulation-moving.sqlite", true, false, false, false),
        ("simulation-write-fault.sqlite", true, true, true, false),
    ] {
        let path = root.join(file);
        let state = DeviceState {
            cancel_settlement_max_wait: Some(Duration::from_millis(750)),
            ..DeviceState::default()
        };
        let notice = Arc::new(BodyHandbackNotice::default());
        let (core, _) = open_fixture(
            &path,
            state.clone(),
            (!simulation).then(|| Arc::clone(&notice)),
            simulation.then_some(DeviceState::reset_cancel),
        );
        let (mut owner, owner_worker) = session(&core);
        let (grant, generation) = acquire_manual(&mut owner);
        assert!(matches!(
            call(&mut owner, manual_enable(grant, 1)),
            Outcome::Submitted { .. }
        ));
        state.moving_after_stop.store(true, Ordering::Release);
        let release = |number| Request::Release {
            number,
            target: if simulation {
                ReleaseTarget::Grant(grant)
            } else {
                ReleaseTarget::CancelLocomotion(grant)
            },
        };
        let initial = call(&mut owner, release(4));
        assert!(matches!(initial, Outcome::Closed {
            handed_back: false, device_generation: Some(device), ..
        } if device == generation));
        drop(owner);
        owner_worker.join().unwrap().unwrap();

        let (mut peer, peer_worker) = session(&core);
        if simulation {
            let mut other = execution_claim(BootTime::after(Duration::from_secs(2)).unwrap());
            other.run_binding = "retired-world".into();
            let (mut retired, worker) = session_with_claim(&core, &other);
            assert!(matches!(call(&mut retired, release(5)), Outcome::Denied(_)));
            drop(retired);
            worker.join().unwrap().unwrap();
            other.run_binding = "fixture".into();
            other.execution = "other-execution".into();
            let (mut foreign, worker) = session_with_claim(&core, &other);
            assert_eq!(call(&mut foreign, release(5)), Outcome::NotFound);
            drop(foreign);
            worker.join().unwrap().unwrap();
        }
        let started = Instant::now();
        if simulation && fail_commit {
            let db = rusqlite::Connection::open(&path).unwrap();
            db.execute_batch("BEGIN IMMEDIATE").unwrap();
            RequestFrame::encode(&release(5))
                .unwrap()
                .write_to(&mut peer)
                .unwrap();
            wait(|| (core.managed_state() == ManagedState::Controlling).then_some(()));
            let (mut duplicate, worker) = session(&core);
            assert_eq!(
                query(&mut duplicate, OperationKind::Release, 5),
                Outcome::NotFound
            );
            RequestFrame::encode(&release(5))
                .unwrap()
                .write_to(&mut duplicate)
                .unwrap();
            db.execute_batch("COMMIT").unwrap();
            assert_eq!(read_outcome(&mut duplicate).unwrap(), Outcome::Pending);
            assert_eq!(
                query(&mut duplicate, OperationKind::Release, 5),
                Outcome::Pending
            );
            assert_eq!(read_outcome(&mut peer).unwrap(), Outcome::Pending);
            drop(duplicate);
            worker.join().unwrap().unwrap();
        } else {
            assert_eq!(call(&mut peer, release(5)), Outcome::Pending);
        }
        assert_eq!(
            query(&mut peer, OperationKind::Release, 5),
            Outcome::Pending
        );
        assert_eq!(call(&mut peer, release(5)), Outcome::Pending);
        // A new request that arrives before the result commits must join the
        // same stop attempt and get its own durable terminal receipt.
        if !settles {
            assert_eq!(call(&mut peer, release(6)), Outcome::Pending);
            assert_eq!(
                query(&mut peer, OperationKind::Release, 6),
                Outcome::Pending
            );
        }
        let db = rusqlite::Connection::open(&path).unwrap();
        let pending: Vec<u8> = db
            .query_row(
                "SELECT outcome FROM operations WHERE kind='release' AND number='5'
                 AND source=(SELECT source FROM operations WHERE id=?)",
                [grant as i64],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Outcome>(&pending).unwrap(),
            Outcome::Pending
        );
        if fail_commit {
            db.execute_batch(
                "CREATE TRIGGER reject_retry_terminal BEFORE UPDATE OF outcome ON operations
                 WHEN OLD.kind = 'release' AND OLD.number = '5'
                 BEGIN SELECT RAISE(ABORT, 'fixture deferred Cancel write failed'); END;",
            )
            .unwrap();
        }
        drop(peer);
        peer_worker.join().unwrap().unwrap();

        let (mut reader, reader_worker) = session(&core);
        if drain_pending {
            assert_eq!(core.drain().unwrap(), ManagedState::Draining);
            assert!(matches!(
                call(
                    &mut reader,
                    acquire_manual_request(
                        9,
                        vec![MODES[0].into()],
                        BootTime::after(Duration::from_millis(300)).unwrap()
                    )
                ),
                Outcome::Denied(_)
            ));
        }
        if settles {
            // The ordinary 200 ms protection window has passed. Fresh reads
            // still see motion until this fixture actually stops.
            thread::sleep(
                (started + Duration::from_millis(275)).saturating_duration_since(Instant::now()),
            );
            assert_eq!(
                query(&mut reader, OperationKind::Release, 5),
                Outcome::Pending
            );
            assert_eq!(notice.generation(), None);
            state.moving_after_stop.store(false, Ordering::Release);
        }
        let retained_reads = fail_commit.then(|| {
            let end = Instant::now() + Duration::from_secs(2);
            while core.managed_state() != ManagedState::NeedsSettlement {
                assert!(Instant::now() < end, "stop evidence did not reach the WAL");
                thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(
                query(&mut reader, OperationKind::Release, 5),
                Outcome::Pending
            );
            assert_eq!(notice.generation(), None);
            let reads = state.stop_reads.load(Ordering::Acquire);
            db.execute_batch("DROP TRIGGER reject_retry_terminal;")
                .unwrap();
            reads
        });
        let finished = if drain_pending {
            wait(|| {
                let result = query(&mut reader, OperationKind::Release, 5);
                (result != Outcome::Pending).then_some(result)
            })
        } else {
            let (mut waiter, waiter_worker) = session(&core);
            let result = call(
                &mut waiter,
                Request::Wait {
                    operation: Operation {
                        kind: OperationKind::Release,
                        number: 5,
                    },
                    condition: WaitCondition::Receipt,
                    until: BootTime::after(Duration::from_secs(2)).unwrap(),
                },
            );
            drop(waiter);
            waiter_worker.join().unwrap().unwrap();
            result
        };
        if let Some(reads) = retained_reads {
            assert_eq!(state.stop_reads.load(Ordering::Acquire), reads);
        }
        drop(db);
        assert!(matches!(&finished, Outcome::Closed {
            device_generation: Some(device), handed_back, evidence, ..
        } if *device == generation && *handed_back == settles
            && evidence.contains(if settles { "continuous qualified torque-off" } else { "still moving" })));
        assert_eq!(
            notice.generation(),
            (settles && !simulation).then_some(generation)
        );
        assert_eq!(query(&mut reader, OperationKind::Release, 4), initial);
        assert_eq!(query(&mut reader, OperationKind::Release, 5), finished);
        assert_eq!(call(&mut reader, release(5)), finished);
        if !settles {
            assert_eq!(query(&mut reader, OperationKind::Release, 6), finished);
            assert_eq!(call(&mut reader, release(6)), finished);
        }
        drop(reader);
        reader_worker.join().unwrap().unwrap();
        state.moving_after_stop.store(false, Ordering::Release);
        wait_for_drain(&core);
        core.join_workers().unwrap();
        drop(core);

        let (core, _) = open(&path, state.clone(), None);
        let (mut reader, reader_worker) = session(&core);
        assert_eq!(query(&mut reader, OperationKind::Release, 4), initial);
        assert_eq!(query(&mut reader, OperationKind::Release, 5), finished);
        if !settles {
            assert_eq!(query(&mut reader, OperationKind::Release, 6), finished);
            assert_eq!(call(&mut reader, release(6)), finished);
        }
        drop(reader);
        reader_worker.join().unwrap().unwrap();
        let device = state.operations.lock().unwrap();
        assert_eq!(
            (device.generation, device.enables, device.revokes),
            (1, 1, 1)
        );
        assert!(device.writes.is_empty());
        assert_eq!(device.resets, 0);
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn explicit_cancel_retry_reuses_stopped_feedback_after_a_failed_write() {
    let root = std::env::temp_dir().join(format!("rc-cancel-retained-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let path = root.join("control.sqlite");
    let state = DeviceState {
        cancel_settlement_max_wait: Some(Duration::from_millis(750)),
        ..DeviceState::default()
    };
    let notice = Arc::new(BodyHandbackNotice::default());
    let (core, _) = open(&path, state.clone(), Some(Arc::clone(&notice)));
    let (mut owner, owner_worker) = session(&core);
    let (grant, generation) = acquire_manual(&mut owner);
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    state.moving_after_stop.store(true, Ordering::Release);
    let cancel = |number| Request::Release {
        number,
        target: ReleaseTarget::CancelLocomotion(grant),
    };
    let initial = call(&mut owner, cancel(4));
    assert!(matches!(
        initial,
        Outcome::Closed {
            handed_back: false,
            ..
        }
    ));
    state.moving_after_stop.store(false, Ordering::Release);

    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(
        "CREATE TRIGGER reject_stop_commit BEFORE UPDATE OF occupies ON operations
         WHEN OLD.occupies = 1 AND NEW.occupies = 0
         BEGIN SELECT RAISE(ABORT, 'fixture stopped feedback write failed'); END;",
    )
    .unwrap();
    let (mut peer, peer_worker) = session(&core);
    RequestFrame::encode(&Request::Release {
        number: 3,
        target: ReleaseTarget::Grant(grant),
    })
    .unwrap()
    .write_to(&mut peer)
    .unwrap();
    assert_eq!(
        read_outcome(&mut peer).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert!(
        peer_worker
            .join()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("fixture stopped feedback write failed")
    );
    assert_eq!(notice.generation(), None);
    let reads = state.stop_reads.load(Ordering::Acquire);
    db.execute_batch("DROP TRIGGER reject_stop_commit;")
        .unwrap();
    drop(db);
    let confirmed = call(&mut owner, cancel(5));
    assert!(matches!(confirmed, Outcome::Closed {
        handed_back: true, device_generation: Some(value), ..
    } if value == generation));
    assert_eq!(state.stop_reads.load(Ordering::Acquire), reads);
    assert_eq!(notice.generation(), Some(generation));
    assert_eq!(query(&mut owner, OperationKind::Release, 4), initial);
    assert_eq!(query(&mut owner, OperationKind::Release, 5), confirmed);
    drop(owner);
    owner_worker.join().unwrap().unwrap();
    wait_for_drain(&core);
    core.join_workers().unwrap();
    drop(core);
    let device = state.operations.lock().unwrap();
    assert_eq!(
        (device.generation, device.enables, device.revokes),
        (1, 1, 1)
    );
    assert!(device.writes.is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn body_notice_requires_durable_confirmation_of_the_original_generation() {
    let root = std::env::temp_dir().join(format!("rc-handback-notice-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let path = root.join("control.sqlite");
    let state = DeviceState::default();
    let notice = Arc::new(BodyHandbackNotice::default());
    let (core, _) = open(&path, state.clone(), Some(Arc::clone(&notice)));
    let (mut client, owner) = session(&core);
    let acquire = |number| {
        acquire_manual_request(
            number,
            vec![MODES[0].into()],
            BootTime::after(Duration::from_millis(300)).unwrap(),
        )
    };
    let (grant, generation) = acquire_manual(&mut client);
    let release = |number, grant| Request::Release {
        number,
        target: ReleaseTarget::Grant(grant),
    };
    let cancel = |number, grant| Request::Release {
        number,
        target: ReleaseTarget::CancelLocomotion(grant),
    };
    assert!(matches!(
        call(&mut client, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    assert_eq!(notice.generation(), None);

    state.moving_after_stop.store(true, Ordering::Release);
    let refused = call(&mut client, release(90, grant));
    assert!(matches!(&refused, Outcome::Closed {
        handed_back: false, device_generation: Some(value), ..
    } if *value == generation));
    assert_eq!(notice.generation(), None);
    state.moving_after_stop.store(false, Ordering::Release);

    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(
        "CREATE TRIGGER reject_handback BEFORE UPDATE OF occupies ON operations
         WHEN OLD.occupies = 1 AND NEW.occupies = 0
         BEGIN SELECT RAISE(ABORT, 'fixture handback write failed'); END;",
    )
    .unwrap();
    let (mut separate, failure) = session(&core);
    RequestFrame::encode(&cancel(91, grant))
        .unwrap()
        .write_to(&mut separate)
        .unwrap();
    assert_eq!(
        read_outcome(&mut separate).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert!(
        failure
            .join()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("fixture handback write failed")
    );
    assert_eq!(notice.generation(), None);
    assert_eq!(query(&mut client, OperationKind::Release, 90), refused);
    assert_eq!(
        query(&mut client, OperationKind::Release, 91),
        Outcome::NotFound
    );
    db.execute_batch("DROP TRIGGER reject_handback;").unwrap();

    let settled = call(&mut client, release(92, grant));
    assert!(matches!(&settled, Outcome::Closed {
        handed_back: true, device_generation: Some(value), ..
    } if *value == generation));
    assert_eq!(notice.generation(), None);
    assert_eq!(query(&mut client, OperationKind::Release, 90), refused);
    assert_eq!(call(&mut client, cancel(93, grant)), settled);
    assert_eq!(notice.generation(), Some(generation));
    assert_eq!(state.operations.lock().unwrap().revokes, 1);
    assert_eq!(query(&mut client, OperationKind::Release, 93), settled);

    let Outcome::ManualLocomotionGranted {
        grant: next_grant,
        device_generation: next_generation,
        ..
    } = call(&mut client, acquire(2))
    else {
        panic!("next action was not granted");
    };
    assert_ne!(next_generation, generation);
    assert!(matches!(
        call(&mut client, manual_enable(next_grant, 2)),
        Outcome::Submitted { .. }
    ));
    assert_eq!(
        call(
            &mut client,
            manual_motion(next_grant, 3, manual_walk(MODES[0], 0.0))
        ),
        Outcome::Pending
    );
    wait(|| {
        let outcome = query(&mut client, OperationKind::Submit, 3);
        matches!(&outcome, Outcome::ManualMotionAdopted(_)).then_some(outcome)
    });
    state.faulted.store(true, Ordering::Release);
    let next = wait(|| {
        let outcome = query(&mut client, OperationKind::Acquire, 2);
        matches!(
            &outcome,
            Outcome::Closed {
                handed_back: true,
                ..
            }
        )
        .then_some(outcome)
    });
    assert_eq!(notice.generation(), Some(generation));
    assert_eq!(call(&mut client, cancel(94, next_grant)), next);
    assert_eq!(notice.generation(), Some(next_generation));
    assert_eq!(call(&mut client, cancel(95, grant)), settled);
    assert_eq!(call(&mut client, cancel(93, grant)), settled);
    assert_eq!(notice.generation(), Some(next_generation));
    assert_eq!(state.operations.lock().unwrap().revokes, 2);

    drop(db);
    drop(client);
    owner.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn feedback_limit_margin_allows_bounded_compliance_without_widening_commands() {
    fn compliant_overshoot(batch: &mut joint::Batch) {
        batch.samples[0].1.as_mut().unwrap().position_rad = Some(-1.005);
    }
    fn excessive_overshoot(batch: &mut joint::Batch) {
        batch.samples[0].1.as_mut().unwrap().position_rad = Some(-1.025);
    }

    let root = std::env::temp_dir().join(format!("rc-feedback-margin-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();

    // 1. Margin accepts compliant feedback overshoot (-1.005 rad within [-1, 1] +/- 0.02 rad)
    //    while still rejecting commanded targets outside [-1, 1].
    let state = DeviceState {
        feedback_limit_margin_rad: 0.02,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("within.sqlite"), state.clone(), None);
    let (mut peer, worker) = session(&core);
    let until = BootTime::after(Duration::from_secs(2)).unwrap();
    let Outcome::Granted { grant, .. } = call(
        &mut peer,
        Request::Acquire {
            number: 1,
            binding: "fixture".into(),
            mode: SETTLEMENT.into(),
            resources: resources(),
            until: until.clone(),
        },
    ) else {
        panic!("expected discrete grant");
    };
    assert!(matches!(
        call(&mut peer, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    let in_range = call(
        &mut peer,
        Request::Submit {
            number: 2,
            grant,
            command: Command::Positions(vec![
                onboard_robot_control_sdk::JointPosition {
                    joint: "joint-1".into(),
                    position_rad: -0.5,
                },
                onboard_robot_control_sdk::JointPosition {
                    joint: "joint-2".into(),
                    position_rad: 0.0,
                },
            ]),
            until: until.clone(),
        },
    );
    assert!(
        matches!(in_range, Outcome::Submitted { .. }),
        "in-range command should succeed, got {in_range:?}"
    );
    let out_of_range_command = call(
        &mut peer,
        Request::Submit {
            number: 3,
            grant,
            command: Command::Positions(vec![
                onboard_robot_control_sdk::JointPosition {
                    joint: "joint-1".into(),
                    position_rad: -1.005,
                },
                onboard_robot_control_sdk::JointPosition {
                    joint: "joint-2".into(),
                    position_rad: 0.0,
                },
            ]),
            until,
        },
    );
    assert!(
        matches!(&out_of_range_command, Outcome::Denied(reason) if reason.contains("out-of-range")),
        "commanded target outside [-1, 1] must stay denied, got {out_of_range_command:?}"
    );
    *state.stop_feedback.lock().unwrap() = Some(compliant_overshoot);
    let released = call(
        &mut peer,
        Request::Release {
            number: 4,
            target: ReleaseTarget::Grant(grant),
        },
    );
    assert!(
        matches!(
            released,
            Outcome::Closed {
                handed_back: true,
                ..
            }
        ),
        "compliant stop feedback within margin should hand back cleanly, got {released:?}"
    );
    drop(peer);
    worker.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);

    // 2. Overshoot beyond the configured margin (-1.025 rad > 0.02 margin) is still rejected.
    let state = DeviceState {
        feedback_limit_margin_rad: 0.02,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("beyond.sqlite"), state.clone(), None);
    let (mut peer, worker) = session(&core);
    let (grant, _) = acquire_manual(&mut peer);
    assert!(matches!(
        call(&mut peer, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    *state.stop_feedback.lock().unwrap() = Some(excessive_overshoot);
    let rejected = call(
        &mut peer,
        Request::Release {
            number: 2,
            target: ReleaseTarget::Grant(grant),
        },
    );
    assert!(
        matches!(
            &rejected,
            Outcome::Closed { handed_back: false, evidence, .. }
                if evidence.contains("outside binding [-1, 1] rad (+/- 0.02 rad feedback margin)")
        ),
        "feedback past configured margin must fail handback, got {rejected:?}"
    );
    assert_eq!(core.managed_state(), ManagedState::NeedsSettlement);
    *state.stop_feedback.lock().unwrap() = Some(compliant_overshoot);
    let recovered = call(
        &mut peer,
        Request::Release {
            number: 3,
            target: ReleaseTarget::CancelLocomotion(grant),
        },
    );
    assert!(
        matches!(
            recovered,
            Outcome::Closed {
                handed_back: true,
                ..
            }
        ),
        "returning within margin should settle cleanly, got {recovered:?}"
    );
    drop(peer);
    worker.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn hold_observed_clamps_compliant_feedback_and_rejects_beyond_margin() {
    fn compliant_overshoot(batch: &mut joint::Batch) {
        batch.samples[0].1.as_mut().unwrap().position_rad = Some(-1.005);
    }
    fn excessive_overshoot(batch: &mut joint::Batch) {
        batch.samples[0].1.as_mut().unwrap().position_rad = Some(-1.025);
    }
    let position_reference = || Command::Reference {
        sequence: 1,
        slots: 1.try_into().unwrap(),
        positions: vec![
            onboard_robot_control_sdk::JointPosition {
                joint: "joint-1".into(),
                position_rad: 0.0,
            },
            onboard_robot_control_sdk::JointPosition {
                joint: "joint-2".into(),
                position_rad: 0.0,
            },
        ],
    };

    let root = std::env::temp_dir().join(format!("rc-hold-observed-{}", std::process::id()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();

    // 1. Within margin (-1.005 rad for [-1, 1] +/- 0.02): HoldObserved submits strictly clamped -1.0 rad.
    let state = DeviceState {
        feedback_limit_margin_rad: 0.02,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("within.sqlite"), state.clone(), None);
    let (mut owner, worker) = session(&core);
    let until = BootTime::after(Duration::from_secs(2)).unwrap();
    let Outcome::Granted { grant, .. } = call(
        &mut owner,
        Request::Acquire {
            number: 1,
            binding: "fixture".into(),
            mode: HOLD_OBSERVED.into(),
            resources: resources(),
            until: until.clone(),
        },
    ) else {
        panic!("expected HoldObserved tracking grant");
    };
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    *state.cycle_feedback.lock().unwrap() = Some(compliant_overshoot);
    let submitted = call(
        &mut owner,
        Request::Submit {
            number: 2,
            grant,
            command: position_reference(),
            until: until.clone(),
        },
    );
    assert!(
        matches!(submitted, Outcome::Scheduled { .. }),
        "HoldObserved within margin should schedule tracking slot, got {submitted:?}"
    );
    let writes = wait(|| {
        let writes = state.operations.lock().unwrap().writes.clone();
        (!writes.is_empty()).then_some(writes)
    });
    for (_, position) in &writes {
        assert!(
            (-1.0..=1.0).contains(position),
            "commanded hold position {position} must remain inside [-1.0, 1.0]"
        );
    }
    assert_eq!(writes[0].1, -1.0);
    *state.cycle_feedback.lock().unwrap() = None;
    let _ = call(
        &mut owner,
        Request::Release {
            number: 3,
            target: ReleaseTarget::Grant(grant),
        },
    );
    drop(owner);
    worker.join().unwrap().unwrap();
    core.drain().unwrap();
    core.join_workers().unwrap();
    drop(core);

    // 2. Beyond margin (-1.025 rad > 0.02): feedback is rejected before HoldObserved can write.
    let state = DeviceState {
        feedback_limit_margin_rad: 0.02,
        ..DeviceState::default()
    };
    let (core, _) = open(&root.join("beyond.sqlite"), state.clone(), None);
    let (mut owner, worker) = session(&core);
    let until = BootTime::after(Duration::from_secs(2)).unwrap();
    let Outcome::Granted { grant, .. } = call(
        &mut owner,
        Request::Acquire {
            number: 1,
            binding: "fixture".into(),
            mode: HOLD_OBSERVED.into(),
            resources: resources(),
            until: until.clone(),
        },
    ) else {
        panic!("expected HoldObserved tracking grant");
    };
    assert!(matches!(
        call(&mut owner, manual_enable(grant, 1)),
        Outcome::Submitted { .. }
    ));
    *state.cycle_feedback.lock().unwrap() = Some(excessive_overshoot);
    let scheduled = call(
        &mut owner,
        Request::Submit {
            number: 2,
            grant,
            command: position_reference(),
            until,
        },
    );
    assert!(
        matches!(scheduled, Outcome::Scheduled { .. }),
        "expected scheduled slot before feedback rejection, got {scheduled:?}"
    );
    wait(|| (state.operations.lock().unwrap().revokes >= 1).then_some(()));
    assert!(
        state.operations.lock().unwrap().writes.is_empty(),
        "no position command may be written when feedback exceeds margin"
    );
    *state.cycle_feedback.lock().unwrap() = None;
    drop(owner);
    worker.join().unwrap().unwrap();
    wait_for_drain(&core);
    core.join_workers().unwrap();
    drop(core);

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn interrupted_powered_handoff_recovery_fences_full_body_across_retag_windows() {
    let root = std::env::temp_dir().join(format!(
        "rc-interrupted-powered-handoff-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();

    let until = BootTime::after(Duration::from_secs(5)).unwrap();

    // Helper: create a real ledger via `session`, record one real Acquire to capture the
    // exact session source string, then reset the operations table to an exact crash snapshot.
    let capture_source = |db_path: &Path| -> String {
        let state = DeviceState::default();
        let (core, _) = open(db_path, state, None);
        let (mut client, worker) = session(&core);
        let granted = call(
            &mut client,
            Request::Acquire {
                number: 99,
                binding: "fixture".into(),
                mode: SETTLEMENT.into(),
                resources: resources(),
                until: BootTime::after(Duration::from_secs(2)).unwrap(),
            },
        );
        let Outcome::Granted { grant, .. } = granted else {
            panic!("expected bootstrap grant, got {granted:?}");
        };
        let _ = call(
            &mut client,
            Request::Release {
                number: 100,
                target: ReleaseTarget::Grant(grant),
            },
        );
        drop(client);
        worker.join().unwrap().unwrap();
        core.drain().unwrap();
        core.join_workers().unwrap();
        drop(core);

        let conn = rusqlite::Connection::open(db_path).unwrap();
        let source: String = conn
            .query_row(
                "SELECT source FROM operations WHERE kind='acquire' LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        conn.execute("DELETE FROM operations", []).unwrap();
        source
    };

    let seed_pending_handoff_ledger = |db_path: &Path, pred_gen: u64| -> (u64, u64) {
        let source_id = capture_source(db_path);
        let conn = rusqlite::Connection::open(db_path).unwrap();
        let pred_req = Request::AcquireManualLocomotion {
            number: 1,
            binding: "fixture".into(),
            modes: vec![MODES[1].into()],
            resources: resources(),
            until: until.clone(),
        };
        let pred_out = Outcome::ManualLocomotionGranted {
            grant: 1,
            device_generation: pred_gen,
            binding: "fixture".into(),
            mode: MODES[1].into(),
            resources: resources(),
        };
        conn.execute(
            "INSERT INTO operations(id, source, kind, number, request, outcome, occupies, generation_fenced)
             VALUES (1, ?1, 'acquire', '1', ?2, ?3, 1, 0)",
            rusqlite::params![
                &source_id,
                serde_json::to_vec(&pred_req).unwrap(),
                serde_json::to_vec(&pred_out).unwrap(),
            ],
        )
        .unwrap();
        let succ_req = Request::AcquireManualLocomotionHandoff {
            number: 2,
            binding: "fixture".into(),
            modes: vec![MODES[2].into()],
            resources: resources(),
            until: until.clone(),
            predecessor: LocomotionPredecessor {
                grant: 1,
                device_generation: pred_gen,
            },
        };
        conn.execute(
            "INSERT INTO operations(id, source, kind, number, request, outcome, occupies, generation_fenced)
             VALUES (2, ?1, 'acquire', '2', ?2, ?3, 0, 0)",
            rusqlite::params![
                &source_id,
                serde_json::to_vec(&succ_req).unwrap(),
                serde_json::to_vec(&Outcome::Pending).unwrap(),
            ],
        )
        .unwrap();
        (1, 2)
    };

    // Case 1 (Window 2): Crash between physical retag() (G -> G+1) and SQLite commit.
    // Backend active writer is already G+1 with torque enabled.
    {
        let db_path = root.join("window2-retagged.sqlite");
        let (pred_grant, _succ_grant) = seed_pending_handoff_ledger(&db_path, 10);
        let state = DeviceState::default();
        {
            let mut ops = state.operations.lock().unwrap();
            ops.generation = 11;
            ops.torque = true;
            ops.strict_generation_match = true;
        }
        let (core, _) = open(&db_path, state.clone(), None);
        {
            let ops = state.operations.lock().unwrap();
            assert_eq!(ops.revoke_all_attempts, vec![10, 11]);
            assert_eq!(ops.revokes, 1);
            assert!(!ops.torque, "retagged generation G+1 must be de-energized");
        }
        let (mut client, worker) = session(&core);
        assert_eq!(
            query(&mut client, OperationKind::Acquire, 2),
            Outcome::Denied("interrupted during powered handoff recovery".into())
        );
        let pred_outcome = query(&mut client, OperationKind::Acquire, 1);
        assert!(
            matches!(
                &pred_outcome,
                Outcome::Closed {
                    grant,
                    handed_back: true,
                    evidence,
                    ..
                } if *grant == pred_grant && evidence.contains("interrupted powered handoff")
            ),
            "expected confirmed full-body stop for predecessor, got {pred_outcome:?}"
        );
        let fresh = call(
            &mut client,
            Request::Acquire {
                number: 3,
                binding: "fixture".into(),
                mode: SETTLEMENT.into(),
                resources: resources(),
                until: BootTime::after(Duration::from_secs(2)).unwrap(),
            },
        );
        assert!(
            matches!(fresh, Outcome::Granted { .. }),
            "fresh acquire after confirmed recovery should succeed, got {fresh:?}"
        );
        drop(client);
        worker.join().unwrap().unwrap();
        wait_for_drain(&core);
        core.join_workers().unwrap();
    }

    // Case 2 (Window 1): Crash before retag() — backend still active at G.
    {
        let db_path = root.join("window1-pre-retag.sqlite");
        let _ = seed_pending_handoff_ledger(&db_path, 20);
        let state = DeviceState::default();
        {
            let mut ops = state.operations.lock().unwrap();
            ops.generation = 20;
            ops.torque = true;
            ops.strict_generation_match = true;
        }
        let (core, _) = open(&db_path, state.clone(), None);
        {
            let ops = state.operations.lock().unwrap();
            assert_eq!(ops.revoke_all_attempts, vec![20]);
            assert_eq!(ops.revokes, 1);
            assert!(!ops.torque);
        }
        core.drain().unwrap();
        core.join_workers().unwrap();
    }

    // Case 3 (Fail-closed + idempotent second restart): Backend restarted cold (generation=0).
    // Neither G nor G+1 matches -> must fail closed and retain occupancy across restarts.
    {
        let db_path = root.join("fail-closed-cold-backend.sqlite");
        let _ = seed_pending_handoff_ledger(&db_path, 30);
        for restart in 0..2 {
            let state = DeviceState::default();
            {
                let mut ops = state.operations.lock().unwrap();
                ops.generation = 0;
                ops.torque = true;
                ops.strict_generation_match = true;
            }
            let (core, _) = open(&db_path, state.clone(), None);
            {
                let ops = state.operations.lock().unwrap();
                assert_eq!(
                    ops.revoke_all_attempts,
                    vec![30, 31],
                    "restart #{restart} must probe revoke_all on both G and G+1"
                );
                assert_eq!(ops.revokes, 0);
            }
            let (mut client, worker) = session(&core);
            assert_eq!(
                query(&mut client, OperationKind::Acquire, 2),
                Outcome::Denied("interrupted during powered handoff recovery".into())
            );
            let blocked = call(
                &mut client,
                Request::Acquire {
                    number: 10 + restart,
                    binding: "fixture".into(),
                    mode: SETTLEMENT.into(),
                    resources: resources(),
                    until: BootTime::after(Duration::from_secs(2)).unwrap(),
                },
            );
            assert!(
                matches!(blocked, Outcome::Denied(_)),
                "scope must remain fail-closed when neither G nor G+1 can be fenced, got {blocked:?}"
            );
            drop(client);
            worker.join().unwrap().unwrap();
            assert_eq!(core.drain().unwrap(), ManagedState::NeedsSettlement);
            drop(core);
        }
    }

    // Case 4 (Window 3): Crash after transfer_powered_occupancy() and before publish_grant().
    // Predecessor holds ManualLocomotionTransferred with successor_generation=41;
    // successor occupies=1 with outcome=Pending. Reconcile must recover 41 and call revoke_all(41).
    {
        let db_path = root.join("window3-post-transfer.sqlite");
        let source_id = capture_source(&db_path);
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let pred_req = Request::AcquireManualLocomotion {
            number: 1,
            binding: "fixture".into(),
            modes: vec![MODES[1].into()],
            resources: resources(),
            until: until.clone(),
        };
        let transferred = Outcome::ManualLocomotionTransferred {
            grant: 1,
            device_generation: 40,
            successor_grant: 2,
            successor_generation: 41,
        };
        conn.execute(
            "INSERT INTO operations(id, source, kind, number, request, outcome, occupies, generation_fenced)
             VALUES (1, ?1, 'acquire', '1', ?2, ?3, 0, 1)",
            rusqlite::params![
                &source_id,
                serde_json::to_vec(&pred_req).unwrap(),
                serde_json::to_vec(&transferred).unwrap(),
            ],
        )
        .unwrap();
        let succ_req = Request::AcquireManualLocomotionHandoff {
            number: 2,
            binding: "fixture".into(),
            modes: vec![MODES[2].into()],
            resources: resources(),
            until: until.clone(),
            predecessor: LocomotionPredecessor {
                grant: 1,
                device_generation: 40,
            },
        };
        conn.execute(
            "INSERT INTO operations(id, source, kind, number, request, outcome, occupies, generation_fenced)
             VALUES (2, ?1, 'acquire', '2', ?2, ?3, 1, 0)",
            rusqlite::params![
                &source_id,
                serde_json::to_vec(&succ_req).unwrap(),
                serde_json::to_vec(&Outcome::Pending).unwrap(),
            ],
        )
        .unwrap();
        drop(conn);

        let state = DeviceState::default();
        {
            let mut ops = state.operations.lock().unwrap();
            ops.generation = 41;
            ops.torque = true;
            ops.strict_generation_match = true;
        }
        let (core, _) = open(&db_path, state.clone(), None);
        {
            let ops = state.operations.lock().unwrap();
            assert_eq!(ops.revoke_all_attempts, vec![41]);
            assert_eq!(ops.revokes, 1);
            assert!(!ops.torque);
        }
        let (mut client, worker) = session(&core);
        let succ_outcome = query(&mut client, OperationKind::Acquire, 2);
        assert!(
            matches!(
                &succ_outcome,
                Outcome::Closed {
                    grant: 2,
                    device_generation: Some(41),
                    handed_back: true,
                    ..
                }
            ),
            "expected recovered successor generation 41 to settle cleanly, got {succ_outcome:?}"
        );
        drop(client);
        worker.join().unwrap().unwrap();
        wait_for_drain(&core);
        core.join_workers().unwrap();
    }

    // Case 5 (Full-body stop verification): joint-3 is outside predecessor's 2-joint scope,
    // yet InterruptedHandoff must reject stop confirmation while joint-3 still reports torque_enabled.
    {
        fn joint3_still_enabled(batch: &mut joint::Batch) {
            for (id, sample) in &mut batch.samples {
                if *id == 3
                    && let Ok(fb) = sample
                {
                    fb.torque_enabled = true;
                }
            }
        }
        let db_path = root.join("full-body-joint3-torque-on.sqlite");
        let _ = seed_pending_handoff_ledger(&db_path, 50);
        let state = DeviceState::default();
        {
            let mut ops = state.operations.lock().unwrap();
            ops.generation = 51;
            ops.torque = true;
            ops.strict_generation_match = true;
        }
        *state.stop_feedback.lock().unwrap() = Some(joint3_still_enabled);
        let (core, _) = open(&db_path, state.clone(), None);
        {
            let ops = state.operations.lock().unwrap();
            assert_eq!(ops.revoke_all_attempts, vec![50, 51]);
            assert_eq!(ops.revokes, 1);
        }
        let (mut client, worker) = session(&core);
        let pred_outcome = query(&mut client, OperationKind::Acquire, 1);
        assert!(
            matches!(
                &pred_outcome,
                Outcome::Closed {
                    grant: 1,
                    handed_back: false,
                    ..
                }
            ),
            "joint-3 still energized must keep interrupted handoff fail-closed, got {pred_outcome:?}"
        );
        *state.stop_feedback.lock().unwrap() = None;
        drop(client);
        worker.join().unwrap().unwrap();
        assert_eq!(core.drain().unwrap(), ManagedState::Drained);
        core.join_workers().unwrap();
    }

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn observation_only_body_streams_inertial_feedback_and_tracks_availability() {
    let root = std::env::temp_dir().join(format!(
        "rc-observation-only-body-feedback-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let uid = root.metadata().unwrap().uid();
    let body = Arc::new(BodyFeedback::new(0.05).unwrap());
    let state = DeviceState::default();
    let layout = layout();
    let joints = layout
        .joints
        .iter()
        .map(|joint| {
            (
                joint.name.clone(),
                JointRange {
                    device_id: joint.id,
                    min_rad: -1.0,
                    max_rad: 1.0,
                },
            )
        })
        .collect();
    let core = Core::open_observed_body(
        BodyObservationBinding {
            identity: "passive-imu-fixture".into(),
            joints,
            max_feedback_age: Duration::from_millis(200),
            max_sample_span: Duration::from_millis(20),
            readers: NonZeroUsize::new(1).unwrap(),
            body_feedback: Some(ObservedBodyFeedback {
                source: Arc::clone(&body),
                max_age: Duration::from_millis(500),
                max_span: Duration::from_millis(50),
            }),
        },
        &root.join("control.sqlite"),
        || {
            Ok(Body {
                state: state.clone(),
                body: Arc::clone(&body),
                layout,
                receipts: BTreeMap::new(),
                prepared: None,
            })
        },
    )
    .unwrap();
    assert_eq!(core.body_feedback_available(), Some(false));
    let now = Instant::now();
    body.publish(Some(BodyObservation {
        first_observed: now,
        last_observed: now,
        angular_velocity_rad_per_s: [0.1, -0.2, 0.3],
        projected_gravity: [0.0, 0.0, -1.0],
        orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
    }))
    .unwrap();
    assert_eq!(core.body_feedback_available(), Some(true));

    let permit = ObservationPermit {
        uid,
        binding: core.observation_binding().to_owned(),
        feedback: false,
        receipts: false,
        body_feedback: true,
        standby_feedback: true,
        active: Mutex::new(true),
        capacity: NonZeroUsize::new(8).unwrap(),
        check_period: Duration::from_millis(5),
    };
    let (client, server) = UnixStream::pair().unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    thread::scope(|scope| {
        let worker = scope.spawn(|| core.serve_observations(server, &permit));
        let mut client = Client::from(client);
        assert!(matches!(
            client.next_observation().unwrap(),
            Observation::Started { .. }
        ));
        let mut observed_sample = None;
        for _ in 0..4 {
            if let Observation::BodyFeedback {
                sample: Some(sample),
                ..
            } = client.next_observation().unwrap()
            {
                observed_sample = Some(sample);
                break;
            }
        }
        let sample = observed_sample.expect("Expected live BodyFeedback in observation_only mode");
        assert_eq!(sample.angular_velocity_rad_per_s, [0.1, -0.2, 0.3]);
        assert_eq!(sample.projected_gravity, [0.0, 0.0, -1.0]);
        assert_eq!(sample.orientation_wxyz, Some([1.0, 0.0, 0.0, 0.0]));

        body.publish(None).unwrap();
        assert_eq!(core.body_feedback_available(), Some(false));
        let mut cleared = false;
        for _ in 0..4 {
            if matches!(
                client.next_observation().unwrap(),
                Observation::BodyFeedback { sample: None, .. }
            ) {
                cleared = true;
                break;
            }
        }
        assert!(cleared, "Expected BodyFeedback withdrawal frame");
        drop(client);
        worker.join().unwrap().unwrap();
    });
    assert!(state.operations.lock().unwrap().writes.is_empty());
    assert_eq!(core.drain().unwrap(), ManagedState::Drained);
    core.join_workers().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn powered_handoff_qualification_failure_resumes_predecessor_without_torque_cut() {
    struct RejectingHandoffActuation {
        attempts: Arc<AtomicUsize>,
    }

    impl BodyActuation<Body> for RejectingHandoffActuation {
        fn select_mode(
            &self,
            _body: &mut Body,
            _mode: Option<&str>,
            _end: Instant,
        ) -> io::Result<()> {
            Ok(())
        }

        fn prepare_actuation(
            &self,
            _body: &mut Body,
            _transaction: Transaction,
            _end: Instant,
            _phase: ActuationPhase,
        ) -> io::Result<()> {
            Ok(())
        }

        fn powered_source_ready(
            &self,
            _revocation: &DeviceState,
            _generation: u64,
            _stopped_velocity_rad_per_s: f64,
            _max_feedback_age: Duration,
        ) -> io::Result<bool> {
            Ok(true)
        }

        fn prepare_powered_handoff(
            &self,
            _body: &mut Body,
            _preparation: &PoweredHandoffPreparation,
            authorize: &dyn Fn() -> io::Result<()>,
            _mark_mutated: &dyn Fn(),
            _commit: &mut CommitPoweredHandoff<'_>,
        ) -> io::Result<u64> {
            self.attempts.fetch_add(1, Ordering::AcqRel);
            authorize()?;
            // Sleep longer than one 20 ms tick to prove paused qualification does not
            // trip MissingSlot when the predecessor resumes upright.
            thread::sleep(Duration::from_millis(60));
            authorize()?;
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "simulated pre-retag entry qualification rejection",
            ))
        }
    }

    let root = std::env::temp_dir().join(format!(
        "rc-powered-handoff-rollback-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let db_path = root.join("ledger.sqlite");
    let state = DeviceState::default();
    let attempts = Arc::new(AtomicUsize::new(0));
    let options = onboard_robot_control_core::BodyOptions::default()
        .with_body_observations(true)
        .with_actuation(RejectingHandoffActuation {
            attempts: Arc::clone(&attempts),
        });
    let (core, body) = open_with_options(&db_path, state.clone(), options);
    let stop_feed = Arc::new(AtomicBool::new(false));
    let feed_flag = Arc::clone(&stop_feed);
    let feed_body = Arc::clone(&body);
    let feeder = thread::spawn(move || {
        while !feed_flag.load(Ordering::Acquire) {
            let now = Instant::now();
            let _ = feed_body.publish(Some(BodyObservation {
                first_observed: now,
                last_observed: now,
                angular_velocity_rad_per_s: [0.0; 3],
                projected_gravity: [0.0, 0.0, -1.0],
                orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
            }));
            thread::sleep(Duration::from_millis(5));
        }
    });

    let pred_claim = ExecutionBinding {
        execution: "exec-pred".into(),
        ..execution_claim(BootTime::after(Duration::from_secs(10)).unwrap())
    };
    let succ_claim = ExecutionBinding {
        execution: "exec-succ".into(),
        ..execution_claim(BootTime::after(Duration::from_secs(10)).unwrap())
    };
    let (mut pred_client, pred_worker) = session_with_claim(&core, &pred_claim);
    let (mut succ_client, succ_worker) = session_with_claim(&core, &succ_claim);

    let (pred_id, pred_gen) = acquire_manual_mode(
        &mut pred_client,
        MODES[0],
        BootTime::after(Duration::from_secs(4)).unwrap(),
    );
    let enable = call(&mut pred_client, manual_enable(pred_id, 1));
    assert!(matches!(enable, Outcome::Submitted { .. }), "{enable:?}");
    let zero = call(
        &mut pred_client,
        manual_motion(pred_id, 2, manual_walk(MODES[0], 0.0)),
    );
    assert!(
        matches!(zero, Outcome::Pending | Outcome::ManualMotionAdopted(_)),
        "expected zero-velocity support acceptance, got {zero:?}"
    );
    wait(|| {
        let out = query(&mut pred_client, OperationKind::Submit, 2);
        matches!(out, Outcome::ManualMotionAdopted(_)).then_some(())
    });

    // Wait until predecessor reaches Supporting phase.
    wait(|| {
        let status = call(&mut pred_client, Request::QueryLocomotion { number: 1 });
        matches!(
            status,
            Outcome::ManualLocomotionStatus(view)
                if view.phase == onboard_robot_control_sdk::ManualLocomotionPhase::Supporting
        )
        .then_some(())
    });
    let writes_before = state.operations.lock().unwrap().writes.len();

    // Attempt a powered handoff whose pre-retag qualification fails.
    let handoff = call(
        &mut succ_client,
        Request::AcquireManualLocomotionHandoff {
            number: 1,
            binding: "fixture".into(),
            modes: vec![MODES[1].into()],
            resources: resources(),
            until: BootTime::after(Duration::from_secs(4)).unwrap(),
            predecessor: LocomotionPredecessor {
                grant: pred_id,
                device_generation: pred_gen,
            },
        },
    );
    assert!(
        matches!(&handoff, Outcome::Denied(reason) if reason.contains("simulated pre-retag entry qualification rejection")),
        "expected denied handoff, got {handoff:?}"
    );
    assert_eq!(attempts.load(Ordering::Acquire), 1);

    // Torque MUST stay enabled with ZERO revocations!
    {
        let ops = state.operations.lock().unwrap();
        assert!(
            ops.torque,
            "failed pre-retag handoff must NOT cut torque on upright predecessor"
        );
        assert_eq!(
            ops.revokes, 0,
            "failed pre-retag handoff must NOT revoke predecessor"
        );
    }

    // Predecessor must resume ticking cleanly and still accept manual velocity commands!
    thread::sleep(Duration::from_millis(80));
    let writes_after = state.operations.lock().unwrap().writes.len();
    assert!(
        writes_after > writes_before,
        "predecessor runner must resume ticking after failed handoff rollback ({writes_before} -> {writes_after})"
    );
    let follow_up = call(
        &mut pred_client,
        manual_motion(pred_id, 3, manual_walk(MODES[0], 0.1)),
    );
    assert!(
        matches!(
            follow_up,
            Outcome::Pending | Outcome::ManualMotionAdopted(_)
        ),
        "predecessor must remain active and accept commands after rollback, got {follow_up:?}"
    );
    wait(|| {
        let out = query(&mut pred_client, OperationKind::Submit, 3);
        matches!(out, Outcome::ManualMotionAdopted(_)).then_some(())
    });

    // Clean explicit release closes predecessor normally.
    let closed = call(
        &mut pred_client,
        Request::Release {
            number: 1,
            target: ReleaseTarget::Grant(pred_id),
        },
    );
    assert!(
        matches!(
            closed,
            Outcome::Closed {
                grant,
                handed_back: true,
                ..
            } if grant == pred_id
        ),
        "expected clean release after rollback test, got {closed:?}"
    );
    drop(succ_client);
    drop(pred_client);
    succ_worker.join().unwrap().unwrap();
    pred_worker.join().unwrap().unwrap();
    stop_feed.store(true, Ordering::Release);
    feeder.join().unwrap();
    assert_eq!(core.drain().unwrap(), ManagedState::Drained);
    core.join_workers().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn powered_handoff_succeeds_and_transfers_without_torque_cut() {
    struct AcceptingHandoffActuation {
        commits: Arc<AtomicUsize>,
    }

    impl BodyActuation<Body> for AcceptingHandoffActuation {
        fn select_mode(
            &self,
            _body: &mut Body,
            _mode: Option<&str>,
            _end: Instant,
        ) -> io::Result<()> {
            Ok(())
        }

        fn prepare_actuation(
            &self,
            _body: &mut Body,
            _transaction: Transaction,
            _end: Instant,
            _phase: ActuationPhase,
        ) -> io::Result<()> {
            Ok(())
        }

        fn powered_source_ready(
            &self,
            _revocation: &DeviceState,
            _generation: u64,
            _stopped_velocity_rad_per_s: f64,
            _max_feedback_age: Duration,
        ) -> io::Result<bool> {
            Ok(true)
        }

        fn prepare_powered_handoff(
            &self,
            body: &mut Body,
            preparation: &PoweredHandoffPreparation,
            authorize: &dyn Fn() -> io::Result<()>,
            _mark_mutated: &dyn Fn(),
            commit: &mut CommitPoweredHandoff<'_>,
        ) -> io::Result<u64> {
            authorize()?;
            let batch = body.read(preparation.end)?;
            let state: Box<dyn PolicyState> = Box::new(SequentialPolicyState(0));
            let next_generation = commit(batch, state, &mut |_valid_through| {
                let mut ops = body.state.operations.lock().unwrap();
                assert!(
                    ops.torque,
                    "hardware torque must remain enabled across physical retag"
                );
                assert_eq!(ops.generation, preparation.predecessor_generation);
                ops.generation += 1;
                Ok(ops.generation)
            })?;
            self.commits.fetch_add(1, Ordering::AcqRel);
            Ok(next_generation)
        }
    }

    let root =
        std::env::temp_dir().join(format!("rc-powered-handoff-success-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let db_path = root.join("ledger.sqlite");
    let state = DeviceState::default();
    let commits = Arc::new(AtomicUsize::new(0));
    let options = onboard_robot_control_core::BodyOptions::default()
        .with_body_observations(true)
        .with_actuation(AcceptingHandoffActuation {
            commits: Arc::clone(&commits),
        });
    let (core, body) = open_with_options(&db_path, state.clone(), options);
    let stop_feed = Arc::new(AtomicBool::new(false));
    let feed_flag = Arc::clone(&stop_feed);
    let feed_body = Arc::clone(&body);
    let feeder = thread::spawn(move || {
        while !feed_flag.load(Ordering::Acquire) {
            let now = Instant::now();
            let _ = feed_body.publish(Some(BodyObservation {
                first_observed: now,
                last_observed: now,
                angular_velocity_rad_per_s: [0.0; 3],
                projected_gravity: [0.0, 0.0, -1.0],
                orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
            }));
            thread::sleep(Duration::from_millis(5));
        }
    });

    let pred_claim = ExecutionBinding {
        execution: "exec-pred-ok".into(),
        ..execution_claim(BootTime::after(Duration::from_secs(10)).unwrap())
    };
    let succ_claim = ExecutionBinding {
        execution: "exec-succ-ok".into(),
        ..execution_claim(BootTime::after(Duration::from_secs(10)).unwrap())
    };
    let (mut pred_client, pred_worker) = session_with_claim(&core, &pred_claim);
    let (mut succ_client, succ_worker) = session_with_claim(&core, &succ_claim);

    let (pred_id, pred_gen) = acquire_manual_mode(
        &mut pred_client,
        MODES[0],
        BootTime::after(Duration::from_secs(4)).unwrap(),
    );
    let enable = call(&mut pred_client, manual_enable(pred_id, 1));
    assert!(matches!(enable, Outcome::Submitted { .. }), "{enable:?}");
    let zero = call(
        &mut pred_client,
        manual_motion(pred_id, 2, manual_walk(MODES[0], 0.0)),
    );
    assert!(
        matches!(zero, Outcome::Pending | Outcome::ManualMotionAdopted(_)),
        "expected zero-velocity support acceptance, got {zero:?}"
    );
    wait(|| {
        let out = query(&mut pred_client, OperationKind::Submit, 2);
        matches!(out, Outcome::ManualMotionAdopted(_)).then_some(())
    });
    wait(|| {
        let status = call(&mut pred_client, Request::QueryLocomotion { number: 1 });
        matches!(
            status,
            Outcome::ManualLocomotionStatus(view)
                if view.phase == onboard_robot_control_sdk::ManualLocomotionPhase::Supporting
        )
        .then_some(())
    });

    let handoff = call(
        &mut succ_client,
        Request::AcquireManualLocomotionHandoff {
            number: 1,
            binding: "fixture".into(),
            modes: vec![MODES[2].into()],
            resources: resources(),
            until: BootTime::after(Duration::from_secs(4)).unwrap(),
            predecessor: LocomotionPredecessor {
                grant: pred_id,
                device_generation: pred_gen,
            },
        },
    );
    let (succ_id, succ_gen) = match handoff {
        Outcome::ManualLocomotionGranted {
            grant,
            device_generation,
            ..
        } => (grant, device_generation),
        other => panic!("expected succeeding powered handoff grant, got {other:?}"),
    };
    assert_eq!(commits.load(Ordering::Acquire), 1);
    assert_eq!(succ_gen, pred_gen + 1);

    // Torque stayed ON with ZERO revocations across the entire live transfer.
    {
        let ops = state.operations.lock().unwrap();
        assert!(ops.torque, "succeeding powered handoff must keep torque ON");
        assert_eq!(ops.revokes, 0, "succeeding powered handoff must NOT revoke");
    }

    // Successor immediately accepts manual motion on the new generation.
    let succ_motion = call(
        &mut succ_client,
        manual_motion(succ_id, 2, manual_walk(MODES[2], 0.0)),
    );
    assert!(
        matches!(
            succ_motion,
            Outcome::Pending | Outcome::ManualMotionAdopted(_)
        ),
        "expected successor manual motion acceptance, got {succ_motion:?}"
    );
    wait(|| {
        let out = query(&mut succ_client, OperationKind::Submit, 2);
        matches!(out, Outcome::ManualMotionAdopted(_)).then_some(())
    });

    let closed = call(
        &mut succ_client,
        Request::Release {
            number: 1,
            target: ReleaseTarget::Grant(succ_id),
        },
    );
    assert!(
        matches!(
            closed,
            Outcome::Closed {
                grant,
                handed_back: true,
                ..
            } if grant == succ_id
        ),
        "expected clean release of handoff successor, got {closed:?}"
    );
    drop(succ_client);
    drop(pred_client);
    succ_worker.join().unwrap().unwrap();
    pred_worker.join().unwrap().unwrap();
    stop_feed.store(true, Ordering::Release);
    feeder.join().unwrap();
    assert_eq!(core.drain().unwrap(), ManagedState::Drained);
    core.join_workers().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn powered_handoff_failed_retag_protects_predecessor_without_resuming() {
    struct FailingRetagActuation;

    impl BodyActuation<Body> for FailingRetagActuation {
        fn select_mode(
            &self,
            _body: &mut Body,
            _mode: Option<&str>,
            _end: Instant,
        ) -> io::Result<()> {
            Ok(())
        }

        fn prepare_actuation(
            &self,
            _body: &mut Body,
            _transaction: Transaction,
            _end: Instant,
            _phase: ActuationPhase,
        ) -> io::Result<()> {
            Ok(())
        }

        fn powered_source_ready(
            &self,
            _revocation: &DeviceState,
            _generation: u64,
            _stopped_velocity_rad_per_s: f64,
            _max_feedback_age: Duration,
        ) -> io::Result<bool> {
            Ok(true)
        }

        fn prepare_powered_handoff(
            &self,
            body: &mut Body,
            preparation: &PoweredHandoffPreparation,
            authorize: &dyn Fn() -> io::Result<()>,
            _mark_mutated: &dyn Fn(),
            commit: &mut CommitPoweredHandoff<'_>,
        ) -> io::Result<u64> {
            authorize()?;
            let batch = body.read(preparation.end)?;
            let state: Box<dyn PolicyState> = Box::new(SequentialPolicyState(0));
            commit(batch, state, &mut |_valid_through| {
                // Simulate a physical retag that partially mutates actuator state (or
                // advances hardware generation) and then fails before returning to Core.
                let mut ops = body.state.operations.lock().unwrap();
                ops.generation += 1;
                Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "partial physical retag write timed out",
                ))
            })
        }
    }

    let root = std::env::temp_dir().join(format!(
        "rc-powered-handoff-failed-retag-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let db_path = root.join("ledger.sqlite");
    let state = DeviceState::default();
    state.operations.lock().unwrap().strict_generation_match = true;
    let options = onboard_robot_control_core::BodyOptions::default()
        .with_body_observations(true)
        .with_actuation(FailingRetagActuation);
    let (core, body) = open_with_options(&db_path, state.clone(), options);
    let stop_feed = Arc::new(AtomicBool::new(false));
    let feed_flag = Arc::clone(&stop_feed);
    let feed_body = Arc::clone(&body);
    let feeder = thread::spawn(move || {
        while !feed_flag.load(Ordering::Acquire) {
            let now = Instant::now();
            let _ = feed_body.publish(Some(BodyObservation {
                first_observed: now,
                last_observed: now,
                angular_velocity_rad_per_s: [0.0; 3],
                projected_gravity: [0.0, 0.0, -1.0],
                orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
            }));
            thread::sleep(Duration::from_millis(5));
        }
    });

    let pred_claim = ExecutionBinding {
        execution: "exec-pred-retag-fail".into(),
        ..execution_claim(BootTime::after(Duration::from_secs(10)).unwrap())
    };
    let succ_claim = ExecutionBinding {
        execution: "exec-succ-retag-fail".into(),
        ..execution_claim(BootTime::after(Duration::from_secs(10)).unwrap())
    };
    let (mut pred_client, pred_worker) = session_with_claim(&core, &pred_claim);
    let (mut succ_client, succ_worker) = session_with_claim(&core, &succ_claim);

    let (pred_id, pred_gen) = acquire_manual_mode(
        &mut pred_client,
        MODES[0],
        BootTime::after(Duration::from_secs(4)).unwrap(),
    );
    let enable = call(&mut pred_client, manual_enable(pred_id, 1));
    assert!(matches!(enable, Outcome::Submitted { .. }), "{enable:?}");
    let zero = call(
        &mut pred_client,
        manual_motion(pred_id, 2, manual_walk(MODES[0], 0.0)),
    );
    assert!(matches!(
        zero,
        Outcome::Pending | Outcome::ManualMotionAdopted(_)
    ));
    wait(|| {
        let out = query(&mut pred_client, OperationKind::Submit, 2);
        matches!(out, Outcome::ManualMotionAdopted(_)).then_some(())
    });
    wait(|| {
        let status = call(&mut pred_client, Request::QueryLocomotion { number: 1 });
        matches!(
            status,
            Outcome::ManualLocomotionStatus(view)
                if view.phase == onboard_robot_control_sdk::ManualLocomotionPhase::Supporting
        )
        .then_some(())
    });

    let handoff = call(
        &mut succ_client,
        Request::AcquireManualLocomotionHandoff {
            number: 1,
            binding: "fixture".into(),
            modes: vec![MODES[1].into()],
            resources: resources(),
            until: BootTime::after(Duration::from_secs(4)).unwrap(),
            predecessor: LocomotionPredecessor {
                grant: pred_id,
                device_generation: pred_gen,
            },
        },
    );
    assert!(
        matches!(&handoff, Outcome::Denied(reason) if reason.contains("partial physical retag write timed out")),
        "expected denied handoff after failed retag, got {handoff:?}"
    );

    // Failed retag MUST NOT resume predecessor: torque must be disabled via full-body
    // InterruptedHandoff protection (falling back to candidate successor generation).
    {
        let ops = state.operations.lock().unwrap();
        assert!(
            !ops.torque,
            "failed physical retag must disable torque instead of resuming predecessor"
        );
        assert!(
            ops.revokes > 0,
            "failed physical retag must invoke hardware revocation"
        );
        assert_eq!(
            ops.revoke_all_attempts,
            vec![pred_gen, pred_gen + 1],
            "interrupted handoff protection must try predecessor then candidate successor generation"
        );
    }

    // Predecessor grant must now be closed and reject any further motion commands.
    let follow_up = call(
        &mut pred_client,
        manual_motion(pred_id, 3, manual_walk(MODES[0], 0.1)),
    );
    assert!(
        matches!(follow_up, Outcome::Denied(_)),
        "predecessor must not accept commands after failed physical retag, got {follow_up:?}"
    );

    drop(succ_client);
    drop(pred_client);
    succ_worker.join().unwrap().unwrap();
    pred_worker.join().unwrap().unwrap();
    stop_feed.store(true, Ordering::Release);
    feeder.join().unwrap();
    assert_eq!(core.drain().unwrap(), ManagedState::Drained);
    core.join_workers().unwrap();
    std::fs::remove_dir_all(root).unwrap();
}
