// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_hardware_sdk::{
    Adoption, CommandBackend, Generation, HardwareBackend, Transaction, Transmission,
    joint::{
        AxisReceipt, Batch, Binding, Command as JointCommand, Control as JointControl, Fault,
        FaultKind, Feedback, Receipt as JointReceipt, Revocation as JointRevocation,
    },
};
use onboard_robot_control_runtime::{
    BodyDynamics, BodyFeedback, BodyStopTime, CommitPoweredHandoff, JointRange,
    PoweredHandoffPreparation, ResetProgress, SimulationObservations,
};
use onboard_robot_control_sdk::{ActuationPhase, BodyObservation, BootTime, monotonic_ns};
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Write},
    num::NonZeroUsize,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::motion::{Capture, Completed};
use crate::motion_witness;
use crate::plant::{CycleTiming, Plant, Pose, Sample};
use crate::substep_trace::SubstepTrace;

const IDLE_POSE_PERIOD: Duration = Duration::from_millis(100);

struct Writer {
    generation: u64,
    scope: Vec<usize>,
    closing: bool,
}

#[derive(serde::Serialize)]
struct HandoffWindow {
    phase: &'static str,
    first_step: u64,
    last_step: u64,
    sampled_at_ns: u64,
    duration_us: u128,
    remaining_us: u128,
    min_position_margin_rad: Option<f64>,
    min_speed_margin_rad_s: f64,
}

struct PassiveClock {
    stopped_generation: Option<u64>,
    next: Instant,
}

struct Device {
    plant: Plant,
    sample: Option<Arc<Sample>>,
    passive: Option<PassiveClock>,
    powered_until: Option<Instant>,
    fenced: Option<Fenced>,
    fault: Option<io::Error>,
    stopping: bool,
}

struct Fenced {
    generation: u64,
    reset: bool,
}

struct Shared {
    timestep: Duration,
    observation_period: Duration,
    observations: SimulationObservations,
    device: Mutex<Device>,
    changed: SampleChange,
    writer: Mutex<Option<Writer>>,
    event_log: mpsc::SyncSender<serde_json::Value>,
    capture: Option<Arc<Capture>>,
}

// Wait on a lock the solver never holds. Exchanging the device guard
// for the wake guard keeps the condition check and waiter registration
// ordered with notifications from writers holding the device.
#[derive(Default)]
struct SampleChange {
    gate: Mutex<()>,
    wake: Condvar,
}

impl SampleChange {
    fn wait(&self, device: MutexGuard<'_, Device>, deadline: Option<Instant>) {
        let mut gate = self.gate.lock();
        drop(device);
        if let Some(deadline) = deadline {
            self.wake.wait_until(&mut gate, deadline);
        } else {
            self.wake.wait(&mut gate);
        }
    }

    fn notify(&self) {
        let _gate = self.gate.lock();
        self.wake.notify_all();
    }
}

#[derive(Clone)]
pub struct Revocation(Arc<Shared>);

struct Cycle {
    transaction: Transaction,
    deadline: Instant,
    context: Vec<usize>,
    batch: Arc<Batch>,
    sample: Arc<Sample>,
    actuation: ActuationPhase,
}

enum JointFeedbackSource {
    Encoder,
    Physical,
}

enum Targets {
    Hold(Vec<f64>),
    Positions(Vec<f64>),
}

struct Original {
    deadline: Instant,
    command: JointCommand,
    receipt: JointReceipt,
}

pub struct Body {
    pub(super) entry_policies: BTreeMap<String, Arc<crate::locomotion::LocomotionPolicy>>,
    run_binding: String,
    startup_deadline: Instant,
    trace: Option<SubstepTrace>,
    trace_pending: Option<(Transaction, Arc<Sample>)>,
    revocation: Revocation,
    passive_worker: Option<JoinHandle<()>>,
    binding: Arc<Binding>,
    feedback_limit_margin_rad: f64,
    body: Option<BodyFeedback>,
    last_body_sample: Option<Instant>,
    cycle: Option<Cycle>,
    originals: BTreeMap<Transaction, Original>,
    retired_through: Option<u64>,
    receipt_capacity: usize,
    generation: u64,
}

fn device_before(shared: &Shared, deadline: Instant) -> io::Result<MutexGuard<'_, Device>> {
    before(deadline)?;
    shared
        .device
        .try_lock_until(deadline)
        .ok_or_else(|| io::ErrorKind::TimedOut.into())
}

fn before(deadline: Instant) -> io::Result<()> {
    if Instant::now() >= deadline {
        return Err(io::ErrorKind::TimedOut.into());
    }
    Ok(())
}

fn conflict() -> io::Error {
    io::Error::new(
        io::ErrorKind::AlreadyExists,
        "Original number is already bound",
    )
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

// Called only when returning an error. Report the binding's joint names and
// limits for the worst measured position and speed in this feedback domain.
fn handoff_feedback(
    preparation: &PoweredHandoffPreparation,
    positions: &[f64],
    velocities: &[f64],
) -> String {
    let axes = &preparation.axes;
    let position_error = |i: usize| (positions[i] - axes[i].position_rad).abs();
    let ratio = |i: usize| position_error(i) / axes[i].tolerance_rad;
    let Some(i) = (0..axes.len()).max_by(|&a, &b| ratio(a).total_cmp(&ratio(b))) else {
        return "empty scope".into();
    };
    let v = (0..axes.len())
        .max_by(|&a, &b| velocities[a].abs().total_cmp(&velocities[b].abs()))
        .unwrap();
    format!(
        "{} position error {:.6}/{:.6} rad, {} speed {:.6}/{:.6} rad/s",
        axes[i].joint,
        position_error(i),
        axes[i].tolerance_rad,
        axes[v].joint,
        velocities[v].abs(),
        preparation.stopped_velocity_rad_per_s,
    )
}

impl Shared {
    fn run_passive(&self) {
        let mut next_idle_pose = Instant::now();
        let mut next_standby_body = next_idle_pose;
        loop {
            let mut device = self.device.lock();
            if device.stopping {
                return;
            }
            let started = Instant::now();
            let next = device.passive.as_ref().map(|clock| clock.next);
            if let Some(end) = device.powered_until
                && (started >= end
                    || device.fault.is_some()
                    || (next.is_some_and(|due| started >= due)
                        && !device.plant.powered_handoff_supported().unwrap_or(false)))
            {
                device.passive = None;
                device.sample = None;
                match device.plant.disable() {
                    Ok(()) => {
                        device.powered_until = None;
                        device.fault.get_or_insert_with(|| {
                            io::Error::new(
                                io::ErrorKind::TimedOut,
                                "Prepared powered support expired or was lost",
                            )
                        });
                        self.changed.notify();
                    }
                    Err(error) => {
                        // No physics step or transfer may proceed. Keep the original
                        // cutoff armed until the plant confirms removal of control.
                        device.fault.get_or_insert(error);
                        self.changed.notify();
                        drop(device);
                        thread::sleep(self.timestep);
                    }
                }
                continue;
            }
            let idle = self.writer.lock().is_none();
            if idle && started >= next_standby_body && next.is_none_or(|next| started < next) {
                next_standby_body = started + self.observation_period;
                drop(device);
                // The callback takes the ordinary Body owner before Device.
                if self
                    .observations
                    .read()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|read| (read.refresh_standby_body)())
                {
                    next_idle_pose = started + IDLE_POSE_PERIOD;
                }
                continue;
            }
            let Some(next) = next else {
                if device.fault.is_some() || !device.plant.publishes_pose() || !idle {
                    self.changed.wait(device, idle.then_some(next_standby_body));
                } else if started < next_idle_pose {
                    self.changed
                        .wait(device, Some(next_idle_pose.min(next_standby_body)));
                } else {
                    // Publish a real idle pose without advancing physics or
                    // replacing the feedback used by Control.
                    let _ = device.plant.sample();
                    next_idle_pose = started + IDLE_POSE_PERIOD;
                    MutexGuard::unlock_fair(device);
                }
                continue;
            };
            if started < next {
                let wake = device.powered_until.map_or(next, |end| next.min(end));
                self.changed.wait(
                    device,
                    Some(if idle {
                        wake.min(next_standby_body)
                    } else {
                        wake
                    }),
                );
                continue;
            }
            match device.plant.advance_passive() {
                Ok(sample) => {
                    let sample = Arc::new(sample);
                    let clock = device.passive.as_mut().expect("Locked passive clock");
                    if let (Some(capture), Some(generation)) =
                        (&self.capture, clock.stopped_generation)
                    {
                        capture.stop.record(generation, &sample);
                    }
                    // Start no faster than the physics timestep. A late wake
                    // shifts the next deadline without replaying missed ticks.
                    clock.next = started + self.timestep;
                    device.sample = Some(sample);
                }
                Err(error) => {
                    device.fault = Some(error);
                    device.sample = None;
                    device.passive = None;
                }
            }
            self.changed.notify();
            MutexGuard::unlock_fair(device);
        }
    }

    fn observed(&self, deadline: Instant, requested_at: Instant) -> io::Result<Arc<Sample>> {
        loop {
            let device = self.available_device(deadline)?;
            if let Some(sample) = &device.sample
                && (device.passive.is_none() || sample.observed >= requested_at)
            {
                return Ok(Arc::clone(sample));
            }
            if device.passive.is_none() {
                return device.plant.sample().map(Arc::new);
            }
            // Passive reads may wait for the clock's next sample. Their
            // deadlines and arrival order cannot advance that clock.
            self.changed.wait(device, Some(deadline));
        }
    }

    fn active(&self, generation: u64) -> bool {
        self.writer
            .lock()
            .as_ref()
            .is_some_and(|writer| writer.generation == generation && !writer.closing)
    }

    fn available_device(&self, deadline: Instant) -> io::Result<MutexGuard<'_, Device>> {
        let device = device_before(self, deadline)?;
        if let Some(fault) = &device.fault {
            return Err(io::Error::new(fault.kind(), fault.to_string()));
        }
        before(deadline)?;
        Ok(device)
    }

    fn advance(
        &self,
        device: &mut Device,
        transaction: Transaction,
        initial: Pose,
        scope: &[usize],
        (positions, actuation): (&[f64], ActuationPhase),
        timing: &mut CycleTiming,
    ) -> io::Result<Instant> {
        let deadline = timing.deadline();
        let support_end = device.powered_until;
        let authorize = |timing: &mut CycleTiming| {
            if !self.active(transaction.generation.get()) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let now = Instant::now();
            if now >= deadline {
                timing.deadline_missed(now);
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "MuJoCo physics exceeded the original Control deadline",
                ));
            }
            if support_end.is_some_and(|end| now >= end) {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Prepared powered support expired before successor adoption",
                ));
            }
            Ok(())
        };
        let started_ns = monotonic_ns();
        let (latched_at, sample) =
            device
                .plant
                .advance(transaction, scope, positions, actuation, authorize, timing)?;
        authorize(timing)?;
        if let Some(capture) = &self.capture {
            capture.record(
                transaction,
                Completed {
                    initial,
                    pose: sample.pose,
                    started_ns,
                    sampled_ns: sample.ns,
                    sampled_at_ms: sample.sampled_at_boottime_ms,
                },
            );
        }
        device.sample = Some(Arc::new(sample));
        Ok(latched_at)
    }
}

impl Revocation {
    pub fn powered_source_ready(
        &self,
        generation: u64,
        stopped_velocity_rad_per_s: f64,
        maximum_age: Duration,
    ) -> io::Result<bool> {
        let shared = &self.0;
        let Some(device) = shared.device.try_lock() else {
            return Ok(false);
        };
        let Some(writer) = shared.writer.try_lock() else {
            return Ok(false);
        };
        let active = writer
            .as_ref()
            .filter(|writer| writer.generation == generation && !writer.closing)
            .ok_or(io::ErrorKind::PermissionDenied)?;
        Ok(device.sample.as_ref().is_some_and(|sample| {
            sample.observed.elapsed() < maximum_age
                && active.scope.iter().all(|&axis| {
                    sample.enabled[axis]
                        && sample.velocities[axis].is_finite()
                        && sample.velocities[axis].abs() <= stopped_velocity_rad_per_s
                })
        }))
    }
}

impl JointRevocation for Revocation {
    fn revoke(&self, generation: Generation, deadline: Instant) -> io::Result<()> {
        self.revoke_all(generation, deadline)
    }

    fn revoke_all(&self, generation: Generation, deadline: Instant) -> io::Result<()> {
        let generation = generation.get();
        let stop_started_ns = monotonic_ns();
        let record_motion = {
            let mut writer = self.0.writer.lock();
            let Some(writer) = writer
                .as_mut()
                .filter(|writer| writer.generation == generation)
            else {
                return Err(io::ErrorKind::PermissionDenied.into());
            };
            writer.closing = true;
            writer.scope.len() > 1
        };
        before(deadline)?;
        let mut device = device_before(&self.0, deadline)?;
        if self
            .0
            .writer
            .lock()
            .as_ref()
            .is_none_or(|writer| writer.generation != generation)
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        if device
            .passive
            .as_ref()
            .is_none_or(|clock| clock.stopped_generation != Some(generation))
        {
            let stop = self
                .0
                .capture
                .as_ref()
                .filter(|_| record_motion)
                .and_then(|capture| {
                    let deadline_ns = motion_witness::deadline_ns(deadline)?;
                    Some((capture, deadline_ns))
                });
            device.plant.disable()?;
            device.powered_until = None;
            device.fenced = Some(Fenced {
                generation,
                reset: false,
            });
            if let Some((capture, deadline_ns)) = stop {
                capture
                    .stop
                    .start(generation, stop_started_ns, monotonic_ns(), deadline_ns);
            }
            device.sample = None;
            if device
                .fault
                .as_ref()
                .is_some_and(|error| error.kind() == io::ErrorKind::TimedOut)
            {
                // A missed slot invalidates its motion. Fresh passive observation
                // remains available after the writer has been fenced.
                device.fault = None;
            }
            if device.fault.is_none() {
                let next = device
                    .passive
                    .as_ref()
                    .map_or_else(|| Instant::now() + self.0.timestep, |clock| clock.next);
                device.passive = Some(PassiveClock {
                    stopped_generation: Some(generation),
                    next,
                });
                self.0.changed.notify();
            }
        }
        before(deadline)?;
        *self.0.writer.lock() = None;
        Ok(())
    }
}

impl Revocation {
    pub fn reset_cancel(
        &self,
        generation: u64,
        protection_end: Instant,
        progress: &mut ResetProgress,
        authorize_reset: &mut dyn FnMut() -> io::Result<Instant>,
    ) -> io::Result<()> {
        if !progress.fenced {
            self.revoke_all(Generation(generation), protection_end)?;
            progress.fenced = true;
        }
        let reset_end = authorize_reset()?;
        let shared = &self.0;
        let mut device = device_before(shared, reset_end)?;
        // A new acquisition invalidates the previous fence while holding
        // this same device lock. The old generation then has no reset path.
        let Some(previous) = device
            .fenced
            .as_ref()
            .filter(|fence| fence.generation == generation)
        else {
            return Err(io::ErrorKind::PermissionDenied.into());
        };
        if shared.writer.lock().is_some() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        if previous.reset {
            return Ok(());
        }
        before(reset_end)?;
        let result = device.plant.apply_reset_pose(
            generation,
            None,
            reset_end,
            &mut progress.started,
            |started| {
                *started = true;
                Ok(())
            },
            |event| {
                let _ = shared.event_log.try_send(event);
            },
        );
        match result {
            Ok(sample) => {
                device.fenced.as_mut().unwrap().reset = true;
                device.passive = None;
                device.fault = None;
                device.sample = Some(Arc::new(sample));
            }
            Err(error) if error.kind() == io::ErrorKind::TimedOut => return Err(error),
            Err(error) => {
                device.passive = None;
                device.sample = None;
                device.fault = Some(io::Error::new(error.kind(), error.to_string()));
                shared.changed.notify();
                return Err(error);
            }
        }
        shared.changed.notify();
        Ok(())
    }
}

pub struct BodyInit {
    pub run_binding: String,
    pub startup_deadline: Instant,
    pub observation_period: Duration,
    pub feedback_limit_margin_rad: f64,
    pub receipt_capacity: NonZeroUsize,
    pub capture: Option<Arc<Capture>>,
    pub observer_cpus: Option<rustix::thread::CpuSet>,
}

impl Body {
    pub fn new(
        plant: Plant,
        binding: Binding,
        body: Option<BodyFeedback>,
        init: BodyInit,
    ) -> io::Result<Self> {
        let BodyInit {
            run_binding,
            startup_deadline,
            observation_period,
            feedback_limit_margin_rad,
            receipt_capacity,
            capture,
            observer_cpus,
        } = init;
        if plant.timestep.is_zero() {
            return Err(invalid("MuJoCo physics timestep must be positive"));
        }
        // A slow or unavailable log sink must not hold the device lock or
        // turn a successful physical reset into a failed admission.
        // Queue at most the two frame copies of a handback. The physical
        // snapshots have already been published to the observation source.
        // Dropping the senders closes this diagnostic worker. Shutdown
        // never joins a thread that could be blocked writing to stderr.
        let (event_log, events) = mpsc::sync_channel::<serde_json::Value>(2);
        crate::observer::spawn("mujoco-event-log", observer_cpus, move || {
            for event in events {
                let _ = writeln!(io::stderr().lock(), "{event}");
            }
        })?;
        let observations = plant.observations().unwrap_or_default();
        let shared = Arc::new(Shared {
            timestep: plant.timestep,
            observation_period: observation_period.max(plant.timestep),
            observations,
            device: Mutex::new(Device {
                plant,
                sample: None,
                passive: None,
                powered_until: None,
                fenced: None,
                fault: None,
                stopping: false,
            }),
            changed: SampleChange::default(),
            writer: Mutex::new(None),
            event_log,
            capture,
        });
        let device = Arc::clone(&shared);
        let passive_worker = thread::Builder::new()
            .name("mujoco-passive".into())
            .spawn(move || device.run_passive())?;
        Ok(Self {
            run_binding,
            startup_deadline,
            trace: None,
            trace_pending: None,
            entry_policies: BTreeMap::new(),
            revocation: Revocation(shared),
            passive_worker: Some(passive_worker),
            binding: Arc::new(binding),
            feedback_limit_margin_rad,
            body,
            last_body_sample: None,
            cycle: None,
            originals: BTreeMap::new(),
            retired_through: None,
            receipt_capacity: receipt_capacity.get(),
            generation: monotonic_ns(),
        })
    }

    pub fn verify_fresh_world(&self, binding: &str) -> io::Result<Instant> {
        let shared = &self.revocation.0;
        let deadline = self.startup_deadline;
        let device = device_before(shared, deadline)?;
        if self.run_binding != binding
            || shared.writer.lock().is_some()
            || device.fenced.is_some()
            || device.passive.is_some()
            || device.fault.is_some()
            || device.stopping
        {
            return Err(invalid(
                "The new simulation world is not independently available",
            ));
        }
        device.plant.verify_fresh_world(deadline)?;
        before(deadline)?;
        Ok(deadline)
    }

    pub fn enable_substep_trace(&mut self, trace: SubstepTrace) -> io::Result<()> {
        self.revocation
            .0
            .device
            .lock()
            .plant
            .enable_target_trace()?;
        self.trace = Some(trace);
        Ok(())
    }

    pub fn capture_confirmation(&mut self, receipt: &JointReceipt, adopted_at: BootTime) {
        if let Some(trace) = &mut self.trace
            && let Some((transaction, input)) = self.trace_pending.take()
            && transaction == receipt.transaction
        {
            trace.confirm(receipt, adopted_at, &input);
        }
    }

    pub fn observations(&self) -> SimulationObservations {
        Arc::clone(&self.revocation.0.observations)
    }

    pub fn prepare_powered_handoff(
        &mut self,
        preparation: &PoweredHandoffPreparation,
        authorize: &dyn Fn() -> io::Result<()>,
        commit: &mut CommitPoweredHandoff<'_>,
    ) -> io::Result<u64> {
        let shared = Arc::clone(&self.revocation.0);
        let start = Instant::now();
        let generation = preparation.predecessor_generation;
        let scope = self.active(generation)?;
        if scope.len() != preparation.axes.len()
            || scope.iter().enumerate().any(|(index, &axis)| {
                axis != index || self.binding.joints[axis].name != preparation.axes[index].joint
            })
        {
            return Err(invalid(
                "Powered handoff entry must cover the original locomotion scope",
            ));
        }
        let goal: Vec<f64> = preparation.axes.iter().map(|a| a.position_rad).collect();
        let limits: Vec<[f64; 2]> = preparation.axes.iter().map(|a| a.limits_rad).collect();
        let check = || -> io::Result<()> {
            before(preparation.end)?;
            authorize()?;
            if !shared.active(generation) {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            Ok(())
        };
        check()?;
        let mut device = shared.available_device(preparation.end)?;
        let source = device.plant.powered_handoff_targets()?;
        if source.len() != scope.len() {
            return Err(invalid(
                "Powered handoff source has a different joint scope",
            ));
        }
        let mut frame = device.plant.sample()?;
        let policy = self
            .entry_policies
            .get(&preparation.next_mode)
            .ok_or_else(|| invalid("Powered handoff requires a bound policy"))?;
        let hold_targets = policy.entry_hold_targets()?;
        if hold_targets.len() != scope.len() {
            return Err(invalid("Powered handoff requires bound holding targets"));
        }

        let spec = HandoffSpec {
            scope: &scope,
            source: &source,
            hold_targets: &hold_targets,
            goal: &goal,
            limits: &limits,
            preparation,
            timestep: shared.timestep,
            integral_step: shared.timestep.as_secs_f64() / HANDOFF_RAMP.as_secs_f64(),
        };
        let mut phase = HandoffPhase::SourceSettling;
        let mut tracker = StopWindowTracker::default();
        let mut target = source.clone();
        let mut last_command_frame = None;
        let mut confirmations = Vec::with_capacity(3);
        let mut due = start + shared.timestep;

        let prepared = (|| -> io::Result<_> {
            loop {
                check()?;
                if !device.plant.powered_handoff_supported()? {
                    return Err(invalid("Powered handoff lost real ground support"));
                }
                self.validate_handoff_feedback(
                    &frame,
                    &scope,
                    &limits,
                    preparation.feedback_limit_margin_rad,
                )?;
                let (encoder_positions, _) = frame.joint_feedback();
                let elapsed = phase.ramp_elapsed(frame.pose.step, shared.timestep)?;
                let ready = phase.sample_ready(&frame, &spec, elapsed);
                tracker.observe_gap(frame.observed, preparation.stop_confirmation.max_sample_gap);
                if let Some(window) = tracker.update(ready, &phase, &frame, &spec)? {
                    confirmations.push(window);
                    match std::mem::replace(&mut phase, HandoffPhase::SourceSettling) {
                        HandoffPhase::SourceSettling => {
                            let from = scope
                                .iter()
                                .map(|&axis| {
                                    (encoder_positions[axis] + frame.positions[axis]) * 0.5
                                })
                                .collect();
                            phase = HandoffPhase::EntryRamp {
                                ramp_since: frame.pose.step,
                                from,
                                bias: vec![0.0; scope.len()],
                            };
                            tracker.reset_window();
                        }
                        HandoffPhase::EntryRamp {
                            ramp_since,
                            from,
                            bias,
                        } => {
                            let delay_steps = device
                                .plant
                                .select_powered_handoff_mode(&preparation.next_mode, check)?;
                            phase = HandoffPhase::ReceiverConfirm {
                                ramp_since,
                                from,
                                bias,
                                delay_steps,
                                held_since: None,
                            };
                            tracker.reset_window();
                        }
                        done @ HandoffPhase::ReceiverConfirm { .. } => {
                            phase = done;
                            return Ok(device);
                        }
                    }
                }
                phase.compute_targets(&mut target, &frame, &spec, elapsed);
                drop(device);
                if let Some(remaining) = due
                    .min(preparation.end)
                    .checked_duration_since(Instant::now())
                {
                    thread::sleep(remaining);
                }
                check()?;
                device = shared.available_device(preparation.end)?;
                let (started, sample) =
                    device.plant.powered_handoff_step(&target, &limits, check)?;
                // Space actual step starts. A late start shifts the grid, while
                // physics and feedback consume time within the current step.
                due = started + shared.timestep;
                last_command_frame = Some(std::mem::replace(&mut frame, sample));
            }
        })();
        // Publish qualification times once per handoff without blocking the
        // physics owner on an observer or formatting inside each sample.
        let _ = shared.event_log.try_send(serde_json::json!({
            "event": "powered_handoff_windows", "predecessor_generation": generation,
            "next_mode": preparation.next_mode, "windows": confirmations,
        }));
        let mut device = prepared.map_err(|error| {
            let phase_name = phase.diagnostic_label(frame.pose.step, shared.timestep);
            let (encoder_positions, encoder_velocities) = frame.joint_feedback();
            let physical = handoff_feedback(preparation, &frame.positions, &frame.velocities);
            let encoder = handoff_feedback(preparation, encoder_positions, encoder_velocities);
            io::Error::new(
                error.kind(),
                format!(
                    "{error} during {phase_name} at sample {} ns, step {}, ramp start {:?}, \
                 stop window start {:?}; physical [{physical}], encoder [{encoder}]",
                    frame.ns,
                    frame.pose.step,
                    phase.ramp_since(),
                    tracker.since,
                ),
            )
        })?;
        let sent =
            last_command_frame.ok_or_else(|| invalid("Missing powered preparation command"))?;
        let (_, velocities) = sent.joint_feedback();
        let state = policy.powered_state(
            &device.plant.powered_handoff_targets()?,
            &velocities[..scope.len()],
        )?;
        let sample = Arc::new(frame);
        device.sample = Some(Arc::clone(&sample));
        device.powered_until = Some(preparation.end);
        device.passive = Some(PassiveClock {
            stopped_generation: None,
            next: Instant::now() + shared.timestep,
        });
        shared.changed.notify();
        // Keep the final receiver frame current through policy qualification and
        // retag. The passive clock resumes this same support after the transfer.
        self.publish_body(&sample)?;
        let batch = self.feedback_batch(&sample, |_| true, JointFeedbackSource::Encoder);
        commit(batch, state, &mut |valid_through| {
            let mut writer = shared.writer.lock();
            let active = writer
                .as_mut()
                .filter(|writer| writer.generation == generation && !writer.closing)
                .ok_or(io::ErrorKind::PermissionDenied)?;
            before(preparation.end.min(valid_through))?;
            let generation = self
                .generation
                .checked_add(1)
                .ok_or_else(|| io::Error::other("Writer generation exhausted"))?;
            self.generation = generation;
            active.generation = generation;
            device.fenced = None;
            self.cycle = None;
            self.retired_through = None;
            Ok(generation)
        })
    }

    fn validate_handoff_feedback(
        &self,
        frame: &Sample,
        scope: &[usize],
        limits: &[[f64; 2]],
        feedback_limit_margin_rad: f64,
    ) -> io::Result<()> {
        validate_handoff_feedback_for_binding(
            &self.binding,
            frame,
            scope,
            limits,
            feedback_limit_margin_rad,
        )
    }

    pub fn reset_idle(
        &mut self,
        target: Option<&onboard_robot_control_sdk::SimulationResetTarget>,
        deadline: Instant,
        started: &mut bool,
        authorize: &dyn Fn(&mut bool) -> io::Result<()>,
    ) -> io::Result<()> {
        let shared = &self.revocation.0;
        let mut device = device_before(shared, deadline)?;
        if shared.writer.lock().is_some()
            || device
                .plant
                .sample()?
                .enabled
                .iter()
                .any(|enabled| *enabled)
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Idle simulation reset requires a writer-free world with torque off",
            ));
        }
        let result = device.plant.apply_reset_pose(
            self.generation,
            target,
            deadline,
            started,
            |started| {
                authorize(started)?;
                before(deadline).inspect_err(|_| *started = false)
            },
            |event| {
                let _ = shared.event_log.try_send(event);
            },
        );
        if *started {
            device.fenced = None;
            device.passive = None;
            // The next read measures the restored world even when no observer
            // had a chance to replace the initial reset sample.
            device.sample = None;
            device.fault = result
                .as_ref()
                .err()
                .map(|error| io::Error::new(error.kind(), error.to_string()));
            shared.changed.notify();
            self.last_body_sample = None;
            if let Some(body) = &self.body {
                let _ = body.publish(None);
            }
        }
        result.map(drop)
    }

    pub fn refresh_standby_body(&mut self) -> bool {
        if self.body.is_none() {
            return false;
        }
        let shared = Arc::clone(&self.revocation.0);
        let Some(mut device) = shared.device.try_lock() else {
            return false;
        };
        if device.stopping || shared.writer.lock().is_some() {
            return false;
        }
        let sample = if device.fault.is_some() {
            Err(io::ErrorKind::NotConnected.into())
        } else if device.passive.is_some() {
            // This is the worker that advances the passive clock. Read only
            // an actual completed frame and never wait for another tick here.
            device
                .sample
                .clone()
                .ok_or_else(|| io::ErrorKind::WouldBlock.into())
        } else {
            // Do not let a previously cached reset frame replace this
            // newer measurement when the next ordinary read starts.
            device.sample = None;
            device.plant.sample().map(Arc::new)
        };
        if sample
            .and_then(|sample| self.publish_body(&sample))
            .is_err()
            && let Some(body) = &self.body
        {
            let _ = body.publish(None);
        }
        true
    }

    fn publish_body(&mut self, snapshot: &Sample) -> io::Result<()> {
        // A prepared cycle can use a frame already returned by an
        // ordinary read. Publish its inertial evidence only once.
        if let Some(body) = &self.body
            && self.last_body_sample != Some(snapshot.observed)
        {
            body.publish(Some(BodyObservation {
                first_observed: snapshot.observed,
                last_observed: snapshot.observed,
                angular_velocity_rad_per_s: snapshot.angular_velocity,
                projected_gravity: snapshot.gravity,
            }))?;
            self.last_body_sample = Some(snapshot.observed);
        }
        Ok(())
    }

    pub fn read_for_stop(&mut self, deadline: Instant) -> io::Result<(Batch, BodyStopTime)> {
        let (batch, sample) = self.sample(
            deadline,
            |_| true,
            Instant::now(),
            JointFeedbackSource::Physical,
        )?;
        let elapsed_ns = self
            .revocation
            .0
            .timestep
            .as_nanos()
            .checked_mul(u128::from(sample.pose.step))
            .ok_or_else(|| invalid("MuJoCo physical time overflow"))?;
        let seconds = u64::try_from(elapsed_ns / 1_000_000_000)
            .map_err(|_| invalid("MuJoCo physical time overflow"))?;
        let nanos = (elapsed_ns % 1_000_000_000) as u32;
        if let Some(capture) = &self.revocation.0.capture {
            capture.stop.mark_stop_read(&sample);
        }
        Ok((batch, BodyStopTime::Physical(Duration::new(seconds, nanos))))
    }

    fn active(&self, generation: u64) -> io::Result<Vec<usize>> {
        let writer = self.revocation.0.writer.lock();
        match writer.as_ref() {
            Some(writer) if writer.generation == generation && !writer.closing => {
                Ok(writer.scope.clone())
            }
            _ => Err(io::ErrorKind::PermissionDenied.into()),
        }
    }

    pub fn select_mode(&mut self, mode: Option<&str>, deadline: Instant) -> io::Result<()> {
        let shared = &self.revocation.0;
        let device = shared.available_device(deadline)?;
        let writer = shared.writer.lock();
        if writer.is_some() {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        before(deadline)?;
        device.plant.select_mode(mode)
    }

    pub fn prepare_actuation(
        &mut self,
        tx: Transaction,
        deadline: Instant,
        actuation: ActuationPhase,
    ) -> io::Result<()> {
        before(deadline)?;
        let cycle = self
            .cycle
            .as_mut()
            .filter(|cycle| cycle.transaction == tx && cycle.deadline == deadline)
            .ok_or_else(|| invalid("Actuation requires the original prepared cycle"))?;
        cycle.actuation = actuation;
        Ok(())
    }

    fn acquire_scope(&mut self, scope: Vec<usize>, deadline: Instant) -> io::Result<u64> {
        let mut device = self.revocation.0.available_device(deadline)?;
        let mut writer = self.revocation.0.writer.lock();
        if writer.is_some() {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| io::Error::other("Writer generation exhausted"))?;
        device.fenced = None;
        *writer = Some(Writer {
            generation: self.generation,
            scope,
            closing: false,
        });
        self.cycle = None;
        self.retired_through = None;
        Ok(self.generation)
    }

    fn indices(&self, ids: &[u8]) -> io::Result<Vec<usize>> {
        let selected: BTreeSet<_> = ids.iter().copied().collect();
        let scope = self
            .binding
            .joints
            .iter()
            .enumerate()
            .filter_map(|(index, joint)| selected.contains(&joint.id).then_some(index))
            .collect::<Vec<_>>();
        if scope.len() != ids.len() || selected.len() != ids.len() {
            return Err(invalid("Unknown or duplicate joint in the requested scope"));
        }
        Ok(scope)
    }

    fn sample(
        &mut self,
        deadline: Instant,
        scope: impl Fn(usize) -> bool,
        requested_at: Instant,
        source: JointFeedbackSource,
    ) -> io::Result<(Batch, Arc<Sample>)> {
        before(deadline)?;
        let result = (|| {
            let snapshot = self.revocation.0.observed(deadline, requested_at)?;
            before(deadline)?;
            self.publish_body(&snapshot)?;
            let batch = self.feedback_batch(&snapshot, scope, source);
            Ok((batch, snapshot))
        })();
        if result.is_err()
            && let Some(body) = &self.body
        {
            body.publish(None)?;
        }
        result
    }

    fn feedback_batch(
        &self,
        snapshot: &Sample,
        scope: impl Fn(usize) -> bool,
        source: JointFeedbackSource,
    ) -> Batch {
        let (positions, velocities) = match source {
            JointFeedbackSource::Physical => (
                snapshot.positions.as_slice(),
                snapshot.velocities.as_slice(),
            ),
            JointFeedbackSource::Encoder => snapshot.joint_feedback(),
        };
        let samples = self
            .binding
            .joints
            .iter()
            .enumerate()
            .map(|(index, joint)| {
                let feedback = if scope(index) {
                    Ok(Feedback {
                        torque_enabled: snapshot.enabled[index],
                        alarm: false,
                        first_observed_at: snapshot.observed,
                        last_observed_at: snapshot.observed,
                        position_rad: Some(positions[index]),
                        velocity_rad_per_s: Some(velocities[index]),
                    })
                } else {
                    Err(Fault {
                        kind: FaultKind::NotSampled,
                        detail: "Joint is outside the cycle scope".into(),
                    })
                };
                (joint.id, feedback)
            })
            .collect();
        Batch {
            binding: Arc::clone(&self.binding),
            started_at: snapshot.observed,
            finished_at: snapshot.observed,
            samples,
            synchronized: true,
        }
    }

    fn dispatch(
        &self,
        tx: Transaction,
        scope: &[usize],
        mut targets: Targets,
        actuation: ActuationPhase,
        pose: &mut Pose,
        deadline: Instant,
    ) -> Result<Instant, (Transmission, io::Error)> {
        let shared = &self.revocation.0;
        let not_sent = |error| (Transmission::NotSent, error);
        let uncertain = |error| (Transmission::PartialOrUnknown, error);
        // A single-joint writer can leave a target latched between requests.
        // Tracking writers keep the existing transaction-driven physics grid.
        let single_joint = scope.len() == 1;
        let mut timing = (!single_joint && matches!(&targets, Targets::Positions(_)))
            .then(|| CycleTiming::new(deadline));
        let mut device = shared
            .available_device(deadline)
            .map_err(|error| not_sent(CycleTiming::timeout_detail(timing.as_ref(), error)))?;
        if let Some(end) = device.powered_until {
            before(end).map_err(not_sent)?;
            if !device.plant.powered_handoff_supported().map_err(not_sent)? {
                return Err(not_sent(invalid("Prepared powered support was lost")));
            }
        }
        let authorize = || {
            before(deadline)?;
            if !shared.active(tx.generation.get()) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            Ok(())
        };
        if let Err(error) = authorize() {
            drop(device);
            return Err(not_sent(CycleTiming::timeout_detail(
                timing.as_ref(),
                error,
            )));
        }
        if device.passive.is_some()
            && let Targets::Hold(positions) = &mut targets
            && device
                .sample
                .as_ref()
                .is_none_or(|sample| sample.pose.step != pose.step)
        {
            if !single_joint {
                return Err(not_sent(invalid(
                    "MuJoCo physics advanced after the prepared hold sample",
                )));
            }
            let sample = device.plant.sample().map_err(not_sent)?;
            let axis = scope[0];
            if sample.enabled[axis] || !sample.positions[axis].is_finite() {
                return Err(not_sent(invalid(
                    "MuJoCo preload requires fresh disabled-axis feedback",
                )));
            }
            positions[0] = clamp_preload_position(
                &self.binding,
                axis,
                sample.positions[axis],
                self.feedback_limit_margin_rad,
            )
            .map_err(not_sent)?;
            *pose = sample.pose;
        }
        device.sample = None;
        let adopted = match targets {
            Targets::Hold(positions) => {
                device
                    .plant
                    .hold(scope, &positions, authorize)
                    .map_err(uncertain)?;
                let now = Instant::now();
                device.passive = single_joint.then(|| PassiveClock {
                    stopped_generation: None,
                    next: device
                        .passive
                        .as_ref()
                        .map_or(now + shared.timestep, |clock| clock.next),
                });
                shared.changed.notify();
                now
            }
            Targets::Positions(positions) if single_joint => device
                .plant
                .set_target(scope, &positions, authorize)
                .map_err(uncertain)?,
            Targets::Positions(positions) => {
                // Publish the target latch time only after the original
                // transaction has a completed physics sample.
                let timing = timing
                    .as_mut()
                    .expect("Tracking positions have cycle timing");
                match shared.advance(
                    &mut device,
                    tx,
                    *pose,
                    scope,
                    (&positions, actuation),
                    timing,
                ) {
                    Ok(latched_at) => {
                        if device.powered_until.take().is_some() {
                            device.passive = None;
                        }
                        latched_at
                    }
                    Err(error) => {
                        if error.kind() != io::ErrorKind::Interrupted {
                            device.fault = Some(io::Error::new(error.kind(), error.to_string()));
                        }
                        drop(device);
                        return Err(uncertain(CycleTiming::timeout_detail(Some(timing), error)));
                    }
                }
            }
        };
        if let Err(error) = authorize() {
            drop(device);
            return Err(uncertain(CycleTiming::timeout_detail(
                timing.as_ref(),
                error,
            )));
        }
        Ok(adopted)
    }

    fn hold_positions(&self, batch: &Batch, scope: &[usize]) -> io::Result<Vec<f64>> {
        hold_positions_for_binding(&self.binding, batch, scope, self.feedback_limit_margin_rad)
    }

    fn positions(&self, scope: &[usize], command: &JointCommand) -> io::Result<Option<Vec<f64>>> {
        let JointCommand::Positions(goals) = command else {
            return Ok(None);
        };
        let values = goals
            .iter()
            .map(|goal| (goal.id, goal.position_rad))
            .collect::<BTreeMap<_, _>>();
        if values.len() != goals.len() || goals.len() != scope.len() {
            return Err(invalid(
                "The position command must cover exactly the writer's scope",
            ));
        }
        scope
            .iter()
            .map(|&index| {
                let joint = &self.binding.joints[index];
                let [min, max] = joint
                    .position_limits_rad
                    .ok_or_else(|| invalid("The bound joint has no position limits"))?;
                values
                    .get(&joint.id)
                    .copied()
                    .filter(|value| (min..=max).contains(value))
                    .ok_or_else(|| {
                        invalid("The position command is outside the bound joint limits")
                    })
            })
            .collect::<io::Result<Vec<_>>>()
            .map(Some)
    }

    fn receipt(
        &self,
        transaction: Transaction,
        scope: &[usize],
        pose: Pose,
        result: Result<Instant, (Transmission, io::Error)>,
    ) -> JointReceipt {
        let (transmission, adoption, observed_at, evidence) = match result {
            Ok(adopted) => (
                Transmission::Sent,
                Adoption::Adopted,
                adopted,
                format!(
                    "MuJoCo target latched at step {}: body position {:?}, velocity {:?}, forward {:?}",
                    pose.step, pose.position_world, pose.velocity_world, pose.forward_world
                ),
            ),
            Err((transmission, error)) => (
                transmission,
                match transmission {
                    Transmission::NotSent => Adoption::NotAdopted,
                    _ => Adoption::Unknown,
                },
                Instant::now(),
                error.to_string(),
            ),
        };
        JointReceipt {
            transaction,
            axes: scope
                .iter()
                .map(|&index| AxisReceipt {
                    id: self.binding.joints[index].id,
                    transmission,
                    adoption,
                    observed_at,
                    evidence: evidence.clone(),
                })
                .collect(),
        }
    }

    fn cycle_retired(&self, tx: Transaction) -> bool {
        tx.generation.get() == self.generation
            && self
                .retired_through
                .is_some_and(|request| tx.request.get() <= request)
    }

    fn check_capacity(&self, count: usize) -> io::Result<()> {
        if count > self.receipt_capacity - self.originals.len() {
            return Err(io::Error::other(
                "MuJoCo original receipt capacity exhausted",
            ));
        }
        Ok(())
    }
}

impl Drop for Body {
    fn drop(&mut self) {
        let shared = &self.revocation.0;
        {
            let mut device = shared.device.lock();
            device.stopping = true;
            shared.changed.notify();
        }
        if let Some(worker) = self.passive_worker.take() {
            let _ = worker.join();
        }
        if let Some(trace) = self.trace.take()
            && let Err(error) = trace.finish(&shared.device.lock().plant)
        {
            eprintln!("MuJoCo substep trace: {error}");
        }
    }
}

impl HardwareBackend for Body {
    type Capabilities = Binding;
    type Observation = Batch;

    fn capabilities(&self) -> &Binding {
        &self.binding
    }

    fn read(&mut self, deadline: Instant) -> io::Result<Batch> {
        self.sample(
            deadline,
            |_| true,
            Instant::now(),
            JointFeedbackSource::Encoder,
        )
        .map(|(batch, _)| batch)
    }
}

impl CommandBackend for Body {
    type Command = JointCommand;
    type Receipt = JointReceipt;

    fn acquire(&mut self, deadline: Instant) -> io::Result<Generation> {
        self.acquire_scope((0..self.binding.joints.len()).collect(), deadline)
            .map(Generation)
    }

    fn submit(
        &mut self,
        tx: Transaction,
        command: JointCommand,
        deadline: Instant,
    ) -> io::Result<JointReceipt> {
        self.submit_guarded(tx, command, deadline, || Ok(()))
    }

    fn query(&mut self, tx: Transaction) -> Option<&JointReceipt> {
        self.originals.get(&tx).map(|original| &original.receipt)
    }

    fn revoke(&mut self, generation: Generation, deadline: Instant) -> io::Result<()> {
        self.revocation.revoke(generation, deadline)
    }
}

impl JointControl for Body {
    type Revocation = Revocation;

    fn revocation(&self) -> Revocation {
        self.revocation.clone()
    }

    fn acquire_joints(&mut self, ids: &[u8], deadline: Instant) -> io::Result<Generation> {
        if ids.is_empty() {
            return Err(invalid("The writer scope must be nonempty"));
        }
        self.acquire_scope(self.indices(ids)?, deadline)
            .map(Generation)
    }

    fn require_receipt_capacity(
        &self,
        generation: Generation,
        count: NonZeroUsize,
        deadline: Instant,
    ) -> io::Result<()> {
        before(deadline)?;
        self.active(generation.get())?;
        if self
            .cycle
            .as_ref()
            .is_some_and(|cycle| Instant::now() < cycle.deadline)
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        self.check_capacity(count.get())
    }

    fn read_cycle(
        &mut self,
        tx: Transaction,
        context_only: &[u8],
        deadline: Instant,
    ) -> io::Result<Arc<Batch>> {
        if self.originals.contains_key(&tx) || self.cycle_retired(tx) {
            return Err(conflict());
        }
        let requested_at = Instant::now();
        before(deadline)?;
        let scope = self.active(tx.generation.get())?;
        let context = self.indices(context_only)?;
        if context.iter().any(|index| scope.contains(index)) {
            return Err(invalid("Read-only cycle context overlaps the writer scope"));
        }
        if let Some(cycle) = &self.cycle {
            if cycle.transaction == tx {
                if cycle.deadline != deadline || cycle.context != context {
                    return Err(conflict());
                }
                return Ok(Arc::clone(&cycle.batch));
            }
            if Instant::now() < cycle.deadline {
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        self.check_capacity(1)?;
        let (batch, sample) = self.sample(
            deadline,
            |index| scope.contains(&index) || context.contains(&index),
            requested_at,
            JointFeedbackSource::Encoder,
        )?;
        let batch = Arc::new(batch);
        self.cycle = Some(Cycle {
            transaction: tx,
            deadline,
            context,
            batch: Arc::clone(&batch),
            sample,
            actuation: ActuationPhase::Primary,
        });
        Ok(batch)
    }

    fn discard_cycle(&mut self, transaction: Transaction) {
        if self
            .cycle
            .as_ref()
            .is_some_and(|cycle| cycle.transaction == transaction)
        {
            self.cycle = None;
        }
    }

    fn retire_cycle_receipt(&mut self, tx: Transaction) -> io::Result<()> {
        let Some(original) = self.originals.get(&tx) else {
            return if self.cycle_retired(tx) {
                Ok(())
            } else {
                Err(io::ErrorKind::NotFound.into())
            };
        };
        let current = tx.generation.get() == self.generation;
        if current
            && self.revocation.0.active(tx.generation.get())
            && self.cycle.as_ref().is_some_and(|cycle| {
                cycle.transaction.generation == tx.generation
                    && cycle.transaction.request <= tx.request
                    && Instant::now() < cycle.deadline
            })
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if !matches!(original.command, JointCommand::Positions(_))
            || original.receipt.axes.is_empty()
            || !original.receipt.axes.iter().all(|axis| {
                matches!(
                    axis.adoption,
                    Adoption::Adopted | Adoption::AlreadySatisfied
                ) && axis.observed_at <= original.deadline
            })
        {
            return Err(invalid("Only confirmed position cycle receipts can retire"));
        }
        // Control retires its ordered position cycles after durable readback.
        // Reserve those numbers for this writer even after dropping the receipts.
        if current && !self.cycle_retired(tx) {
            self.retired_through = Some(tx.request.get());
        }
        self.originals.remove(&tx);
        Ok(())
    }

    fn submit_guarded<G>(
        &mut self,
        tx: Transaction,
        mut command: JointCommand,
        deadline: Instant,
        guard: impl FnOnce() -> io::Result<G>,
    ) -> io::Result<JointReceipt> {
        if let JointCommand::Positions(goals) = &mut command {
            goals.sort_unstable_by_key(|goal| goal.id);
        }
        if let Some(original) = self.originals.get(&tx) {
            if original.deadline != deadline || original.command != command {
                return Err(conflict());
            }
            return Ok(original.receipt.clone());
        }
        if self.cycle_retired(tx) {
            return Err(conflict());
        }
        before(deadline)?;
        let scope = self.active(tx.generation.get())?;
        self.check_capacity(1)?;
        let cycle = self
            .cycle
            .as_ref()
            .filter(|cycle| cycle.transaction == tx && cycle.deadline == deadline)
            .ok_or_else(|| invalid("MuJoCo submission requires the original prepared cycle"))?;
        let mut pose = cycle.sample.pose;
        if self.trace.is_some() {
            self.trace_pending = Some((tx, Arc::clone(&cycle.sample)));
        }
        let actuation = cycle.actuation;
        let targets = match self.positions(&scope, &command)? {
            Some(positions) => Ok(Targets::Positions(positions)),
            None => self.hold_positions(&cycle.batch, &scope).map(Targets::Hold),
        };
        before(deadline)?;
        let qualified = guard()?;
        {
            // Acceptance and revocation share the writer lock. Device work
            // starts after the caller's qualification guard is released.
            let writer = self.revocation.0.writer.lock();
            if writer
                .as_ref()
                .is_none_or(|writer| writer.generation != tx.generation.get() || writer.closing)
            {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            before(deadline)?;
            self.cycle = None;
            self.originals.insert(
                tx,
                Original {
                    deadline,
                    command,
                    receipt: JointReceipt {
                        transaction: tx,
                        axes: Vec::new(),
                    },
                },
            );
        }
        drop(qualified);
        let result = targets
            .map_err(|error| (Transmission::NotSent, error))
            .and_then(|targets| self.dispatch(tx, &scope, targets, actuation, &mut pose, deadline));
        let receipt = self.receipt(tx, &scope, pose, result);
        self.originals
            .get_mut(&tx)
            .expect("Accepted original")
            .receipt = receipt.clone();
        Ok(receipt)
    }
}

/// Simulation dynamics implementation wired into `onboard-robot-control-core`.
pub struct SimulationDynamics {
    pub capture_confirmation: bool,
}

impl BodyDynamics<Body> for SimulationDynamics {
    fn select_mode(&self, body: &mut Body, mode: Option<&str>, end: Instant) -> io::Result<()> {
        body.select_mode(mode, end)
    }

    fn prepare_actuation(
        &self,
        body: &mut Body,
        transaction: Transaction,
        end: Instant,
        phase: ActuationPhase,
    ) -> io::Result<()> {
        body.prepare_actuation(transaction, end, phase)
    }

    fn verify_fresh_world(&self, body: &Body, binding: &str) -> io::Result<Instant> {
        body.verify_fresh_world(binding)
    }

    fn observations(&self, body: &Body) -> SimulationObservations {
        body.observations()
    }

    fn refresh_standby_body(&self, body: &mut Body) -> bool {
        body.refresh_standby_body()
    }

    fn powered_source_ready(
        &self,
        revocation: &Revocation,
        generation: u64,
        stopped_velocity_rad_per_s: f64,
        minimum_duration: Duration,
    ) -> io::Result<bool> {
        revocation.powered_source_ready(generation, stopped_velocity_rad_per_s, minimum_duration)
    }

    fn prepare_powered_handoff(
        &self,
        body: &mut Body,
        preparation: &PoweredHandoffPreparation,
        authorize: &dyn Fn() -> io::Result<()>,
        commit: &mut CommitPoweredHandoff<'_>,
    ) -> io::Result<u64> {
        body.prepare_powered_handoff(preparation, authorize, commit)
    }

    fn reset_idle(
        &self,
        body: &mut Body,
        target: Option<&onboard_robot_control_sdk::SimulationResetTarget>,
        end: Instant,
        started: &mut bool,
        authorize: &dyn Fn(&mut bool) -> io::Result<()>,
    ) -> io::Result<()> {
        body.reset_idle(target, end, started, authorize)
    }

    fn capture_confirmation(&self, body: &mut Body, receipt: &JointReceipt, adopted_at: BootTime) {
        if self.capture_confirmation {
            body.capture_confirmation(receipt, adopted_at);
        }
    }
}

const HANDOFF_RAMP: Duration = Duration::from_millis(800);

struct HandoffSpec<'a> {
    scope: &'a [usize],
    source: &'a [f64],
    hold_targets: &'a [f64],
    goal: &'a [f64],
    limits: &'a [[f64; 2]],
    preparation: &'a PoweredHandoffPreparation,
    timestep: Duration,
    integral_step: f64,
}

enum HandoffPhase {
    SourceSettling,
    EntryRamp {
        ramp_since: u64,
        from: Vec<f64>,
        bias: Vec<f64>,
    },
    ReceiverConfirm {
        ramp_since: u64,
        from: Vec<f64>,
        bias: Vec<f64>,
        delay_steps: u64,
        held_since: Option<u64>,
    },
}

impl HandoffPhase {
    fn label(&self) -> &'static str {
        match self {
            Self::SourceSettling => "source",
            Self::EntryRamp { .. } => "entry",
            Self::ReceiverConfirm { .. } => "receiver",
        }
    }

    fn ramp_since(&self) -> Option<u64> {
        match self {
            Self::SourceSettling => None,
            Self::EntryRamp { ramp_since, .. } | Self::ReceiverConfirm { ramp_since, .. } => {
                Some(*ramp_since)
            }
        }
    }

    fn diagnostic_label(&self, step: u64, timestep: Duration) -> &'static str {
        match self {
            Self::SourceSettling => "predecessor stop confirmation",
            Self::ReceiverConfirm { .. } => "receiving mode confirmation",
            Self::EntryRamp { ramp_since, .. }
                if u128::from(step.saturating_sub(*ramp_since)) * timestep.as_nanos()
                    < HANDOFF_RAMP.as_nanos() =>
            {
                "entry ramp"
            }
            Self::EntryRamp { .. } => "entry settling",
        }
    }

    fn ramp_elapsed(&self, step: u64, timestep: Duration) -> io::Result<Duration> {
        step.checked_sub(self.ramp_since().unwrap_or(step))
            .and_then(|steps| u32::try_from(steps).ok())
            .and_then(|steps| timestep.checked_mul(steps))
            .ok_or_else(|| invalid("Powered handoff source time overflow"))
    }

    fn sample_ready(&mut self, frame: &Sample, spec: &HandoffSpec<'_>, elapsed: Duration) -> bool {
        let (encoder_positions, encoder_velocities) = frame.joint_feedback();
        let speed_limit = spec.preparation.stopped_velocity_rad_per_s;
        let physical_stopped = spec
            .scope
            .iter()
            .all(|&axis| frame.velocities[axis].abs() <= speed_limit);
        let position_ok = spec.scope.iter().all(|&index| {
            let limit = spec.preparation.axes[index].tolerance_rad;
            let error = (frame.positions[index] - spec.goal[index]).abs();
            let encoder_error = (encoder_positions[index] - spec.goal[index]).abs();
            error.is_finite()
                && error <= limit
                && encoder_error.is_finite()
                && encoder_error <= limit
        });
        let settled_at_goal = elapsed >= HANDOFF_RAMP
            && physical_stopped
            && position_ok
            && spec
                .scope
                .iter()
                .all(|&axis| encoder_velocities[axis].abs() <= speed_limit);
        match self {
            Self::SourceSettling => physical_stopped,
            Self::EntryRamp { .. } => settled_at_goal,
            Self::ReceiverConfirm {
                delay_steps,
                held_since,
                ..
            } => {
                // The passive support clock continues this exact loaded target until adoption.
                // Confirm after it reaches the drive. Resume feedback if the measurements drift.
                if settled_at_goal {
                    let first = *held_since.get_or_insert(frame.pose.step);
                    frame.pose.step - first > *delay_steps
                } else {
                    *held_since = None;
                    false
                }
            }
        }
    }

    fn compute_targets(
        &mut self,
        target: &mut [f64],
        frame: &Sample,
        spec: &HandoffSpec<'_>,
        elapsed: Duration,
    ) {
        let (encoder_positions, encoder_velocities) = frame.joint_feedback();
        match self {
            Self::SourceSettling => {
                for &axis in spec.scope {
                    let [low, high] = spec.limits[axis];
                    target[axis] = spec.source[axis].clamp(low, high);
                }
            }
            Self::ReceiverConfirm {
                held_since: Some(_),
                ..
            } => {}
            Self::EntryRamp { from, bias, .. }
            | Self::ReceiverConfirm {
                from,
                bias,
                held_since: None,
                ..
            } => {
                let progress = (elapsed.as_secs_f64() / HANDOFF_RAMP.as_secs_f64()).min(1.0);
                let weight = progress * progress * (3.0 - 2.0 * progress);
                const GAIN: f64 = 2.5;
                let speed_limit = spec.preparation.stopped_velocity_rad_per_s;
                for &axis in spec.scope {
                    let [low, high] = spec.limits[axis];
                    // Interpolate separately between measured poses and between
                    // their holding commands. A moving predecessor's latched
                    // command is not the load at the receiving pose.
                    let nominal =
                        spec.source[axis] + weight * (spec.hold_targets[axis] - spec.source[axis]);
                    let desired = from[axis] + weight * (spec.goal[axis] - from[axis]);
                    let measured = (frame.positions[axis] + encoder_positions[axis]) * 0.5;
                    let error = desired - measured;
                    let base = nominal + GAIN * error;
                    if frame.velocities[axis].abs() <= speed_limit
                        && encoder_velocities[axis].abs() <= speed_limit
                    {
                        let correction = GAIN * error * spec.integral_step;
                        let held = base + bias[axis];
                        bias[axis] +=
                            correction.clamp((low - held).min(0.0), (high - held).max(0.0));
                    }
                    target[axis] = (base + bias[axis]).clamp(low, high);
                }
            }
        }
    }
}

struct StopWindowTracker {
    previous_observed: Option<Instant>,
    since: Option<u64>,
    position_margin: f64,
    speed_margin: f64,
}

impl Default for StopWindowTracker {
    fn default() -> Self {
        Self {
            previous_observed: None,
            since: None,
            position_margin: f64::INFINITY,
            speed_margin: f64::INFINITY,
        }
    }
}

impl StopWindowTracker {
    fn reset_window(&mut self) {
        self.since = None;
    }

    fn observe_gap(&mut self, observed: Instant, max_sample_gap: Duration) {
        if let Some(previous) = self.previous_observed
            && observed.saturating_duration_since(previous) > max_sample_gap
        {
            self.since = None;
        }
        self.previous_observed = Some(observed);
    }

    fn update(
        &mut self,
        ready: bool,
        phase: &HandoffPhase,
        frame: &Sample,
        spec: &HandoffSpec<'_>,
    ) -> io::Result<Option<HandoffWindow>> {
        if !ready {
            self.since = None;
            return Ok(None);
        }
        if self.since.is_none() {
            self.position_margin = f64::INFINITY;
            self.speed_margin = f64::INFINITY;
        }
        let (encoder_positions, encoder_velocities) = frame.joint_feedback();
        let track_position = phase.ramp_since().is_some();
        for &axis in spec.scope {
            let mut speed = frame.velocities[axis].abs();
            if track_position {
                let error = (frame.positions[axis] - spec.goal[axis])
                    .abs()
                    .max((encoder_positions[axis] - spec.goal[axis]).abs());
                self.position_margin = self
                    .position_margin
                    .min(spec.preparation.axes[axis].tolerance_rad - error);
                speed = speed.max(encoder_velocities[axis].abs());
            }
            self.speed_margin = self
                .speed_margin
                .min(spec.preparation.stopped_velocity_rad_per_s - speed);
        }
        let first = *self.since.get_or_insert(frame.pose.step);
        let window = frame
            .pose
            .step
            .checked_sub(first)
            .and_then(|steps| u32::try_from(steps).ok())
            .and_then(|steps| spec.timestep.checked_mul(steps))
            .ok_or_else(|| invalid("Powered handoff stop window overflow"))?;
        if window < spec.preparation.stop_confirmation.minimum_duration {
            return Ok(None);
        }
        Ok(Some(HandoffWindow {
            phase: phase.label(),
            first_step: first,
            last_step: frame.pose.step,
            sampled_at_ns: frame.ns,
            duration_us: window.as_micros(),
            remaining_us: spec
                .preparation
                .end
                .saturating_duration_since(Instant::now())
                .as_micros(),
            min_position_margin_rad: track_position.then_some(self.position_margin),
            min_speed_margin_rad_s: self.speed_margin,
        }))
    }
}

fn clamp_preload_position(
    binding: &Binding,
    axis: usize,
    position_rad: f64,
    feedback_limit_margin_rad: f64,
) -> io::Result<f64> {
    let joint = &binding.joints[axis];
    let [min_rad, max_rad] = joint
        .position_limits_rad
        .ok_or_else(|| invalid("The bound joint has no position limits"))?;
    let range = JointRange {
        device_id: joint.id,
        min_rad,
        max_rad,
    };
    if !position_rad.is_finite()
        || !range.contains_feedback(position_rad, feedback_limit_margin_rad)
    {
        return Err(invalid(&format!(
            "MuJoCo preload feedback for {}: position {position_rad} rad is outside binding {}",
            joint.name,
            range.describe_feedback_bounds(feedback_limit_margin_rad),
        )));
    }
    Ok(position_rad.clamp(min_rad, max_rad))
}

fn hold_positions_for_binding(
    binding: &Binding,
    batch: &Batch,
    scope: &[usize],
    feedback_limit_margin_rad: f64,
) -> io::Result<Vec<f64>> {
    scope
        .iter()
        .map(|&index| {
            let position = batch.samples[index]
                .1
                .as_ref()
                .ok()
                .filter(|feedback| !feedback.torque_enabled && !feedback.alarm)
                .and_then(|feedback| feedback.position_rad)
                .filter(|position| position.is_finite())
                .ok_or_else(|| {
                    invalid("MuJoCo preload requires prepared feedback with torque off")
                })?;
            clamp_preload_position(binding, index, position, feedback_limit_margin_rad)
        })
        .collect()
}

fn validate_handoff_feedback_for_binding(
    binding: &Binding,
    frame: &Sample,
    scope: &[usize],
    limits: &[[f64; 2]],
    feedback_limit_margin_rad: f64,
) -> io::Result<()> {
    let (encoder_positions, encoder_velocities) = frame.joint_feedback();
    for &axis in scope {
        let [min_rad, max_rad] = limits[axis];
        let joint = &binding.joints[axis];
        let range = JointRange {
            device_id: joint.id,
            min_rad,
            max_rad,
        };
        let position = encoder_positions[axis];
        if !range.contains_feedback(position, feedback_limit_margin_rad) {
            return Err(invalid(&format!(
                "Powered handoff feedback for {}: position {position} rad outside {}",
                joint.name,
                range.describe_feedback_bounds(feedback_limit_margin_rad),
            )));
        }
        if !encoder_velocities[axis].is_finite()
            || !frame.positions[axis].is_finite()
            || !frame.velocities[axis].is_finite()
            || !frame.enabled[axis]
        {
            return Err(invalid(&format!(
                "Invalid powered handoff feedback for {}",
                joint.name
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_hardware_sdk::joint::Joint;

    fn test_binding() -> Binding {
        Binding {
            joints: vec![
                Joint {
                    id: 1,
                    name: "left_ankle_pitch".into(),
                    position_limits_rad: Some([-0.5, 0.5]),
                    identified: true,
                },
                Joint {
                    id: 2,
                    name: "right_ankle_pitch".into(),
                    position_limits_rad: Some([-0.5, 0.5]),
                    identified: true,
                },
            ],
        }
    }

    fn test_batch(binding: &Binding, positions: [f64; 2]) -> Batch {
        let now = Instant::now();
        Batch {
            binding: Arc::new(binding.clone()),
            started_at: now,
            finished_at: now,
            synchronized: true,
            samples: binding
                .joints
                .iter()
                .zip(positions)
                .map(|(joint, position_rad)| {
                    (
                        joint.id,
                        Ok(Feedback {
                            torque_enabled: false,
                            alarm: false,
                            first_observed_at: now,
                            last_observed_at: now,
                            position_rad: Some(position_rad),
                            velocity_rad_per_s: Some(0.0),
                        }),
                    )
                })
                .collect(),
        }
    }

    #[test]
    fn single_joint_preload_clamps_within_margin_and_rejects_beyond() {
        let binding = test_binding();
        assert_eq!(
            clamp_preload_position(&binding, 0, -0.515, 0.02).unwrap(),
            -0.5
        );
        assert_eq!(
            clamp_preload_position(&binding, 0, 0.52, 0.02).unwrap(),
            0.5
        );
        assert_eq!(
            clamp_preload_position(&binding, 0, 0.25, 0.02).unwrap(),
            0.25
        );
        let beyond = clamp_preload_position(&binding, 0, -0.525, 0.02).unwrap_err();
        assert_eq!(beyond.kind(), io::ErrorKind::InvalidInput);
        assert!(beyond.to_string().contains("+/- 0.02 rad feedback margin"));

        let zero_margin = clamp_preload_position(&binding, 0, -0.501, 0.0).unwrap_err();
        assert_eq!(zero_margin.kind(), io::ErrorKind::InvalidInput);
        assert!(clamp_preload_position(&binding, 0, f64::NAN, 0.02).is_err());
    }

    #[test]
    fn hold_positions_clamps_within_margin_and_rejects_beyond() {
        let binding = test_binding();
        let within = test_batch(&binding, [-0.512, 0.518]);
        let held = hold_positions_for_binding(&binding, &within, &[0, 1], 0.02).unwrap();
        assert_eq!(held, vec![-0.5, 0.5]);

        let beyond = test_batch(&binding, [-0.53, 0.0]);
        let err = hold_positions_for_binding(&binding, &beyond, &[0, 1], 0.02).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("left_ankle_pitch"));
    }

    #[test]
    fn validate_handoff_feedback_accepts_within_margin_and_rejects_beyond() {
        let binding = test_binding();
        let entry_limits = [[-0.4, 0.4], [-0.4, 0.4]];

        let within = Sample::test_sample(vec![-0.415, 0.419], vec![0.0, 0.0], vec![true, true]);
        validate_handoff_feedback_for_binding(&binding, &within, &[0, 1], &entry_limits, 0.02)
            .expect("compliant overshoot within entry-limit margin should be accepted");

        let beyond = Sample::test_sample(vec![-0.425, 0.0], vec![0.0, 0.0], vec![true, true]);
        let err =
            validate_handoff_feedback_for_binding(&binding, &beyond, &[0, 1], &entry_limits, 0.02)
                .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("+/- 0.02 rad feedback margin"));

        let zero_margin =
            validate_handoff_feedback_for_binding(&binding, &within, &[0, 1], &entry_limits, 0.0)
                .unwrap_err();
        assert_eq!(zero_margin.kind(), io::ErrorKind::InvalidInput);
    }
}
