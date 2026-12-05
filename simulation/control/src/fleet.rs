// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_hardware_sdk::{
    Adoption, CommandBackend, HardwareBackend, Transaction, Transmission,
    joint::{
        AxisReceipt, Batch, Binding, Fault, FaultKind, Feedback, FleetCommand, FleetControl,
        FleetReceipt, FleetRevocation,
    },
};
use onboard_robot_control_runtime::{
    BodyFeedback, FleetStopTime, ResetProgress, SimulationObservations,
};
use onboard_robot_control_sdk::{ActuationPhase, BodyObservation, Deadline, monotonic_ns};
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

struct PassiveClock {
    stopped_generation: Option<u64>,
    next: Instant,
}

struct Device {
    plant: Plant,
    sample: Option<Arc<Sample>>,
    passive: Option<PassiveClock>,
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
    stand_log: mpsc::SyncSender<serde_json::Value>,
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
    command: FleetCommand,
    receipt: FleetReceipt,
}

pub struct Fleet {
    run_binding: Option<String>,
    startup_deadline: Instant,
    trace: Option<SubstepTrace>,
    trace_pending: Option<(Transaction, Arc<Sample>)>,
    revocation: Revocation,
    passive_worker: Option<JoinHandle<()>>,
    binding: Arc<Binding>,
    body: BodyFeedback,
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
            let idle = self.writer.lock().is_none();
            if idle && started >= next_standby_body && next.is_none_or(|next| started < next) {
                next_standby_body = started + self.observation_period;
                drop(device);
                // The callback takes the ordinary Fleet owner before Device.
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
                self.changed.wait(
                    device,
                    Some(if idle {
                        next.min(next_standby_body)
                    } else {
                        next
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
        let authorize = |timing: &mut CycleTiming| {
            if !self.active(transaction.generation) {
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

impl FleetRevocation for Revocation {
    fn revoke(&self, generation: u64, deadline: Instant) -> io::Result<()> {
        self.revoke_all(generation, deadline)
    }

    fn revoke_all(&self, generation: u64, deadline: Instant) -> io::Result<()> {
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
            self.revoke_all(generation, protection_end)?;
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
        let result =
            device
                .plant
                .return_to_stand(generation, reset_end, &mut progress.started, |event| {
                    let _ = shared.stand_log.try_send(event);
                });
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

impl Fleet {
    pub fn new(
        plant: Plant,
        binding: Binding,
        new_world: (Option<String>, Instant, Duration),
        body: BodyFeedback,
        receipt_capacity: NonZeroUsize,
        capture: Option<Arc<Capture>>,
        observer_cpus: Option<rustix::thread::CpuSet>,
    ) -> io::Result<Self> {
        if plant.timestep.is_zero() {
            return Err(invalid("MuJoCo physics timestep must be positive"));
        }
        // A slow or unavailable log sink must not hold the device lock or
        // turn a successful physical reset into a failed admission.
        // Queue at most the two frame copies of a handback. The physical
        // snapshots have already been published to the observation source.
        // Dropping the senders closes this diagnostic worker. Shutdown
        // never joins a thread that could be blocked writing to stderr.
        let (stand_log, events) = mpsc::sync_channel::<serde_json::Value>(2);
        crate::observer::spawn("mujoco-stand-log", observer_cpus, move || {
            for event in events {
                let _ = writeln!(io::stderr().lock(), "{event}");
            }
        })?;
        let (run_binding, startup_deadline, observation_period) = new_world;
        let observations = plant.observations().unwrap_or_default();
        let shared = Arc::new(Shared {
            timestep: plant.timestep,
            observation_period: observation_period.max(plant.timestep),
            observations,
            device: Mutex::new(Device {
                plant,
                sample: None,
                passive: None,
                fenced: None,
                fault: None,
                stopping: false,
            }),
            changed: SampleChange::default(),
            writer: Mutex::new(None),
            stand_log,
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
            revocation: Revocation(shared),
            passive_worker: Some(passive_worker),
            binding: Arc::new(binding),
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
        if self.run_binding.as_deref() != Some(binding)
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

    pub fn capture_confirmation(&mut self, receipt: &FleetReceipt, adopted_at: Deadline) {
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

    pub fn refresh_standby_body(&mut self) -> bool {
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
        {
            let _ = self.body.publish(None);
        }
        true
    }

    fn publish_body(&mut self, snapshot: &Sample) -> io::Result<()> {
        // A prepared cycle can use a frame already returned by an
        // ordinary read. Publish its inertial evidence only once.
        if self.last_body_sample != Some(snapshot.observed) {
            self.body.publish(Some(BodyObservation {
                first_observed: snapshot.observed,
                last_observed: snapshot.observed,
                angular_velocity_rad_per_s: snapshot.angular_velocity,
                projected_gravity: snapshot.gravity,
            }))?;
            self.last_body_sample = Some(snapshot.observed);
        }
        Ok(())
    }

    pub fn read_for_stop(&mut self, deadline: Instant) -> io::Result<(Batch, FleetStopTime)> {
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
        Ok((
            batch,
            FleetStopTime::Physical(Duration::new(seconds, nanos)),
        ))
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
            Ok((
                Batch {
                    binding: Arc::clone(&self.binding),
                    started_at: snapshot.observed,
                    finished_at: snapshot.observed,
                    samples,
                    synchronized: true,
                },
                snapshot,
            ))
        })();
        if result.is_err() {
            self.body.publish(None)?;
        }
        result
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
        let authorize = || {
            before(deadline)?;
            if !shared.active(tx.generation) {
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
            positions[0] = sample.positions[axis];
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
                    Ok(latched_at) => latched_at,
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

    fn hold_positions(batch: &Batch, scope: &[usize]) -> io::Result<Vec<f64>> {
        scope
            .iter()
            .map(|&index| {
                batch.samples[index]
                    .1
                    .as_ref()
                    .ok()
                    .filter(|feedback| !feedback.torque_enabled && !feedback.alarm)
                    .and_then(|feedback| feedback.position_rad)
                    .filter(|position| position.is_finite())
                    .ok_or_else(|| {
                        invalid("MuJoCo preload requires prepared feedback with torque off")
                    })
            })
            .collect()
    }

    fn positions(&self, scope: &[usize], command: &FleetCommand) -> io::Result<Option<Vec<f64>>> {
        let FleetCommand::Positions(goals) = command else {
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
                    .expect("Simulation binding has configured joint limits");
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
    ) -> FleetReceipt {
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
        FleetReceipt {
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
        tx.generation == self.generation
            && self
                .retired_through
                .is_some_and(|request| tx.request <= request)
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

impl Drop for Fleet {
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

impl HardwareBackend for Fleet {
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

impl CommandBackend for Fleet {
    type Command = FleetCommand;
    type Receipt = FleetReceipt;

    fn acquire(&mut self, deadline: Instant) -> io::Result<u64> {
        self.acquire_scope((0..self.binding.joints.len()).collect(), deadline)
    }

    fn submit(
        &mut self,
        tx: Transaction,
        command: FleetCommand,
        deadline: Instant,
    ) -> io::Result<FleetReceipt> {
        self.submit_guarded(tx, command, deadline, || Ok(()))
    }

    fn query(&mut self, tx: Transaction) -> Option<&FleetReceipt> {
        self.originals.get(&tx).map(|original| &original.receipt)
    }

    fn revoke(&mut self, generation: u64, deadline: Instant) -> io::Result<()> {
        self.revocation.revoke(generation, deadline)
    }
}

impl FleetControl for Fleet {
    type Revocation = Revocation;

    fn revocation(&self) -> Revocation {
        self.revocation.clone()
    }

    fn acquire_joints(&mut self, ids: &[u8], deadline: Instant) -> io::Result<u64> {
        if ids.is_empty() {
            return Err(invalid("The writer scope must be nonempty"));
        }
        self.acquire_scope(self.indices(ids)?, deadline)
    }

    fn require_receipt_capacity(
        &self,
        generation: u64,
        count: NonZeroUsize,
        deadline: Instant,
    ) -> io::Result<()> {
        before(deadline)?;
        self.active(generation)?;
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
        let scope = self.active(tx.generation)?;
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
        let current = tx.generation == self.generation;
        if current
            && self.revocation.0.active(tx.generation)
            && self.cycle.as_ref().is_some_and(|cycle| {
                cycle.transaction.generation == tx.generation
                    && cycle.transaction.request <= tx.request
                    && Instant::now() < cycle.deadline
            })
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if !matches!(original.command, FleetCommand::Positions(_))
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
            self.retired_through = Some(tx.request);
        }
        self.originals.remove(&tx);
        Ok(())
    }

    fn submit_guarded<G>(
        &mut self,
        tx: Transaction,
        mut command: FleetCommand,
        deadline: Instant,
        guard: impl FnOnce() -> io::Result<G>,
    ) -> io::Result<FleetReceipt> {
        if let FleetCommand::Positions(goals) = &mut command {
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
        let scope = self.active(tx.generation)?;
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
            None => Self::hold_positions(&cycle.batch, &scope).map(Targets::Hold),
        };
        before(deadline)?;
        let qualified = guard()?;
        {
            // Acceptance and revocation share the writer lock. Device work
            // starts after the caller's qualification guard is released.
            let writer = self.revocation.0.writer.lock();
            if writer
                .as_ref()
                .is_none_or(|writer| writer.generation != tx.generation || writer.closing)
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
                    receipt: FleetReceipt {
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
