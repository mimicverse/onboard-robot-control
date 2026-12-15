// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use arc_swap::ArcSwapOption;
use onboard_hardware_sdk::{
    Adoption, CommandBackend, Generation, HardwareBackend, Transaction, Transmission,
    joint::{
        AxisReceipt, Batch, Binding, Command as JointCommand, Control as JointControl, Fault,
        FaultKind, Feedback, Receipt as JointReceipt, Revocation as JointRevocation,
    },
};
use onboard_robot_control_runtime::{
    BodyActuation, BodyDynamics, BodyFeedback, BodyStopTime, CommitPoweredHandoff,
    HandoffObservation, HandoffWindowRecord, JointRange, PoweredHandoffBackend,
    PoweredHandoffPreparation, ResetProgress, SimulationObservations, run_powered_handoff,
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

struct PassiveClock {
    stopped_generation: Option<u64>,
    next: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GimbalState {
    Released,
    Acquired { active: bool },
}

impl GimbalState {
    fn is_released(self) -> bool {
        matches!(self, Self::Released)
    }

    fn is_active(self) -> bool {
        matches!(self, Self::Acquired { active: true })
    }
}

struct BodyPublisher {
    feedback: BodyFeedback,
    last_sample: Option<Instant>,
}

struct Device {
    plant: Plant,
    sample: Option<Arc<Sample>>,
    passive: Option<PassiveClock>,
    powered_until: Option<Instant>,
    fenced: Option<Fenced>,
    fault: Option<io::Error>,
    stopping: bool,
    gimbal: GimbalState,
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
    latest_sample: ArcSwapOption<Sample>,
    body_publisher: Option<Mutex<BodyPublisher>>,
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

/// In-process bridge sharing the single MuJoCo world between Body (23 axes)
/// and the embedded 3-axis simulated Gimbal host.
#[derive(Clone)]
pub(crate) struct HeadGimbalBridge(Arc<Shared>);

pub(crate) struct HeadState {
    pub positions_rad: [f64; 3],
    pub velocities_rad_s: [f64; 3],
    pub enabled: bool,
    pub observed_at: Instant,
}

impl Shared {
    fn record_latest(&self, sample: &Arc<Sample>) {
        self.latest_sample.store(Some(Arc::clone(sample)));
    }

    fn clear_latest(&self) {
        self.latest_sample.store(None);
    }

    fn revoke_feedback(&self, device: &mut Device) {
        self.clear_latest();
        self.clear_body_feedback();
        device.sample = None;
    }

    fn set_fault(&self, device: &mut Device, error: io::Error) {
        device.passive = None;
        self.revoke_feedback(device);
        device.fault.get_or_insert(error);
    }

    fn set_fault_with(&self, device: &mut Device, error: impl FnOnce() -> io::Error) {
        device.passive = None;
        self.revoke_feedback(device);
        device.fault.get_or_insert_with(error);
    }

    /// Revoke active powered-handoff support if expired, lost, or faulted.
    /// Returns `Some(needs_retry_sleep)` when a cutoff transition occurred.
    fn handle_powered_support_cutoff(
        &self,
        device: &mut Device,
        started: Instant,
        next: Option<Instant>,
    ) -> Option<bool> {
        let end = device.powered_until?;
        if !(started >= end
            || device.fault.is_some()
            || (next.is_some_and(|due| started >= due)
                && !device.plant.powered_handoff_supported().unwrap_or(false)))
        {
            return None;
        }
        device.passive = None;
        self.revoke_feedback(device);
        match device.plant.disable() {
            Ok(()) => {
                device.powered_until = None;
                self.set_fault_with(device, || {
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        "Prepared powered support expired or was lost",
                    )
                });
                self.changed.notify();
                Some(false)
            }
            Err(error) => {
                // No physics step or transfer may proceed. Keep the original
                // cutoff armed until the plant confirms removal of control.
                self.set_fault(device, error);
                self.changed.notify();
                Some(true)
            }
        }
    }

    fn in_standby(&self) -> bool {
        self.observations
            .read()
            .unwrap()
            .as_ref()
            .is_some_and(|obs| (obs.in_standby)())
    }

    fn publish_body(&self, _device: &Device, snapshot: &Sample) -> io::Result<()> {
        let Some(publisher) = &self.body_publisher else {
            return Ok(());
        };
        let mut publisher = publisher.lock();
        if publisher
            .last_sample
            .is_none_or(|previous| snapshot.observed > previous)
        {
            publisher.feedback.publish(Some(BodyObservation {
                first_observed: snapshot.observed,
                last_observed: snapshot.observed,
                angular_velocity_rad_per_s: snapshot.angular_velocity,
                projected_gravity: snapshot.gravity,
                orientation_wxyz: Some(snapshot.root_orientation_wxyz),
            }))?;
            publisher.last_sample = Some(snapshot.observed);
        }
        Ok(())
    }

    fn clear_body_feedback(&self) {
        if let Some(publisher) = &self.body_publisher {
            let publisher = publisher.lock();
            let _ = publisher.feedback.publish(None);
        }
    }

    fn fresh_sample(&self, device: &Device) -> io::Result<Arc<Sample>> {
        if let Some(sample) = self.latest_sample.load_full()
            && sample.observed.elapsed() <= self.observation_period
        {
            return Ok(sample);
        }
        let sample = Arc::new(device.plant.sample()?);
        self.record_latest(&sample);
        Ok(sample)
    }

    fn ensure_gimbal_released(&self, device: &Device) -> io::Result<()> {
        if !device.gimbal.is_released() || device.plant.torque_enabled()?.1 {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Simulation reset requires gimbal control to be released with torque off",
            ));
        }
        Ok(())
    }
}

impl HeadGimbalBridge {
    fn lock_device_fenced(
        &self,
        is_closed: &dyn Fn() -> bool,
        deadline: Instant,
    ) -> io::Result<MutexGuard<'_, Device>> {
        const POLL_SLICE: Duration = Duration::from_millis(2);
        let closed_err = || {
            io::Error::new(
                io::ErrorKind::Interrupted,
                "Gimbal admission fence is closed",
            )
        };
        let device = loop {
            if is_closed() {
                return Err(closed_err());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            if let Some(guard) = self
                .0
                .device
                .try_lock_until((now + POLL_SLICE).min(deadline))
            {
                break guard;
            }
        };
        if is_closed() {
            return Err(closed_err());
        }
        if device.stopping {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "MuJoCo simulation stopped",
            ));
        }
        if let Some(fault) = &device.fault {
            return Err(io::Error::new(fault.kind(), fault.to_string()));
        }
        Ok(device)
    }
}

impl crate::gimbal::HeadActuator for HeadGimbalBridge {
    fn head_limits_and_home(&self) -> io::Result<([[f64; 2]; 3], [f64; 3])> {
        let device = self.0.device.lock();
        let limits: [[f64; 2]; 3] = device
            .plant
            .head_limits
            .as_slice()
            .try_into()
            .map_err(|_| invalid("Simulation head gimbal requires three configured head axes"))?;
        let home: [f64; 3] =
            device.plant.head_home.as_slice().try_into().map_err(|_| {
                invalid("Simulation head gimbal requires three configured head axes")
            })?;
        Ok((limits, home))
    }

    fn acquire_head(&self, deadline: Instant) -> io::Result<()> {
        let mut device = self.0.available_device(deadline)?;
        if !device.gimbal.is_released() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Simulation head gimbal is already acquired",
            ));
        }
        device.gimbal = GimbalState::Acquired { active: false };
        Ok(())
    }

    fn release_head(&self, deadline: Instant) -> io::Result<()> {
        let mut device = device_before(&self.0, deadline)?;
        let result = device.plant.disable_head();
        self.0.clear_latest();
        if result.is_ok() {
            device.gimbal = GimbalState::Released;
        }
        self.0.changed.notify();
        result
    }

    fn set_head_target(
        &self,
        targets_rad: [f64; 3],
        is_closed: &dyn Fn() -> bool,
        deadline: Instant,
    ) -> io::Result<()> {
        let mut device = self.lock_device_fenced(is_closed, deadline)?;
        before(deadline)?;
        device.plant.set_head_target(targets_rad, deadline)?;
        device.gimbal = GimbalState::Acquired { active: true };
        self.0.clear_latest();
        self.0.changed.notify();
        Ok(())
    }

    fn disable_head(&self, deadline: Instant) -> io::Result<()> {
        let mut device = device_before(&self.0, deadline)?;
        device.plant.disable_head()?;
        if !device.gimbal.is_released() {
            device.gimbal = GimbalState::Acquired { active: false };
        }
        self.0.clear_latest();
        self.0.changed.notify();
        Ok(())
    }

    fn read_head_state_fenced(
        &self,
        is_closed: &dyn Fn() -> bool,
        deadline: Instant,
    ) -> io::Result<HeadState> {
        let device = self.lock_device_fenced(is_closed, deadline)?;
        let sample = self.0.fresh_sample(&device)?;
        drop(device);
        let positions_rad: [f64; 3] = sample
            .head_positions
            .as_slice()
            .try_into()
            .map_err(|_| invalid("MuJoCo sample lacks three head axes"))?;
        let velocities_rad_s: [f64; 3] = sample
            .head_velocities
            .as_slice()
            .try_into()
            .map_err(|_| invalid("MuJoCo sample lacks three head axes"))?;
        Ok(HeadState {
            positions_rad,
            velocities_rad_s,
            enabled: sample.head_enabled,
            observed_at: sample.observed,
        })
    }
}

impl HeadGimbalBridge {
    fn to_body_sample(sample: &Sample) -> onboard_hardware_sdk::gimbal::BodySample {
        onboard_hardware_sdk::gimbal::BodySample {
            source_generation: 1,
            source_time_ns: sample.ns,
            uncertainty_ns: 0,
            orientation_wxyz: sample.root_orientation_wxyz.map(|v| v as f32),
            angular_velocity_rad_per_s: sample.angular_velocity.map(|v| v as f32),
        }
    }

    pub(crate) fn body_attitude_sample(&self) -> Option<onboard_hardware_sdk::gimbal::BodySample> {
        if let Some(sample) = self.0.latest_sample.load_full()
            && sample.observed.elapsed() <= self.0.observation_period
        {
            return Some(Self::to_body_sample(&sample));
        }
        let device = self
            .0
            .device
            .try_lock_until(Instant::now() + Duration::from_millis(20))?;
        if device.stopping || device.fault.is_some() {
            return None;
        }
        let sample = self.0.fresh_sample(&device).ok()?;
        Some(Self::to_body_sample(&sample))
    }
}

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
    gimbal_host: Option<crate::gimbal::EmbeddedGimbal>,
    passive_worker: Option<JoinHandle<()>>,
    binding: Arc<Binding>,
    feedback_limit_margin_rad: f64,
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
        let mut next_gimbal_step = next_idle_pose;
        loop {
            let mut device = self.device.lock();
            if device.stopping {
                return;
            }
            let started = Instant::now();
            let next = device.passive.as_ref().map(|clock| clock.next);
            if let Some(needs_retry_sleep) =
                self.handle_powered_support_cutoff(&mut device, started, next)
            {
                if needs_retry_sleep {
                    drop(device);
                    thread::sleep(self.timestep);
                }
                continue;
            }
            let idle = self.writer.lock().is_none();
            let standby_enabled = self.body_publisher.is_some();
            if idle
                && standby_enabled
                && started >= next_standby_body
                && next.is_none_or(|next| started < next)
            {
                next_standby_body = started + self.observation_period;
                if self.in_standby() {
                    let sample = if device.fault.is_some() {
                        Err(io::ErrorKind::NotConnected.into())
                    } else if device.passive.is_some() {
                        device
                            .sample
                            .clone()
                            .ok_or_else(|| io::ErrorKind::WouldBlock.into())
                    } else {
                        // Do not let a previously cached reset frame replace this
                        // newer measurement when the next ordinary read starts.
                        device.sample = None;
                        self.fresh_sample(&device)
                    };
                    if sample
                        .and_then(|sample| self.publish_body(&device, &sample))
                        .is_err()
                    {
                        self.clear_body_feedback();
                    }
                    next_idle_pose = started + IDLE_POSE_PERIOD;
                }
                MutexGuard::unlock_fair(device);
                continue;
            }
            let standby_wake = (idle && standby_enabled).then_some(next_standby_body);
            let Some(next) = next else {
                let gimbal_running = idle && device.fault.is_none() && device.gimbal.is_active();
                if gimbal_running {
                    if started < next_gimbal_step {
                        let wake =
                            standby_wake.map_or(next_gimbal_step, |s| next_gimbal_step.min(s));
                        self.changed.wait(device, Some(wake));
                        continue;
                    }
                    match device.plant.advance_passive() {
                        Ok(sample) => {
                            let sample = Arc::new(sample);
                            self.record_latest(&sample);
                            device.sample = Some(sample);
                            next_gimbal_step = started + self.timestep;
                            next_idle_pose = started + IDLE_POSE_PERIOD;
                        }
                        Err(error) => {
                            self.set_fault(&mut device, error);
                        }
                    }
                    self.changed.notify();
                    MutexGuard::unlock_fair(device);
                    continue;
                }
                if device.fault.is_some() || !device.plant.publishes_pose() || !idle {
                    self.changed.wait(device, standby_wake);
                } else if started < next_idle_pose {
                    let wake = standby_wake.map_or(next_idle_pose, |s| next_idle_pose.min(s));
                    self.changed.wait(device, Some(wake));
                } else {
                    // Publish a real idle pose without advancing physics or
                    // replacing the feedback used by Control.
                    if let Ok(sample) = device.plant.sample() {
                        self.record_latest(&Arc::new(sample));
                    }
                    next_idle_pose = started + IDLE_POSE_PERIOD;
                    MutexGuard::unlock_fair(device);
                }
                continue;
            };
            if device.fault.is_some() {
                device.passive = None;
                self.changed.wait(device, standby_wake);
                continue;
            }
            if started < next {
                let wake = device.powered_until.map_or(next, |end| next.min(end));
                self.changed
                    .wait(device, Some(standby_wake.map_or(wake, |s| wake.min(s))));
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
                    self.record_latest(&sample);
                    device.sample = Some(sample);
                }
                Err(error) => {
                    device.passive = None;
                    self.set_fault(&mut device, error);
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
                && sample.observed >= requested_at
            {
                before(deadline)?;
                self.publish_body(&device, sample)?;
                return Ok(Arc::clone(sample));
            }
            if device.passive.is_none() {
                let mut sample = device.plant.sample()?;
                // Synchronous standby read happens after requested_at; absorb sub-millisecond
                // monotonic/Instant clock-anchor bracket jitter without hiding real stale data.
                if sample.observed < requested_at
                    && requested_at.saturating_duration_since(sample.observed)
                        <= Duration::from_millis(2)
                {
                    sample.observed = requested_at;
                }
                before(deadline)?;
                let sample = Arc::new(sample);
                self.record_latest(&sample);
                self.publish_body(&device, &sample)?;
                return Ok(sample);
            }
            // Passive reads may wait for the clock's next sample. Their
            // deadlines and arrival order cannot advance that clock.
            self.changed.wait(device, Some(deadline));
        }
    }

    fn publish_handoff_sample(
        &self,
        device: &mut Device,
        generation: u64,
        sample: &Arc<Sample>,
    ) -> io::Result<()> {
        let writer = self.writer.lock();
        if !writer
            .as_ref()
            .is_some_and(|active| active.generation == generation && !active.closing)
            || device.fenced.is_some()
            || device.fault.is_some()
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        self.record_latest(sample);
        device.sample = Some(Arc::clone(sample));
        self.publish_body(device, sample)?;
        drop(writer);
        Ok(())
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
        let sample = Arc::new(sample);
        self.record_latest(&sample);
        device.sample = Some(sample);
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
            if let Err(error) = device.plant.disable() {
                self.0
                    .set_fault(&mut device, io::Error::new(error.kind(), error.to_string()));
                self.0.changed.notify();
                return Err(error);
            }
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
            self.0.revoke_feedback(&mut device);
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
        shared.ensure_gimbal_released(&device)?;
        before(reset_end)?;
        let result = device.plant.apply_reset_pose(
            generation,
            None,
            reset_end,
            &mut progress.started,
            |started| {
                *started = true;
                shared.clear_latest();
                shared.clear_body_feedback();
                Ok(())
            },
            |event| {
                let _ = shared.event_log.try_send(event);
            },
        );
        match result {
            Ok(sample) => {
                let sample = Arc::new(sample);
                device.fenced.as_mut().unwrap().reset = true;
                device.passive = None;
                device.fault = None;
                shared.record_latest(&sample);
                device.sample = Some(sample);
            }
            Err(error) if error.kind() == io::ErrorKind::TimedOut => return Err(error),
            Err(error) => {
                device.passive = None;
                shared.set_fault(&mut device, io::Error::new(error.kind(), error.to_string()));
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
                gimbal: GimbalState::Released,
            }),
            latest_sample: ArcSwapOption::empty(),
            body_publisher: body.map(|feedback| {
                Mutex::new(BodyPublisher {
                    feedback,
                    last_sample: None,
                })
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
            gimbal_host: None,
            passive_worker: Some(passive_worker),
            binding: Arc::new(binding),
            feedback_limit_margin_rad,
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
        shared.ensure_gimbal_released(&device)?;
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

    pub(crate) fn head_gimbal_bridge(&self) -> HeadGimbalBridge {
        HeadGimbalBridge(Arc::clone(&self.revocation.0))
    }

    pub(crate) fn attach_gimbal_host(&mut self, host: crate::gimbal::EmbeddedGimbal) {
        self.gimbal_host = Some(host);
    }

    pub fn observations(&self) -> SimulationObservations {
        Arc::clone(&self.revocation.0.observations)
    }

    pub fn prepare_powered_handoff(
        &mut self,
        preparation: &PoweredHandoffPreparation,
        authorize: &dyn Fn() -> io::Result<()>,
        mark_mutated: &dyn Fn(),
        commit: &mut CommitPoweredHandoff<'_>,
    ) -> io::Result<u64> {
        let shared = Arc::clone(&self.revocation.0);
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
        let policy = Arc::clone(
            self.entry_policies
                .get(&preparation.next_mode)
                .ok_or_else(|| invalid("Powered handoff requires a bound policy"))?,
        );
        let limits: Vec<[f64; 2]> = preparation.axes.iter().map(|a| a.limits_rad).collect();
        let check = || -> io::Result<()> {
            before(preparation.end)?;
            authorize()?;
            if !shared.active(generation) {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
            Ok(())
        };
        let mut backend = SimulationHandoffBackend {
            body: self,
            shared: Arc::clone(&shared),
            generation,
            scope,
            limits,
            preparation,
            policy,
            check: &check,
            last_sample: None,
            previous_sample: None,
        };
        run_powered_handoff(&mut backend, preparation, &check, mark_mutated, commit)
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
        if shared.writer.lock().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Idle simulation reset requires body and gimbal to be writer-free with torque off",
            ));
        }
        if !device.gimbal.is_released() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Simulation reset requires gimbal control to be released with torque off",
            ));
        }
        let (body_enabled, head_enabled) = device.plant.torque_enabled()?;
        if body_enabled || head_enabled {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "Idle simulation reset requires body and gimbal to be writer-free with torque off",
            ));
        }
        let result = device.plant.apply_reset_pose(
            self.generation,
            target,
            deadline,
            started,
            |started| {
                authorize(started)?;
                before(deadline).inspect_err(|_| *started = false)?;
                shared.clear_latest();
                Ok(())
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
            shared.clear_latest();
            device.fault = result
                .as_ref()
                .err()
                .map(|error| io::Error::new(error.kind(), error.to_string()));
            shared.changed.notify();
            shared.clear_body_feedback();
        }
        result.map(drop)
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
            let batch = self.feedback_batch(&snapshot, scope, source);
            Ok((batch, snapshot))
        })();
        if result.is_err() {
            self.revocation.0.clear_body_feedback();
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
                        torque_verified_at: Some(snapshot.observed),
                        alarm: false,
                        first_observed_at: snapshot.observed,
                        last_observed_at: snapshot.observed,
                        position_rad: Some(positions[index]),
                        velocity_rad_per_s: Some(velocities[index]),
                        current_a: snapshot.current_a[index],
                        voltage_v: snapshot.voltage_v[index],
                        temperature_c: None,
                        status_flags: None,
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
                            shared.set_fault(
                                &mut device,
                                io::Error::new(error.kind(), error.to_string()),
                            );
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
                .is_some_and(|through| tx.request.get() <= through)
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
        if let Some(mut gimbal) = self.gimbal_host.take()
            && let Err(error) = gimbal.shutdown()
        {
            eprintln!("Embedded simulated gimbal: {error}");
        }
        let shared = &self.revocation.0;
        {
            let mut device = shared.device.lock();
            device.stopping = true;
            shared.clear_latest();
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
        let current = tx.generation.get() == self.generation;
        let crossed_cycle = current
            && self.revocation.0.active(tx.generation.get())
            && self.cycle.as_ref().is_some_and(|cycle| {
                cycle.transaction.generation == tx.generation
                    && cycle.transaction.request <= tx.request
            });
        if crossed_cycle
            && self
                .cycle
                .as_ref()
                .is_some_and(|cycle| Instant::now() < cycle.deadline)
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if current {
            self.retired_through = Some(
                self.retired_through
                    .map_or(tx.request.get(), |through| through.max(tx.request.get())),
            );
            if crossed_cycle {
                self.cycle = None;
            }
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

/// Hardware-neutral mode actuation and powered handoff wired into `onboard-robot-control-core`.
pub struct SimulationActuation;

impl BodyActuation<Body> for SimulationActuation {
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

    fn powered_source_ready(
        &self,
        revocation: &Revocation,
        generation: u64,
        stopped_velocity_rad_per_s: f64,
        max_feedback_age: Duration,
    ) -> io::Result<bool> {
        revocation.powered_source_ready(generation, stopped_velocity_rad_per_s, max_feedback_age)
    }

    fn prepare_powered_handoff(
        &self,
        body: &mut Body,
        preparation: &PoweredHandoffPreparation,
        authorize: &dyn Fn() -> io::Result<()>,
        mark_mutated: &dyn Fn(),
        commit: &mut CommitPoweredHandoff<'_>,
    ) -> io::Result<u64> {
        body.prepare_powered_handoff(preparation, authorize, mark_mutated, commit)
    }
}

/// Simulation dynamics implementation wired into `onboard-robot-control-core`.
pub struct SimulationDynamics {
    pub capture_confirmation: bool,
}

impl BodyDynamics<Body> for SimulationDynamics {
    fn verify_fresh_world(&self, body: &Body, binding: &str) -> io::Result<Instant> {
        body.verify_fresh_world(binding)
    }

    fn observations(&self, body: &Body) -> SimulationObservations {
        body.observations()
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

struct SimulationHandoffBackend<'a> {
    body: &'a mut Body,
    shared: Arc<Shared>,
    generation: u64,
    scope: Vec<usize>,
    limits: Vec<[f64; 2]>,
    preparation: &'a PoweredHandoffPreparation,
    policy: Arc<crate::locomotion::LocomotionPolicy>,
    check: &'a dyn Fn() -> io::Result<()>,
    last_sample: Option<Sample>,
    previous_sample: Option<Sample>,
}

impl SimulationHandoffBackend<'_> {
    fn to_observation(&self, frame: &Sample) -> io::Result<HandoffObservation> {
        self.body.validate_handoff_feedback(
            frame,
            &self.scope,
            &self.limits,
            self.preparation.feedback_limit_margin_rad,
        )?;
        let (encoder_positions, encoder_velocities) = frame.joint_feedback();
        Ok(HandoffObservation {
            positions_rad: self
                .scope
                .iter()
                .map(|&axis| frame.positions[axis])
                .collect(),
            velocities_rad_per_s: self
                .scope
                .iter()
                .map(|&axis| frame.velocities[axis])
                .collect(),
            secondary_positions_rad: Some(
                self.scope
                    .iter()
                    .map(|&axis| encoder_positions[axis])
                    .collect(),
            ),
            secondary_velocities_rad_per_s: Some(
                self.scope
                    .iter()
                    .map(|&axis| encoder_velocities[axis])
                    .collect(),
            ),
            earliest_ns: frame.ns,
            latest_ns: frame.ns,
            observed_at: frame.observed,
            step: frame.pose.step,
        })
    }
}

impl PoweredHandoffBackend for SimulationHandoffBackend<'_> {
    fn step_period(&self) -> Duration {
        self.shared.timestep
    }

    fn initial_state(&mut self, end: Instant) -> io::Result<(Vec<f64>, HandoffObservation)> {
        let device = self.shared.available_device(end)?;
        if !device.plant.powered_handoff_supported()? {
            return Err(invalid("Powered handoff lost real ground support"));
        }
        let source = device.plant.powered_handoff_targets()?;
        if source.len() != self.scope.len() {
            return Err(invalid(
                "Powered handoff source has a different joint scope",
            ));
        }
        let frame = device.plant.sample()?;
        let obs = self.to_observation(&frame)?;
        self.last_sample = Some(frame);
        Ok((source, obs))
    }

    fn settle_source_step(
        &mut self,
        source_targets_rad: &[f64],
        limits_rad: &[[f64; 2]],
        end: Instant,
        mark_mutated: &dyn Fn(),
    ) -> io::Result<(Instant, HandoffObservation)> {
        mark_mutated();
        self.command_step(source_targets_rad, limits_rad, end)
    }

    fn command_step(
        &mut self,
        targets_rad: &[f64],
        limits_rad: &[[f64; 2]],
        end: Instant,
    ) -> io::Result<(Instant, HandoffObservation)> {
        let device = self.shared.available_device(end)?;
        let (started, sample) =
            device
                .plant
                .powered_handoff_step(targets_rad, limits_rad, self.check)?;
        let obs = self.to_observation(&sample)?;
        self.previous_sample = self.last_sample.replace(sample);
        Ok((started, obs))
    }

    fn activate_receiving_mode(&mut self, next_mode: &str, end: Instant) -> io::Result<u64> {
        let device = self.shared.available_device(end)?;
        device
            .plant
            .select_powered_handoff_mode(next_mode, self.check)
    }

    fn finalize_handoff(
        &mut self,
        _final_obs: &HandoffObservation,
        _final_targets_rad: &[f64],
    ) -> io::Result<(Batch, Box<dyn onboard_robot_control_sdk::PolicyState>)> {
        let frame = self
            .last_sample
            .take()
            .ok_or_else(|| invalid("Missing powered preparation sample"))?;
        let sent = self.previous_sample.as_ref().unwrap_or(&frame);
        let (_, velocities) = sent.joint_feedback();
        let mut device = self.shared.available_device(self.preparation.end)?;
        if !self.shared.active(self.generation) || device.fenced.is_some() {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let state = self.policy.powered_state(
            &device.plant.powered_handoff_targets()?,
            &velocities[..self.scope.len()],
        )?;
        let sample = Arc::new(frame);
        self.shared
            .publish_handoff_sample(&mut device, self.generation, &sample)?;
        let batch = self
            .body
            .feedback_batch(&sample, |_| true, JointFeedbackSource::Encoder);
        Ok((batch, state))
    }

    fn retag_writer(&mut self, valid_through: Instant) -> io::Result<u64> {
        let mut device = self.shared.available_device(self.preparation.end)?;
        let mut writer = self.shared.writer.lock();
        let active = writer
            .as_mut()
            .filter(|writer| writer.generation == self.generation && !writer.closing)
            .ok_or(io::ErrorKind::PermissionDenied)?;
        before(self.preparation.end.min(valid_through))?;
        let generation = self
            .body
            .generation
            .checked_add(1)
            .ok_or_else(|| io::Error::other("Writer generation exhausted"))?;
        self.body.generation = generation;
        active.generation = generation;
        device.fenced = None;
        device.powered_until = Some(self.preparation.end);
        device.passive = Some(PassiveClock {
            stopped_generation: None,
            next: Instant::now() + self.shared.timestep,
        });
        self.shared.changed.notify();
        self.body.cycle = None;
        self.body.retired_through = None;
        Ok(generation)
    }

    fn on_windows(&mut self, windows: &[HandoffWindowRecord]) {
        let _ = self.shared.event_log.try_send(serde_json::json!({
            "event": "powered_handoff_windows",
            "predecessor_generation": self.generation,
            "next_mode": self.preparation.next_mode,
            "windows": windows,
        }));
    }

    fn format_diagnostic(&self, _obs: &HandoffObservation) -> String {
        let Some(frame) = &self.last_sample else {
            return String::new();
        };
        let (encoder_positions, encoder_velocities) = frame.joint_feedback();
        let physical = handoff_feedback(self.preparation, &frame.positions, &frame.velocities);
        let encoder = handoff_feedback(self.preparation, encoder_positions, encoder_velocities);
        format!("physical [{physical}], encoder [{encoder}]")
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
                            torque_verified_at: Some(now),
                            alarm: false,
                            first_observed_at: now,
                            last_observed_at: now,
                            position_rad: Some(position_rad),
                            velocity_rad_per_s: Some(0.0),
                            current_a: None,
                            voltage_v: None,
                            temperature_c: None,
                            status_flags: None,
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

    #[test]
    fn retired_watermark_covers_skipped_numbers_revoke_and_takeover() {
        use arc_swap::ArcSwapOption;
        use onboard_hardware_sdk::{Generation, RequestNumber, joint::Goal};

        let binding = test_binding();
        let plant = Plant::test_stub(
            binding.joints.iter().map(|j| j.name.clone()).collect(),
            binding
                .joints
                .iter()
                .map(|j| j.position_limits_rad.unwrap())
                .collect(),
        );
        let (event_log, _events) = mpsc::sync_channel::<serde_json::Value>(2);
        let shared = Arc::new(Shared {
            timestep: plant.timestep,
            observation_period: plant.timestep,
            observations: Default::default(),
            device: Mutex::new(Device {
                plant,
                sample: None,
                passive: None,
                powered_until: None,
                fenced: None,
                fault: None,
                stopping: false,
                gimbal: GimbalState::Released,
            }),
            latest_sample: ArcSwapOption::empty(),
            body_publisher: None,
            changed: SampleChange::default(),
            writer: Mutex::new(Some(Writer {
                generation: 42,
                scope: vec![0, 1],
                closing: false,
            })),
            event_log,
            capture: None,
        });
        let mut body = Body {
            run_binding: "sim-test".into(),
            startup_deadline: Instant::now() + Duration::from_secs(5),
            trace: None,
            trace_pending: None,
            entry_policies: BTreeMap::new(),
            revocation: Revocation(Arc::clone(&shared)),
            gimbal_host: None,
            passive_worker: None,
            binding: Arc::new(binding.clone()),
            feedback_limit_margin_rad: 0.02,
            cycle: None,
            originals: BTreeMap::new(),
            retired_through: None,
            receipt_capacity: 8,
            generation: 42,
        };

        let gen1 = Generation(42);
        let mk_tx = |g: Generation, r: u64| Transaction::new(g, RequestNumber(r));
        let future = || Instant::now() + Duration::from_secs(5);
        let goals = |a: f64, b: f64| {
            JointCommand::Positions(vec![
                Goal {
                    id: 1,
                    position_rad: a,
                },
                Goal {
                    id: 2,
                    position_rad: b,
                },
            ])
        };
        let insert_confirmed =
            |body: &mut Body, tx: Transaction, cmd: JointCommand, dl: Instant| {
                let observed_at = Instant::now();
                let receipt = JointReceipt {
                    transaction: tx,
                    axes: vec![
                        AxisReceipt {
                            id: 1,
                            transmission: Transmission::Sent,
                            adoption: Adoption::Adopted,
                            observed_at,
                            evidence: String::new(),
                        },
                        AxisReceipt {
                            id: 2,
                            transmission: Transmission::Sent,
                            adoption: Adoption::Adopted,
                            observed_at,
                            evidence: String::new(),
                        },
                    ],
                };
                body.originals.insert(
                    tx,
                    Original {
                        command: cmd,
                        deadline: dl,
                        receipt,
                    },
                );
            };
        let stage_cycle = |body: &mut Body, tx: Transaction, dl: Instant| {
            let batch = Arc::new(test_batch(&binding, [0.0, 0.0]));
            let sample = Arc::new(Sample::test_sample(
                vec![0.0, 0.0],
                vec![0.0, 0.0],
                vec![true, true],
            ));
            body.cycle = Some(Cycle {
                transaction: tx,
                deadline: dl,
                context: Vec::new(),
                batch,
                sample,
                actuation: ActuationPhase::Primary,
            });
        };

        // Req 1: retained HoldAndEnable; Req 10: retained Positions; Req 12: confirmed & retired.
        let req1 = mk_tx(gen1, 1);
        let end1 = future();
        insert_confirmed(&mut body, req1, JointCommand::HoldAndEnable, end1);

        let req10 = mk_tx(gen1, 10);
        let end10 = future();
        insert_confirmed(&mut body, req10, goals(0.05, -0.05), end10);

        let req12 = mk_tx(gen1, 12);
        let end12 = future();
        insert_confirmed(&mut body, req12, goals(0.06, -0.06), end12);
        body.retire_cycle_receipt(req12).unwrap();
        assert_eq!(body.retired_through, Some(12));

        // Skipped req 11: AlreadyExists on read_cycle & submit_guarded, no-op on retire.
        let req11 = mk_tx(gen1, 11);
        assert!(body.query(req11).is_none());
        assert_eq!(
            body.read_cycle(req11, &[], future()).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            body.submit_guarded(req11, goals(0.05, -0.05), future(), || Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        body.retire_cycle_receipt(req11).unwrap();

        // Retained req 1 (Hold) & req 10 (Positions) below watermark preserve query & replay.
        assert_eq!(
            body.submit_guarded(
                req1,
                JointCommand::HoldAndEnable,
                end1,
                || -> io::Result<()> { panic!("retained Hold replay must not invoke guard") }
            )
            .unwrap()
            .transaction,
            req1
        );
        assert_eq!(
            body.retire_cycle_receipt(req1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            body.submit_guarded(req10, goals(0.05, -0.05), end10, || -> io::Result<()> {
                panic!("retained Positions replay must not invoke guard")
            })
            .unwrap()
            .transaction,
            req10
        );
        body.retire_cycle_receipt(req10).unwrap();
        assert_eq!(body.retired_through, Some(12));

        // Live prepared cycle crossed by retirement (15 <= 20) -> WouldBlock; higher (25 > 20) -> Ok.
        let req20 = mk_tx(gen1, 20);
        insert_confirmed(&mut body, req20, goals(0.07, -0.07), future());
        let req15 = mk_tx(gen1, 15);
        stage_cycle(&mut body, req15, future());
        assert_eq!(
            body.retire_cycle_receipt(req20).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert!(body.query(req20).is_some());
        body.discard_cycle(req15);

        let req25 = mk_tx(gen1, 25);
        stage_cycle(&mut body, req25, future());
        body.retire_cycle_receipt(req20).unwrap();
        assert!(body.query(req20).is_none());
        assert!(body.cycle.as_ref().is_some_and(|c| c.transaction == req25));
        body.discard_cycle(req25);

        // Long-running 100 gapped retirements (stride 2, 12.5x capacity=8) stay O(1) bounded.
        for i in 0u64..100 {
            let r = mk_tx(gen1, 100 + i * 2);
            insert_confirmed(&mut body, r, goals(0.05, -0.05), future());
            body.retire_cycle_receipt(r).unwrap();
        }
        assert_eq!(body.retired_through, Some(298));
        assert_eq!(
            body.read_cycle(mk_tx(gen1, 297), &[], future())
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );

        // Post-revoke BEFORE next writer takeover: retired numbers still return AlreadyExists
        // on BOTH read_cycle & submit_guarded, repeat retire is no-op, retained req 1 replays,
        // and unretired req 999 above watermark hits PermissionDenied.
        shared.writer.lock().take();
        assert_eq!(
            body.read_cycle(req11, &[], future()).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            body.submit_guarded(req11, goals(0.05, -0.05), future(), || Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        body.retire_cycle_receipt(req11).unwrap();
        assert_eq!(
            body.submit_guarded(
                req1,
                JointCommand::HoldAndEnable,
                end1,
                || -> io::Result<()> {
                    panic!("retained Hold replay after revoke must not invoke guard")
                }
            )
            .unwrap()
            .transaction,
            req1
        );
        assert_eq!(
            body.read_cycle(mk_tx(gen1, 999), &[], future())
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // Post-takeover (new generation 43 acquired): stale gen1 fails normal generation gate.
        let gen2 = body.acquire_joints(&[1, 2], future()).unwrap();
        assert_eq!(gen2.get(), 43);
        assert_eq!(body.retired_through, None);
        assert_eq!(
            body.read_cycle(req11, &[], future()).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            body.submit_guarded(req11, goals(0.05, -0.05), future(), || Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            body.retire_cycle_receipt(req11).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn world_reset_is_refused_while_gimbal_is_acquired_or_active() {
        let binding = test_binding();
        let plant = Plant::test_stub(
            vec!["hip".into(), "knee".into()],
            vec![[-1.0, 1.0], [-1.0, 1.0]],
        );
        let (event_log, _events) = mpsc::sync_channel(2);
        let shared = Arc::new(Shared {
            timestep: plant.timestep,
            observation_period: plant.timestep,
            observations: Default::default(),
            device: Mutex::new(Device {
                plant,
                sample: None,
                passive: None,
                powered_until: None,
                fenced: Some(Fenced {
                    generation: 42,
                    reset: false,
                }),
                fault: None,
                stopping: false,
                gimbal: GimbalState::Acquired { active: false },
            }),
            latest_sample: ArcSwapOption::empty(),
            body_publisher: None,
            changed: SampleChange::default(),
            writer: Mutex::new(None),
            event_log,
            capture: None,
        });
        let mut body = Body {
            run_binding: "sim-test".into(),
            startup_deadline: Instant::now() + Duration::from_secs(5),
            trace: None,
            trace_pending: None,
            entry_policies: BTreeMap::new(),
            revocation: Revocation(Arc::clone(&shared)),
            gimbal_host: None,
            passive_worker: None,
            binding: Arc::new(binding),
            feedback_limit_margin_rad: 0.02,
            cycle: None,
            originals: BTreeMap::new(),
            retired_through: None,
            receipt_capacity: 8,
            generation: 42,
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut started = false;

        // While gimbal is acquired (idle or active), reset_idle fails closed with WouldBlock before authorization.
        for gimbal in [
            GimbalState::Acquired { active: false },
            GimbalState::Acquired { active: true },
        ] {
            shared.device.lock().gimbal = gimbal;
            let err = body
                .reset_idle(None, deadline, &mut started, &|_| {
                    panic!("reset_idle must not authorize while gimbal is acquired")
                })
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
            assert!(!started);

            let mut progress = ResetProgress {
                fenced: true,
                started: false,
            };
            let err = body
                .revocation
                .reset_cancel(42, deadline, &mut progress, &mut || Ok(deadline))
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
            assert!(!progress.started);

            shared.device.lock().fenced = None;
            let err = body.verify_fresh_world("sim-test").unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
            shared.device.lock().fenced = Some(Fenced {
                generation: 42,
                reset: false,
            });
        }

        // Faulting the device must immediately invalidate the lock-free latest_sample fast path.
        let sample = Arc::new(Sample::test_sample(
            vec![0.0; 2],
            vec![0.0; 2],
            vec![false; 2],
        ));
        shared.record_latest(&sample);
        let bridge = HeadGimbalBridge(Arc::clone(&shared));
        assert!(bridge.body_attitude_sample().is_some());
        {
            let mut device = shared.device.lock();
            shared.set_fault(&mut device, io::Error::other("simulated advance failure"));
        }
        assert!(bridge.body_attitude_sample().is_none());
    }

    #[test]
    fn powered_support_cutoff_revokes_body_feedback_and_preserves_first_fault() {
        let make_shared = |supported: bool, disable_ok: bool| {
            let plant = Plant::test_stub_with_powered(
                vec!["hip".into(), "knee".into()],
                vec![[-1.0, 1.0], [-1.0, 1.0]],
                supported,
                disable_ok,
            );
            let (event_log, _events) = mpsc::sync_channel(2);
            Arc::new(Shared {
                timestep: plant.timestep,
                observation_period: plant.timestep,
                observations: Default::default(),
                device: Mutex::new(Device {
                    plant,
                    sample: None,
                    passive: None,
                    powered_until: None,
                    fenced: None,
                    fault: None,
                    stopping: false,
                    gimbal: GimbalState::Released,
                }),
                latest_sample: ArcSwapOption::empty(),
                body_publisher: Some(Mutex::new(BodyPublisher {
                    feedback: BodyFeedback::new(0.05).unwrap(),
                    last_sample: None,
                })),
                changed: SampleChange::default(),
                writer: Mutex::new(None),
                event_log,
                capture: None,
            })
        };
        let window = Duration::from_secs(5);
        let seed_published = |shared: &Arc<Shared>| {
            let sample = Arc::new(Sample::test_sample(
                vec![0.0; 2],
                vec![0.0; 2],
                vec![false; 2],
            ));
            shared.record_latest(&sample);
            let device = shared.device.lock();
            shared.publish_body(&device, &sample).unwrap();
            drop(device);
            shared.device.lock().sample = Some(sample);
            assert!(
                shared
                    .body_publisher
                    .as_ref()
                    .unwrap()
                    .lock()
                    .feedback
                    .available(window, window)
            );
        };

        // 1) Powered support expiration clears latest_sample, device.sample, and body_publisher.
        let expired = make_shared(true, true);
        seed_published(&expired);
        {
            let now = Instant::now();
            let mut device = expired.device.lock();
            device.powered_until = Some(now - Duration::from_millis(1));
            device.passive = Some(PassiveClock {
                stopped_generation: None,
                next: now + Duration::from_secs(1),
            });
            assert_eq!(
                expired.handle_powered_support_cutoff(
                    &mut device,
                    now,
                    Some(now + Duration::from_secs(1))
                ),
                Some(false)
            );
            assert!(device.powered_until.is_none());
            assert!(device.sample.is_none());
            assert_eq!(
                device.fault.as_ref().unwrap().kind(),
                io::ErrorKind::TimedOut
            );
        }
        assert!(expired.latest_sample.load().is_none());
        assert!(
            !expired
                .body_publisher
                .as_ref()
                .unwrap()
                .lock()
                .feedback
                .available(window, window)
        );

        // 2) Powered support loss revokes body_publisher and preserves an earlier fault reason.
        let lost = make_shared(false, true);
        seed_published(&lost);
        {
            let now = Instant::now();
            let mut device = lost.device.lock();
            device.powered_until = Some(now + Duration::from_secs(5));
            device.passive = Some(PassiveClock {
                stopped_generation: None,
                next: now,
            });
            assert_eq!(
                lost.handle_powered_support_cutoff(&mut device, now, Some(now)),
                Some(false)
            );
            assert_eq!(
                device.fault.as_ref().unwrap().kind(),
                io::ErrorKind::TimedOut
            );
        }
        assert!(lost.latest_sample.load().is_none());
        assert!(
            !lost
                .body_publisher
                .as_ref()
                .unwrap()
                .lock()
                .feedback
                .available(window, window)
        );

        // 3) Disable failure keeps powered_until armed, revokes body_publisher, and preserves first fault.
        let disable_failed = make_shared(false, false);
        seed_published(&disable_failed);
        {
            let now = Instant::now();
            let mut device = disable_failed.device.lock();
            device.powered_until = Some(now + Duration::from_secs(5));
            device.passive = Some(PassiveClock {
                stopped_generation: None,
                next: now,
            });
            device.fault = Some(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "first root cause",
            ));
            assert_eq!(
                disable_failed.handle_powered_support_cutoff(&mut device, now, Some(now)),
                Some(true)
            );
            assert!(device.powered_until.is_some());
            assert!(device.sample.is_none());
            let fault = device.fault.as_ref().unwrap();
            assert_eq!(fault.kind(), io::ErrorKind::BrokenPipe);
            assert_eq!(fault.to_string(), "first root cause");
        }
        assert!(disable_failed.latest_sample.load().is_none());
        assert!(
            !disable_failed
                .body_publisher
                .as_ref()
                .unwrap()
                .lock()
                .feedback
                .available(window, window)
        );

        // 4) Non-monotonic / post-clear publish_body must never withdraw newer BodyFeedback or error.
        let mono = make_shared(true, true);
        seed_published(&mono);
        {
            let device = mono.device.lock();
            let mut older = Sample::test_sample(vec![0.0; 2], vec![0.0; 2], vec![false; 2]);
            older.observed = Instant::now() - Duration::from_millis(50);
            mono.publish_body(&device, &older).unwrap();
            assert!(
                mono.body_publisher
                    .as_ref()
                    .unwrap()
                    .lock()
                    .feedback
                    .available(window, window),
                "older timestamp must be ignored rather than withdrawing newer BodyFeedback"
            );
            mono.clear_body_feedback();
            assert!(
                !mono
                    .body_publisher
                    .as_ref()
                    .unwrap()
                    .lock()
                    .feedback
                    .available(window, window)
            );
            // Re-publishing the old timestamp after clear must stay silent without erroring.
            mono.publish_body(&device, &older).unwrap();
            // A strictly newer timestamp recovers BodyFeedback cleanly.
            thread::sleep(Duration::from_millis(2));
            let newer = Sample::test_sample(vec![0.0; 2], vec![0.0; 2], vec![false; 2]);
            mono.publish_body(&device, &newer).unwrap();
            assert!(
                mono.body_publisher
                    .as_ref()
                    .unwrap()
                    .lock()
                    .feedback
                    .available(window, window)
            );
        }

        // 5) Revocation::revoke_all disable failure revokes feedback and stops the passive clock
        //    so subsequent passive ticks cannot repopulate latest_sample or body_publisher.
        let revoke_fail = make_shared(true, false);
        seed_published(&revoke_fail);
        {
            let mut device = revoke_fail.device.lock();
            device.passive = Some(PassiveClock {
                stopped_generation: None,
                next: Instant::now() + Duration::from_millis(1),
            });
        }
        let passive_shared = Arc::clone(&revoke_fail);
        let passive_thread = thread::spawn(move || passive_shared.run_passive());
        {
            *revoke_fail.writer.lock() = Some(Writer {
                generation: 7,
                scope: vec![0],
                closing: false,
            });
            let revocation = Revocation(Arc::clone(&revoke_fail));
            let err = revocation
                .revoke_all(Generation(7), Instant::now() + Duration::from_secs(1))
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::Other);
            let device = revoke_fail.device.lock();
            assert!(device.passive.is_none());
            assert!(device.sample.is_none());
            assert!(device.fault.is_some());
        }
        // Wait across multiple passive periods to confirm no tick repopulates feedback.
        thread::sleep(Duration::from_millis(60));
        {
            let mut device = revoke_fail.device.lock();
            assert!(device.passive.is_none());
            assert!(device.sample.is_none());
            device.stopping = true;
            revoke_fail.changed.notify();
        }
        passive_thread.join().unwrap();
        assert!(revoke_fail.latest_sample.load().is_none());
        assert!(
            !revoke_fail
                .body_publisher
                .as_ref()
                .unwrap()
                .lock()
                .feedback
                .available(window, window)
        );

        // 6) Powered handoff final sample publish must reject when writer is closing, gone, or fenced.
        let handoff = make_shared(true, true);
        let handoff_sample = Arc::new(Sample::test_sample(
            vec![0.0; 2],
            vec![0.0; 2],
            vec![false; 2],
        ));
        *handoff.writer.lock() = Some(Writer {
            generation: 9,
            scope: vec![0],
            closing: true,
        });
        {
            let mut device = handoff.device.lock();
            let err = handoff
                .publish_handoff_sample(&mut device, 9, &handoff_sample)
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            assert!(device.sample.is_none());
        }
        assert!(handoff.latest_sample.load().is_none());
        assert!(
            !handoff
                .body_publisher
                .as_ref()
                .unwrap()
                .lock()
                .feedback
                .available(window, window)
        );
        *handoff.writer.lock() = Some(Writer {
            generation: 9,
            scope: vec![0],
            closing: false,
        });
        {
            let mut device = handoff.device.lock();
            device.fenced = Some(Fenced {
                generation: 9,
                reset: false,
            });
            let err = handoff
                .publish_handoff_sample(&mut device, 9, &handoff_sample)
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            assert!(device.sample.is_none());
        }
        assert!(handoff.latest_sample.load().is_none());
    }
}
