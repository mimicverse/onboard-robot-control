// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_hardware_sdk::Transaction;
use onboard_robot_control_sdk::{ActuationPhase, monotonic_ns};
use pyo3::{ffi, prelude::*, types::PyModule};
use rustix::thread::CpuSet;
use rustix::time::{ClockId, clock_gettime};
use std::{
    io,
    mem::MaybeUninit,
    path::Path,
    sync::Once,
    time::{Duration, Instant},
};

use crate::snapshots::{Frame, RobotReader, SnapshotSource};

type PhysicalFeedbackValues = (
    u64,
    u64,
    u64,
    Vec<f64>,
    Vec<f64>,
    Vec<bool>,
    [f64; 3],
    [f64; 3],
    [f64; 3],
    [f64; 3],
    [f64; 3],
    [f64; 4],
);
type EncoderFeedback = (Vec<f64>, Vec<f64>);
type FeedbackValues = (PhysicalFeedbackValues, Option<EncoderFeedback>);

pub struct Sample {
    pub ns: u64,
    pub sampled_at_boottime_ms: u64,
    pub observed: Instant,
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
    encoder: Option<EncoderFeedback>,
    pub enabled: Vec<bool>,
    pub angular_velocity: [f64; 3],
    pub gravity: [f64; 3],
    pub root_orientation_wxyz: [f64; 4],
    pub pose: Pose,
}

impl Sample {
    pub fn joint_feedback(&self) -> (&[f64], &[f64]) {
        self.encoder
            .as_ref()
            .map(|(positions, velocities)| (positions.as_slice(), velocities.as_slice()))
            .unwrap_or((&self.positions, &self.velocities))
    }

    #[cfg(test)]
    pub(crate) fn test_sample(
        positions: Vec<f64>,
        velocities: Vec<f64>,
        enabled: Vec<bool>,
    ) -> Self {
        Self {
            ns: 1,
            sampled_at_boottime_ms: 1,
            observed: Instant::now(),
            positions,
            velocities,
            encoder: None,
            enabled,
            angular_velocity: [0.0; 3],
            gravity: [0.0, 0.0, -1.0],
            root_orientation_wxyz: [1.0, 0.0, 0.0, 0.0],
            pose: Pose {
                step: 1,
                position_world: [0.0; 3],
                velocity_world: [0.0; 3],
                forward_world: [1.0, 0.0, 0.0],
                projected_gravity: [0.0, 0.0, -1.0],
            },
        }
    }
}

#[derive(Clone, Copy)]
pub struct Pose {
    pub step: u64,
    pub position_world: [f64; 3],
    pub velocity_world: [f64; 3],
    pub forward_world: [f64; 3],
    pub projected_gravity: [f64; 3],
}

pub struct GroundPlane {
    pub origin_world: [f64; 3],
    pub normal_world: [f64; 3],
}

pub struct Plant {
    inner: Py<PyAny>,
    snapshots: Option<SnapshotSource>,
    trace_targets: bool,
    anchor: (Instant, u64),
    pub joints: Vec<String>,
    pub joint_limits: Vec<[f64; 2]>,
    pub substeps: usize,
    pub timestep: Duration,
}

fn bracket_clock_anchor() -> (Instant, u64) {
    let mut best = (Instant::now(), monotonic_ns());
    let mut best_span = Duration::MAX;
    for _ in 0..8 {
        let before = Instant::now();
        let ns = monotonic_ns();
        let after = Instant::now();
        let span = after.saturating_duration_since(before);
        if span < best_span {
            best = (before + span / 2, ns);
            best_span = span;
        }
    }
    best
}

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum CyclePhase {
    Device,
    PythonAttach,
    TargetLatch,
    Physics,
    Feedback,
    Snapshot,
    Return,
}

#[derive(Clone, Copy)]
struct PhaseTime {
    wall: Instant,
    cpu: Duration,
}

impl PhaseTime {
    fn now() -> Self {
        Self::at(Instant::now())
    }

    fn at(wall: Instant) -> Self {
        let cpu = clock_gettime(ClockId::ThreadCPUTime);
        Self {
            wall,
            cpu: Duration::new(cpu.tv_sec as u64, cpu.tv_nsec as u32),
        }
    }

    fn since(self, start: Self) -> (u128, u128) {
        (
            self.wall.duration_since(start.wall).as_micros(),
            self.cpu.saturating_sub(start.cpu).as_micros(),
        )
    }
}

pub(crate) struct CycleTiming {
    deadline: Instant,
    initial_budget_us: u128,
    phase: CyclePhase,
    substep: usize,
    started: PhaseTime,
    missed_at: Option<PhaseTime>,
    phases_us: [(u128, u128); CyclePhase::Return as usize + 1],
}

impl CycleTiming {
    pub(crate) fn new(deadline: Instant) -> Self {
        let started = PhaseTime::now();
        Self {
            deadline,
            initial_budget_us: deadline.saturating_duration_since(started.wall).as_micros(),
            phase: CyclePhase::Device,
            substep: 0,
            started,
            missed_at: None,
            phases_us: [(0, 0); CyclePhase::Return as usize + 1],
        }
    }

    pub(crate) fn deadline(&self) -> Instant {
        self.deadline
    }

    pub(crate) fn deadline_missed(&mut self, now: Instant) {
        self.missed_at = Some(PhaseTime::at(now));
    }

    fn record(&mut self, elapsed: (u128, u128)) {
        let total = &mut self.phases_us[self.phase as usize];
        total.0 += elapsed.0;
        total.1 += elapsed.1;
    }

    fn enter(&mut self, phase: CyclePhase) {
        self.enter_at(phase, PhaseTime::now());
    }

    fn enter_at(&mut self, phase: CyclePhase, started: PhaseTime) {
        self.record(started.since(self.started));
        self.started = started;
        self.phase = phase;
    }

    fn authorize_phase(
        &mut self,
        phase: CyclePhase,
        authorize: &impl Fn(&mut Self) -> io::Result<()>,
    ) -> io::Result<()> {
        let started = PhaseTime::now();
        authorize(self)?;
        self.enter_at(phase, started);
        Ok(())
    }

    #[cold]
    pub(crate) fn timeout_detail(timing: Option<&Self>, error: io::Error) -> io::Error {
        let Some(timing) = timing.filter(|_| error.kind() == io::ErrorKind::TimedOut) else {
            return error;
        };
        let (now, observation) = match timing.missed_at {
            Some(now) => (now, "at the physics cutoff check"),
            None => (PhaseTime::now(), "at error return"),
        };
        let last = now.since(timing.started);
        let mut phases = timing.phases_us;
        let current = &mut phases[timing.phase as usize];
        current.0 += last.0;
        current.1 += last.1;
        let late_us = now
            .wall
            .saturating_duration_since(timing.deadline)
            .as_micros();
        let [
            device,
            attach,
            target,
            physics,
            feedback,
            snapshot,
            returning,
        ] = phases;
        io::Error::new(
            error.kind(),
            format!(
                "{error}. Phase {:?}, substep {}, entry budget {} us, cutoff passed by {late_us} us {observation}. \
                 Wall/thread CPU us: device {device:?}, Python attach {attach:?}, \
                 target {target:?}, physics {physics:?}, feedback {feedback:?}, \
                 snapshot {snapshot:?}, return {returning:?}, last interval {last:?}",
                timing.phase, timing.substep, timing.initial_budget_us,
            ),
        )
    }
}

fn ensure_python_initialized() {
    static INITIALIZE: Once = Once::new();
    INITIALIZE.call_once(|| {
        // SAFETY: This executable initializes CPython only here, before the first attachment.
        // Successful initialization holds the GIL on this thread until PyEval_SaveThread.
        unsafe {
            let mut config = MaybeUninit::<ffi::PyConfig>::uninit();
            ffi::PyConfig_InitPythonConfig(config.as_mut_ptr());
            let mut config = config.assume_init();
            // Keep CPython's standard library and the launcher's explicit PYTHONPATH.
            config.site_import = 0;
            config.user_site_directory = 0;
            config.safe_path = 1;
            config.parse_argv = 0;
            config.install_signal_handlers = 0;
            let status = ffi::Py_InitializeFromConfig(&config);
            if ffi::PyStatus_Exception(status) != 0 {
                ffi::Py_ExitStatusException(status);
            }
            ffi::PyConfig_Clear(&mut config);
            ffi::PyEval_SaveThread();
        }
    });
}

fn with_plant_module<T>(
    use_module: impl FnOnce(Bound<'_, PyModule>) -> PyResult<T>,
) -> io::Result<T> {
    ensure_python_initialized();
    Python::attach(|py| use_module(PyModule::import(py, "simulation.mujoco.plant")?))
        .map_err(io::Error::other)
}

pub fn frozen_timestep(scene: &Path, digest: &str, period: Duration) -> io::Result<Duration> {
    let period_ns = u64::try_from(period.as_nanos()).map_err(io::Error::other)?;
    let scene = scene.to_str().ok_or(io::ErrorKind::InvalidInput)?;
    with_plant_module(|plant| {
        plant
            .getattr("frozen_timestep_ns")?
            .call1((scene, digest, period_ns))?
            .extract()
            .map(Duration::from_nanos)
    })
}

pub struct PlantOpenConfig<'a> {
    pub scene: &'a Path,
    pub digest: &'a str,
    pub scenario: &'a serde_json::Value,
    pub initial_path: &'a Path,
    pub initial_digest: &'a str,
    pub period: Duration,
    pub robot_pose: Option<(&'a Path, u32, &'a str)>,
    pub observer_cpus: Option<CpuSet>,
    pub head: Option<&'a str>,
}

impl Plant {
    #[cfg(test)]
    pub(crate) fn test_stub(joints: Vec<String>, joint_limits: Vec<[f64; 2]>) -> Self {
        ensure_python_initialized();
        let inner = Python::attach(|py| py.None());
        Self {
            inner,
            snapshots: None,
            trace_targets: false,
            anchor: (Instant::now(), 0),
            joints,
            joint_limits,
            substeps: 1,
            timestep: Duration::from_millis(20),
        }
    }

    pub fn open(config: PlantOpenConfig<'_>) -> io::Result<Self> {
        let PlantOpenConfig {
            scene,
            digest,
            scenario,
            initial_path,
            initial_digest,
            period,
            robot_pose,
            observer_cpus,
            head,
        } = config;
        let period_ns = u64::try_from(period.as_nanos()).map_err(io::Error::other)?;
        let scene = scene.to_str().ok_or(io::ErrorKind::InvalidInput)?;
        let scenario = scenario.to_string();
        let path = initial_path.to_str().ok_or(io::ErrorKind::InvalidInput)?;
        let mut plant = with_plant_module(|plant| {
            let inner = plant.getattr("Plant")?.call1((
                scene,
                digest,
                period_ns,
                scenario,
                path,
                initial_digest,
                head,
            ))?;
            Ok::<_, PyErr>(Self {
                joints: inner.getattr("joints")?.extract()?,
                joint_limits: inner.getattr("joint_limits_rad")?.extract()?,
                substeps: inner.getattr("substeps")?.extract()?,
                timestep: Duration::from_nanos(inner.getattr("timestep_ns")?.extract()?),
                inner: inner.unbind(),
                snapshots: None,
                trace_targets: false,
                anchor: bracket_clock_anchor(),
            })
        })?;
        if let Some((socket, uid, binding)) = robot_pose {
            let sample = plant.decode_feedback(plant.sample_values()?)?;
            let reader = RobotReader {
                uid,
                binding: binding.into(),
                joints: plant.joints.clone(),
            };
            plant.snapshots = Some(SnapshotSource::start(
                socket,
                plant.pose_frame(&sample),
                observer_cpus,
                reader,
            )?);
        }
        Ok(plant)
    }

    pub fn publishes_pose(&self) -> bool {
        self.snapshots.is_some()
    }

    pub fn observations(&self) -> Option<onboard_robot_control_runtime::SimulationObservations> {
        self.snapshots.as_ref().map(SnapshotSource::observations)
    }

    pub fn sample(&self) -> io::Result<Sample> {
        self.decode_sample(self.sample_values()?)
    }

    pub fn ground_plane(&self, name: &str) -> io::Result<GroundPlane> {
        let (origin_world, normal_world): ([f64; 3], [f64; 3]) = Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method1("ground_plane", (name,))?
                .extract()
        })
        .map_err(io::Error::other)?;
        if !origin_world
            .iter()
            .chain(&normal_world)
            .all(|value| value.is_finite())
            || (normal_world.iter().map(|value| value * value).sum::<f64>() - 1.0).abs() > 1e-10
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid MuJoCo transition ground plane",
            ));
        }
        Ok(GroundPlane {
            origin_world,
            normal_world,
        })
    }

    fn sample_values(&self) -> io::Result<FeedbackValues> {
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method0("sample_with_encoder")?
                .extract()
        })
        .map_err(io::Error::other)
    }

    pub fn enable_target_trace(&mut self) -> io::Result<()> {
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method1("enable_target_trace", (crate::substep_trace::CAPACITY,))
                .map(drop)
        })
        .map_err(io::Error::other)?;
        self.trace_targets = true;
        Ok(())
    }

    pub fn target_trace_json(&self) -> io::Result<String> {
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method0("target_trace_json")?
                .extract()
        })
        .map_err(io::Error::other)
    }

    pub(crate) fn advance(
        &self,
        transaction: Transaction,
        indices: &[usize],
        positions: &[f64],
        actuation: ActuationPhase,
        authorize: impl Fn(&mut CycleTiming) -> io::Result<()>,
        timing: &mut CycleTiming,
    ) -> io::Result<(Instant, Sample)> {
        timing.enter(CyclePhase::PythonAttach);
        let (latched_at, values) = Python::attach(|py| {
            let plant = self.inner.bind(py);
            timing.authorize_phase(CyclePhase::TargetLatch, &authorize)?;
            plant
                .call_method1(
                    "set_target",
                    (
                        indices,
                        positions,
                        actuation == ActuationPhase::Receiver,
                        self.trace_targets
                            .then_some((transaction.generation.get(), transaction.request.get())),
                    ),
                )
                .map_err(io::Error::other)?;
            let latched_at = Instant::now();
            // The first authorized physical tick may detach the base. A
            // revoked or late latch by itself must leave the stand in place.
            timing.authorize_phase(CyclePhase::Physics, &authorize)?;
            timing.substep = 1;
            plant
                .call_method1("tick", (indices,))
                .map_err(io::Error::other)?;
            for substep in 1..self.substeps {
                timing.authorize_phase(CyclePhase::Physics, &authorize)?;
                timing.substep = substep + 1;
                plant.call_method0("tick").map_err(io::Error::other)?;
            }
            timing.authorize_phase(CyclePhase::Feedback, &authorize)?;
            let values = plant
                .call_method0("sample_with_encoder")
                .and_then(|sample| sample.extract())
                .map_err(io::Error::other)?;
            Ok::<_, io::Error>((latched_at, values))
        })?;
        timing.enter(CyclePhase::Snapshot);
        let sample = self.decode_sample(values)?;
        timing.enter(CyclePhase::Return);
        Ok((latched_at, sample))
    }

    fn decode_sample(&self, values: FeedbackValues) -> io::Result<Sample> {
        let sample = self.decode_feedback(values)?;
        if let Some(snapshots) = &self.snapshots {
            snapshots.publish(self.pose_frame(&sample));
        }
        Ok(sample)
    }

    fn decode_feedback(&self, values: FeedbackValues) -> io::Result<Sample> {
        let (values, encoder) = values;
        let (
            ns,
            sampled_at_boottime_ms,
            step,
            positions,
            velocities,
            enabled,
            angular_velocity,
            gravity,
            position_world,
            velocity_world,
            forward_world,
            root_orientation_wxyz,
        ) = values;
        if ns > monotonic_ns() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let (base, base_ns) = self.anchor;
        let delta = Duration::from_nanos(ns.abs_diff(base_ns));
        let observed = if ns >= base_ns {
            base.checked_add(delta)
        } else {
            base.checked_sub(delta)
        }
        .ok_or(io::ErrorKind::InvalidData)?;
        if [positions.len(), velocities.len(), enabled.len()]
            .iter()
            .any(|len| *len != self.joints.len())
            || encoder.as_ref().is_some_and(|(positions, velocities)| {
                positions.len() != self.joints.len()
                    || velocities.len() != self.joints.len()
                    || positions
                        .iter()
                        .chain(velocities)
                        .any(|value| !value.is_finite())
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "MuJoCo sample changed its joint layout",
            ));
        }
        Ok(Sample {
            ns,
            sampled_at_boottime_ms,
            observed,
            positions,
            velocities,
            encoder,
            enabled,
            angular_velocity,
            gravity,
            root_orientation_wxyz,
            pose: Pose {
                step,
                position_world,
                velocity_world,
                forward_world,
                projected_gravity: gravity,
            },
        })
    }

    pub fn hold(
        &self,
        indices: &[usize],
        positions: &[f64],
        authorize: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<()> {
        Python::attach(|py| {
            authorize()?;
            self.inner
                .bind(py)
                .call_method1("hold", (indices, positions))
                .map(drop)
                .map_err(io::Error::other)
        })
    }

    pub fn set_target(
        &self,
        indices: &[usize],
        positions: &[f64],
        authorize: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<Instant> {
        Python::attach(|py| {
            authorize()?;
            let latched_at = Instant::now();
            self.inner
                .bind(py)
                .call_method1("set_target", (indices, positions))
                .map_err(io::Error::other)?;
            Ok(latched_at)
        })
    }

    pub fn advance_passive(&self) -> io::Result<Sample> {
        let values = Python::attach(|py| {
            let plant = self.inner.bind(py);
            plant.call_method0("tick")?;
            plant.call_method0("sample_with_encoder")?.extract()
        })
        .map_err(io::Error::other)?;
        self.decode_sample(values)
    }

    pub fn disable(&self) -> io::Result<()> {
        self.call("disable")
    }

    pub fn verify_fresh_world(&self, deadline: Instant) -> io::Result<()> {
        Python::attach(|py| {
            if Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            self.inner
                .bind(py)
                .call_method0("verify_fresh_world")
                .map(drop)
                .map_err(io::Error::other)
        })
    }

    pub fn select_mode(&self, mode: Option<&str>) -> io::Result<()> {
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method1("select_mode", (mode,))
                .map(drop)
        })
        .map_err(io::Error::other)
    }

    pub fn powered_handoff_targets(&self) -> io::Result<Vec<f64>> {
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method0("powered_handoff_targets")?
                .extract()
        })
        .map_err(io::Error::other)
    }

    pub fn powered_handoff_supported(&self) -> io::Result<bool> {
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method0("powered_handoff_support")?
                .extract()
        })
        .map_err(io::Error::other)
    }

    pub fn powered_handoff_step(
        &self,
        target: &[f64],
        limits: &[[f64; 2]],
        authorize: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<(Instant, Sample)> {
        let started = Python::attach(|py| {
            authorize()?;
            let started = Instant::now();
            self.inner
                .bind(py)
                .call_method1("powered_handoff_step", (target.to_vec(), limits.to_vec()))
                .map(|_| started)
                .map_err(io::Error::other)
        })?;
        Ok((started, self.sample()?))
    }

    pub fn select_powered_handoff_mode(
        &self,
        mode: &str,
        authorize: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<u64> {
        Python::attach(|py| {
            authorize()?;
            self.inner
                .bind(py)
                .call_method1("select_powered_handoff_mode", (mode,))
                .and_then(|steps| steps.extract())
                .map_err(io::Error::other)
        })
    }

    pub fn bind_reset_pose(&self, mode: &str, path: &Path, digest: &str) -> io::Result<()> {
        let path = path.to_str().ok_or(io::ErrorKind::InvalidInput)?;
        Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method1("bind_reset_pose", (mode, path, digest))
                .map(drop)
        })
        .map_err(io::Error::other)
    }

    pub fn apply_reset_pose(
        &self,
        generation: u64,
        target: Option<&onboard_robot_control_sdk::SimulationResetTarget>,
        deadline: Instant,
        started: &mut bool,
        authorize: impl FnOnce(&mut bool) -> io::Result<()>,
        record: impl Fn(serde_json::Value),
    ) -> io::Result<Sample> {
        let capture = |event: &str, sample: &Sample| {
            let joints: std::collections::BTreeMap<_, _> =
                self.joints.iter().zip(&sample.positions).collect();
            let frame = serde_json::json!({
                "event": event,
                "device_generation": generation,
                "reset_target": target,
                "step": sample.pose.step,
                "sampled_at_ns": sample.ns,
                "root_position_m": sample.pose.position_world,
                "root_orientation_wxyz": sample.root_orientation_wxyz,
                "joint_positions_rad": joints,
            });
            record(frame);
        };
        if let Ok(sample) = self.sample() {
            capture("simulation_before_pose_reset", &sample);
        }
        Python::attach(|py| {
            if Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let inner = self.inner.bind(py);
            let pose = target
                .map(|target| inner.call_method1("reset_pose", (&target.mode, &target.pose_sha256)))
                .transpose()
                .map_err(io::Error::other)?;
            authorize(started)?;
            inner
                .call_method1("apply_reset_pose", (pose,))
                .map(drop)
                .map_err(io::Error::other)
        })?;
        let sample = self.sample()?;
        capture("simulation_at_reset_pose", &sample);
        Ok(sample)
    }

    fn call(&self, name: &str) -> io::Result<()> {
        Python::attach(|py| self.inner.bind(py).call_method0(name).map(drop))
            .map_err(io::Error::other)
    }

    fn pose_frame(&self, sample: &Sample) -> Frame {
        let contacts = Python::attach(|py| {
            self.inner
                .bind(py)
                .call_method0("ground_contacts")?
                .extract::<Vec<[f64; 3]>>()
        })
        .ok();
        Frame {
            sampled_at_ns: sample.ns,
            root_position_m: sample.pose.position_world,
            root_orientation_wxyz: sample.root_orientation_wxyz,
            angular_velocity_rad_s: sample.angular_velocity,
            projected_gravity: sample.gravity,
            joint_positions_rad: sample.positions.clone(),
            ground_contacts_m: contacts,
        }
    }
}
