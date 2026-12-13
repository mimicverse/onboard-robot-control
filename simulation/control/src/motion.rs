// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::motion_wire::{
    EvidenceRef, MotionBasis, MotionEvidence, MotionMeasurement, MotionReply, MotionWindowId,
    TerminalPosture, VERSION, WalkMotion, WalkMotionSample, WalkPlan, read_frame, write_frame,
};
use onboard_hardware_sdk::{Generation, RequestNumber, Transaction};
use onboard_robot_control_sdk::monotonic_ns;
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs, io,
    io::{Read, Write},
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::motion_witness::{self, Action, Grid, ReplyFrame, Request, RequestFrame, StopCapture};
use crate::observer;
use crate::plant::{GroundPlane, Pose};
use rustix::thread::CpuSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub socket_path: PathBuf,
    client_uid: u32,
    pub(crate) run_binding: String,
    bindings: BTreeMap<String, EvidenceBinding>,
    machine: String,
    reference_frame: String,
    reference_point: String,
    calibration_version: String,
    calibration_sha256: String,
    max_age_ms: u64,
    io_timeout: Duration,
    pub transition_ground_geom: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceBinding {
    source: String,
    kind: OperationKind,
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum OperationKind {
    Walk,
    Transition,
}

#[derive(Clone, Copy)]
pub struct Completed {
    pub initial: Pose,
    pub pose: Pose,
    pub started_ns: u64,
    pub sampled_ns: u64,
    pub sampled_at_ms: u64,
}

#[derive(Default)]
pub struct Capture {
    completed: RwLock<BTreeMap<Transaction, Completed>>,
    pub stop: StopCapture,
}

const MAX_COMPLETED_CAPTURE: usize = 65_536;

impl Capture {
    pub fn record(&self, tx: Transaction, completed: Completed) {
        let mut guard = self.completed.write();
        guard.insert(tx, completed);
        while guard.len() > MAX_COMPLETED_CAPTURE {
            guard.pop_first();
        }
    }

    fn at(&self, generation: u64, request: u64) -> Option<Completed> {
        self.completed
            .read()
            .get(&Transaction::new(
                Generation(generation),
                RequestNumber(request),
            ))
            .copied()
    }

    fn copy_range(
        &self,
        generation: u64,
        first: u64,
        offset: u32,
        slots: u32,
    ) -> Option<impl Iterator<Item = Completed>> {
        let mut frames = [None; motion_witness::CHUNK as usize];
        let start = first.checked_add(u64::from(offset))?;
        let limit = start.checked_add(u64::from(slots - offset))?;
        let lock = self.completed.read();
        for (index, (tx, sample)) in lock
            .range(
                Transaction::new(Generation(generation), RequestNumber(start))
                    ..Transaction::new(Generation(generation), RequestNumber(limit)),
            )
            .take(frames.len())
            .enumerate()
        {
            if tx.request.get() != start + index as u64 {
                return None;
            }
            frames[index] = Some(*sample);
        }
        let needed = (slots - offset).min(motion_witness::CHUNK) as usize;
        (frames[needed - 1].is_some()).then_some(frames.into_iter().flatten())
    }
}

struct Source {
    settings: Settings,
    capture: Arc<Capture>,
    basis: MotionBasis,
    epoch: String,
    time_namespace: u64,
    scene_sha256: String,
    joints: Vec<String>,
    period_ns: u64,
    substeps: u64,
    ground: Option<GroundPlane>,
}

pub struct ProviderConfig {
    pub settings: Settings,
    pub scene_sha256: String,
    pub joints: Vec<String>,
    pub period: Duration,
    pub substeps: usize,
    pub capture: Arc<Capture>,
    pub cpus: Option<CpuSet>,
    pub ground: Option<GroundPlane>,
}

pub struct Provider {
    socket: PathBuf,
    inode: (u64, u64),
    stopping: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Provider {
    pub fn start(config: ProviderConfig) -> io::Result<Self> {
        let ProviderConfig {
            settings,
            scene_sha256,
            joints,
            period,
            substeps,
            capture,
            cpus,
            ground,
        } = config;
        if !settings.socket_path.is_absolute()
            || settings.max_age_ms == 0
            || settings.io_timeout.is_zero()
            || settings.bindings.is_empty()
            || settings
                .bindings
                .iter()
                .any(|(id, binding)| id.trim().is_empty() || binding.source.trim().is_empty())
            || settings
                .bindings
                .values()
                .any(|binding| binding.kind == OperationKind::Transition)
                != ground.is_some()
            || [
                &settings.run_binding,
                &settings.machine,
                &settings.reference_frame,
                &settings.reference_point,
                &settings.calibration_version,
            ]
            .into_iter()
            .any(|value| value.trim().is_empty())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid simulation motion evidence settings",
            ));
        }
        let basis = MotionBasis {
            machine: settings.machine.clone(),
            reference_frame: settings.reference_frame.clone(),
            reference_point: settings.reference_point.clone(),
            calibration_version: settings.calibration_version.clone(),
            calibration_sha256: settings
                .calibration_sha256
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| {
                    std::str::from_utf8(pair)
                        .ok()
                        .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                        .ok_or(io::ErrorKind::InvalidInput)
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let epoch = fs::read_to_string("/proc/sys/kernel/random/boot_id")?
            .trim()
            .to_owned();
        let period_ns = u64::try_from(period.as_nanos()).map_err(io::Error::other)?;
        if settings.calibration_sha256.len() != 64
            || epoch.is_empty()
            || period_ns == 0
            || substeps == 0
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let socket = settings.socket_path.clone();
        let listener = UnixListener::bind(&socket)?;
        let metadata = fs::symlink_metadata(&socket)?;
        let mut provider = Self {
            socket,
            inode: (metadata.dev(), metadata.ino()),
            stopping: Arc::new(AtomicBool::new(false)),
            worker: None,
        };
        fs::set_permissions(&provider.socket, fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;
        let stopping = Arc::clone(&provider.stopping);
        let source = Source {
            settings,
            capture,
            basis,
            epoch,
            time_namespace: fs::metadata("/proc/self/ns/time")?.ino(),
            scene_sha256,
            joints,
            period_ns,
            substeps: substeps as u64,
            ground,
        };
        provider.worker = Some(observer::spawn("mujoco-motion", cpus, move || {
            source.serve(listener, &stopping);
        })?);
        Ok(provider)
    }
}

impl Drop for Provider {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
        if let Ok(metadata) = fs::symlink_metadata(&self.socket)
            && (metadata.dev(), metadata.ino()) == self.inode
        {
            let _ = fs::remove_file(&self.socket);
        }
    }
}

impl Source {
    fn serve(&self, listener: UnixListener, stopping: &AtomicBool) {
        while !stopping.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((peer, _)) => {
                    if let Err(error) = self.exchange(peer) {
                        eprintln!("MuJoCo motion evidence: {error}");
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::park_timeout(Duration::from_millis(2));
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => {
                    eprintln!("Accept MuJoCo motion request: {error}");
                    break;
                }
            }
        }
    }

    fn exchange(&self, stream: UnixStream) -> io::Result<()> {
        if peer_uid(&stream)? != self.settings.client_uid {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut peer = Peer {
            stream,
            deadline: Instant::now()
                .checked_add(self.settings.io_timeout)
                .ok_or(io::ErrorKind::InvalidInput)?,
        };
        let request: RequestFrame = read_frame(&mut peer)?;
        let remaining = request.deadline_ms.saturating_sub(boottime_ms());
        if request.version != VERSION || remaining == 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        peer.deadline = peer.deadline.min(
            Instant::now()
                .checked_add(Duration::from_millis(remaining))
                .ok_or(io::ErrorKind::InvalidData)?,
        );
        if let Some(raw) = request.witness {
            if request.window.is_some() || request.measurement.is_some() || raw.len() > 4096 {
                return Err(motion_witness::invalid("Invalid motion witness request"));
            }
            let query: Request = serde_json::from_slice(&raw)?;
            let reply = self
                .witness(query)
                .unwrap_or_else(|error| json!({"unavailable": error.to_string()}));
            return write_frame(
                &mut peer,
                &ReplyFrame {
                    witness: serde_json::to_vec(&reply)?,
                },
            );
        }
        let evidence = request
            .window
            .as_ref()
            .zip(request.measurement.as_ref())
            .and_then(|(window, measurement)| match self.evidence(window, measurement) {
                Ok(evidence) => Some(evidence),
                Err(reason) => {
                    eprintln!(
                        "MuJoCo motion window for execution {} and grant {} is unavailable: {reason}",
                        window.execution_id, window.grant
                    );
                    None
                }
            });
        write_frame(
            &mut peer,
            &MotionReply {
                version: VERSION,
                basis: Some(self.basis.clone()),
                window: request.window,
                evidence,
            },
        )
    }

    fn evidence(
        &self,
        window: &MotionWindowId,
        measurement: &MotionMeasurement,
    ) -> Result<MotionEvidence, String> {
        let binding = window.binding.as_ref().ok_or("missing binding")?;
        let kind = match measurement {
            MotionMeasurement::Walk(_) => OperationKind::Walk,
            MotionMeasurement::TerminalPosture(_) => OperationKind::Transition,
        };
        if !self
            .settings
            .bindings
            .get(&binding.id)
            .is_some_and(|configured| {
                configured.source == binding.evidence_source && configured.kind == kind
            })
            || window.run_binding != self.settings.run_binding
            || window.clock_epoch != self.epoch
            || window.period_ns != self.period_ns
            || window.slots == 0
            || window.grant == 0
            || window.execution_id == 0
        {
            return Err("request does not match the bound motion grid".into());
        }
        match measurement {
            MotionMeasurement::Walk(plan) => {
                self.walk_motion(window, plan).map(MotionEvidence::Walk)
            }
            MotionMeasurement::TerminalPosture(_) => self
                .terminal_posture(window)
                .map(MotionEvidence::TerminalPosture),
        }
    }

    fn walk_motion(&self, window: &MotionWindowId, plan: &WalkPlan) -> Result<WalkMotion, String> {
        let walk_end = plan
            .hold_slots
            .checked_add(plan.walk_slots)
            .ok_or("invalid Walk plan length")?;
        let stop_start = walk_end
            .checked_add(plan.settling_slots)
            .and_then(|start| start.checked_add(1))
            .ok_or("invalid Walk stop interval")?;
        if plan.period_ms.checked_mul(1_000_000) != Some(self.period_ns)
            || Some(window.slots) != walk_end.checked_add(plan.stop_slots)
            || plan.hold_slots == 0
            || plan.walk_slots == 0
            || stop_start > window.slots
        {
            return Err("request does not match the bound Walk grid".into());
        }
        let mut samples = Vec::new();
        let (_, reference) = self.measure_grid(window, |index, end, first, step| {
            let offset = index + 1;
            if offset == plan.hold_slots || offset == walk_end || offset >= stop_start {
                let [forward_x, forward_y, _] = first.forward_world;
                let norm = forward_x.hypot(forward_y);
                if !norm.is_finite() || norm <= f64::EPSILON {
                    return Err("invalid initial body heading".into());
                }
                let [x, y, _] = step.pose.position_world;
                let [vx, vy, _] = step.pose.velocity_world;
                let [initial_x, initial_y, _] = first.position_world;
                let forward_position_mm =
                    1000.0 * ((x - initial_x) * forward_x + (y - initial_y) * forward_y) / norm;
                let planar_speed_mm_per_s = 1000.0 * vx.hypot(vy);
                if !forward_position_mm.is_finite() || !planar_speed_mm_per_s.is_finite() {
                    return Err(format!("nonfinite body motion in slot {index}"));
                }
                samples.push(WalkMotionSample {
                    // The SDK identifies samples by the original slot boundary.
                    // The evidence reference carries actual capture freshness.
                    sampled_at_ns: end,
                    forward_position_mm,
                    planar_speed_mm_per_s,
                });
            }
            Ok(())
        })?;
        Ok(WalkMotion {
            reference: Some(reference),
            samples,
        })
    }

    fn terminal_posture(&self, window: &MotionWindowId) -> Result<TerminalPosture, String> {
        let ground = self
            .ground
            .as_ref()
            .ok_or("missing transition ground reference")?;
        let (last, reference) = self.measure_grid(window, |_, _, _, _| Ok(()))?;
        let height = last
            .pose
            .position_world
            .iter()
            .zip(ground.origin_world)
            .zip(ground.normal_world)
            .map(|((position, origin), normal)| (position - origin) * normal)
            .sum::<f64>();
        let gravity = last.pose.projected_gravity;
        if !height.is_finite() || !gravity.iter().all(|component| component.is_finite()) {
            return Err("nonfinite terminal posture".into());
        }
        Ok(TerminalPosture {
            reference: Some(reference),
            sampled_at_ns: last.sampled_ns,
            physics_step: last.pose.step,
            body_height_m: Some(height),
            projected_gravity: gravity.to_vec(),
        })
    }

    fn witness(&self, request: Request) -> io::Result<Value> {
        if request.run_binding != self.settings.run_binding
            || request.clock_epoch != self.epoch
            || request.time_namespace != self.time_namespace
            || request.scene_sha256 != self.scene_sha256
        {
            return Err(motion_witness::invalid(
                "The witness does not match the running simulation",
            ));
        }
        let mut answer = match request.action {
            Action::Ready => json!({
                "prefix_ready": true, "stop_ready": true,
                "stop_capacity_samples": motion_witness::STOP_SAMPLES,
                "stop_timestep_ns": self.period_ns / self.substeps,
            }),
            Action::Prefix { grid, slot } => self.prefix(&grid, slot)?,
            Action::Terminal {
                grid,
                adopted_slots,
            } => {
                self.validate_witness_grid(&grid, adopted_slots)?;
                let mut initial_step = None;
                let last = self
                    .visit_grid(
                        grid.generation,
                        grid.first_request,
                        grid.started_ns,
                        adopted_slots,
                        |_, _, first, _| {
                            initial_step.get_or_insert(first.step);
                            Ok(())
                        },
                    )
                    .map_err(io::Error::other)?;
                json!({"initial_step": initial_step, "final_step": last.pose.step,
                       "contiguous": true, "slots_covered": adopted_slots})
            }
            Action::Stop { generation, offset } => {
                self.capture.stop.page(generation, offset, &self.joints)?
            }
        };
        answer["world"] = json!(self.settings.run_binding);
        answer["scene_sha256"] = json!(self.scene_sha256);
        answer["clock_epoch"] = json!(self.epoch);
        answer["time_namespace"] = json!(self.time_namespace);
        Ok(answer)
    }

    fn validate_witness_grid(&self, grid: &Grid, slots: u32) -> io::Result<()> {
        if grid.generation == 0
            || grid.first_request == 0
            || grid.period_ns != self.period_ns
            || slots == 0
            || slots > grid.slots
            || slots as usize > self.capture.completed.read().len()
        {
            return Err(motion_witness::invalid(
                "The witness grid is absent from the live capture",
            ));
        }
        Ok(())
    }

    fn prefix(&self, grid: &Grid, slot: u32) -> io::Result<Value> {
        self.validate_witness_grid(grid, slot.saturating_add(1))?;
        if slot == 0 {
            return Err(motion_witness::invalid(
                "The prefix requires two adjacent slots",
            ));
        }
        let get = |offset| {
            let request = grid.first_request.checked_add(u64::from(offset))?;
            self.capture
                .at(grid.generation, request)
                .map(|frame| (request, frame))
        };
        let unavailable = || motion_witness::invalid("The original prefix slots are absent");
        let (_, first) = get(0).ok_or_else(unavailable)?;
        let (prior_request, prior) = get(slot - 1).ok_or_else(unavailable)?;
        let (current_request, current) = get(slot).ok_or_else(unavailable)?;
        self.check_sample(grid.started_ns, slot - 1, &prior)
            .map_err(io::Error::other)?;
        self.check_sample(grid.started_ns, slot, &current)
            .map_err(io::Error::other)?;
        if prior.pose.step != current.initial.step
            || first
                .initial
                .step
                .checked_add(u64::from(slot) * self.substeps)
                != Some(current.initial.step)
            || prior.sampled_ns >= current.sampled_ns
        {
            return Err(motion_witness::invalid(
                "The prefix samples do not advance on the original grid",
            ));
        }
        let now = boottime_ms();
        if current.sampled_at_ms > now || now - current.sampled_at_ms >= self.settings.max_age_ms {
            return Err(motion_witness::invalid("The latest prefix sample is stale"));
        }
        let [x, y, _] = first.initial.forward_world;
        let norm = x.hypot(y);
        if !norm.is_finite() || norm <= f64::EPSILON {
            return Err(motion_witness::invalid(
                "The prefix has no horizontal reference heading",
            ));
        }
        let sample = |request: u64, completed: Completed| {
            json!({
                "request": request.to_string(), "sampled_ns": completed.sampled_ns.to_string(),
                "physical_step": completed.pose.step, "position_m": completed.pose.position_world,
                "velocity_m_per_s": completed.pose.velocity_world,
            })
        };
        Ok(json!({
            "status": "forward", "generation": grid.generation.to_string(),
            "slot": slot, "prior_slot": slot - 1, "initial_heading_xy": [x / norm, y / norm],
            "prior": sample(prior_request, prior), "current": sample(current_request, current),
        }))
    }

    fn check_sample(
        &self,
        grid_start: u64,
        offset: u32,
        sample: &Completed,
    ) -> Result<u64, String> {
        let start = self
            .period_ns
            .checked_mul(u64::from(offset))
            .and_then(|relative| grid_start.checked_add(relative))
            .ok_or("invalid original slot start")?;
        let end = start
            .checked_add(self.period_ns)
            .ok_or("invalid original slot end")?;
        if Some(sample.pose.step) != sample.initial.step.checked_add(self.substeps) {
            return Err(format!("discontinuous physics steps in slot {offset}"));
        }
        if sample.started_ns < start
            || sample.started_ns > sample.sampled_ns
            || sample.sampled_ns > end
        {
            return Err(format!(
                "physics timestamps outside slot {offset} (start {start}, target {}, sample {}, end {end})",
                sample.started_ns, sample.sampled_ns,
            ));
        }
        Ok(end)
    }

    fn visit_grid(
        &self,
        generation: u64,
        first_request: u64,
        started_ns: u64,
        slots: u32,
        mut visit: impl FnMut(u32, u64, Pose, &Completed) -> Result<(), String>,
    ) -> Result<Completed, String> {
        let first = self
            .capture
            .at(generation, first_request)
            .ok_or("missing the original first physics sample")?
            .initial;
        let mut prior = first.step;
        let mut last = None;
        for chunk in (0..slots).step_by(motion_witness::CHUNK as usize) {
            let capture = self
                .capture
                .copy_range(generation, first_request, chunk, slots)
                .ok_or_else(|| {
                    format!("missing original physics samples in chunk starting at slot {chunk}")
                })?;
            for (offset, sample) in (chunk..).zip(capture) {
                let end = self.check_sample(started_ns, offset, &sample)?;
                if sample.initial.step != prior {
                    return Err(format!("discontinuous physics steps in slot {offset}"));
                }
                prior = sample.pose.step;
                visit(offset, end, first, &sample)?;
                last = Some(sample);
            }
        }
        last.ok_or("missing the original final physics sample".into())
    }

    fn measure_grid(
        &self,
        window: &MotionWindowId,
        mut visit: impl FnMut(u32, u64, Pose, &Completed) -> Result<(), String>,
    ) -> Result<(Completed, EvidenceRef), String> {
        let grid_end = self
            .period_ns
            .checked_mul(u64::from(window.slots))
            .and_then(|duration| window.started_at_ns.checked_add(duration))
            .ok_or("invalid original grid end")?;
        if grid_end > monotonic_ns() {
            return Err("the original motion grid has not ended".into());
        }
        let last = self.visit_grid(
            window.device_generation,
            window.first_slot_request,
            window.started_at_ns,
            window.slots,
            &mut visit,
        )?;
        let valid_until_ms = last
            .sampled_at_ms
            .checked_add(self.settings.max_age_ms)
            .ok_or("invalid final sample freshness")?;
        let requested_at_ms = boottime_ms();
        if valid_until_ms <= requested_at_ms {
            return Err(format!(
                "final physics sample is stale (sample {}, valid until {valid_until_ms}, requested at {requested_at_ms})",
                last.sampled_at_ms
            ));
        }
        Ok((
            last,
            EvidenceRef {
                id: format!(
                    "mujoco:{}:{}:{}:{}",
                    self.epoch, window.device_generation, window.first_slot_request, window.slots
                ),
                binding: window.binding.clone(),
                sampled_at_ms: last.sampled_at_ms,
                valid_until_ms,
                clock_epoch: self.epoch.clone(),
            },
        ))
    }
}

fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    let credentials = rustix::net::sockopt::socket_peercred(stream).map_err(io::Error::from)?;
    Ok(credentials.uid.as_raw())
}

fn boottime_ms() -> u64 {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::Boottime);
    now.tv_sec as u64 * 1_000 + now.tv_nsec as u64 / 1_000_000
}

struct Peer {
    stream: UnixStream,
    deadline: Instant,
}

impl Peer {
    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or_else(|| io::ErrorKind::TimedOut.into())
    }
}

impl Read for Peer {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.read(buffer)
    }
}

impl Write for Peer {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}
