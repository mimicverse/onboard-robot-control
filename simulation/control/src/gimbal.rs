// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! In-process simulated 3-axis head gimbal sharing the MuJoCo world with Body.

use onboard_hardware_sdk::{
    Adoption, CommandBackend, Generation, HardwareBackend, Receipt, Transaction, Transmission,
    gimbal::{
        BodyControl, BodyJointFeedback, BodyJointTarget, BodySample, Command as GimbalCommand,
        Control as GimbalControl, Fence, GimbalAttitude, GimbalCapabilities, GimbalStatus,
        PitchReference, ServiceTiming, UsbIdentity,
    },
};
use onboard_robot_control_runtime::{GimbalBody, QualifiedPaths, RuntimeHost, RuntimeShutdown};
use onboard_robot_control_sdk::monotonic_ns;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::body::{HeadGimbalBridge, HeadState};

const SERVICE_WINDOW: Duration = Duration::from_millis(200);
const MOTION_START_MARGIN: Duration = Duration::from_millis(50);
const BODY_VALIDITY_WINDOW: Duration = Duration::from_secs(1);

const STATE_IDLE: u8 = 0;
const STATE_STABILIZED: u8 = 6;
const CALIBRATED_MASK_READY: u8 = 3;
const ACTIVE_AXIS_IDLE: u8 = 0;
const ACTIVE_AXIS_BODY: u8 = 3;

const fn default_service_timing() -> ServiceTiming {
    ServiceTiming {
        service_window: SERVICE_WINDOW,
        motion_start_margin: MOTION_START_MARGIN,
        renewal: None,
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SimGimbalHardware {
    pub receipt_capacity: NonZeroUsize,
    pub yaw_deg: [f64; 2],
    pub pitch_deg: [f64; 2],
    pub roll_deg: [f64; 2],
    pub home_deg: [f64; 3], // [pitch, yaw, roll]
}

impl SimGimbalHardware {
    pub(crate) fn validate(&self) -> io::Result<()> {
        if self.receipt_capacity.get() < 2 {
            return Err(invalid(
                "Simulated gimbal receipt_capacity must cover motion and a reserved STOP",
            ));
        }
        let ranges = [self.pitch_deg, self.yaw_deg, self.roll_deg];
        for ([lo, hi], home) in ranges.into_iter().zip(self.home_deg) {
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(invalid("Invalid simulated gimbal axis ranges"));
            }
            if !home.is_finite() || !(lo..=hi).contains(&home) {
                return Err(invalid(
                    "Simulated gimbal home angle lies outside its configured range",
                ));
            }
        }
        Ok(())
    }
}

fn qualify_report_age(_input: &SimGimbalHardware, max_report_age: Duration) -> io::Result<()> {
    if max_report_age.is_zero() {
        return Err(invalid("Simulated gimbal max_report_age must be positive"));
    }
    Ok(())
}

fn parse_head_axes_bounds(json: &str) -> io::Result<([[f64; 2]; 3], [f64; 3])> {
    #[derive(Deserialize)]
    struct HeadAxisFile {
        schema_version: u32,
        pitch: HeadAxisSpec,
        yaw: HeadAxisSpec,
        roll: HeadAxisSpec,
    }
    #[derive(Deserialize)]
    struct HeadAxisSpec {
        home_rad: f64,
        range_rad: [f64; 2],
    }
    let parsed: HeadAxisFile = serde_json::from_str(json)
        .map_err(|error| invalid(format!("Invalid simulation head axes JSON: {error}")))?;
    if parsed.schema_version != 1 {
        return Err(invalid("Unsupported simulation head axes schema_version"));
    }
    Ok((
        [
            parsed.pitch.range_rad,
            parsed.yaw.range_rad,
            parsed.roll.range_rad,
        ],
        [
            parsed.pitch.home_rad,
            parsed.yaw.home_rad,
            parsed.roll.home_rad,
        ],
    ))
}

/// Validate configured degree limits and home pose against physical MuJoCo head limits,
/// ensuring the intersected effective range is finite, strictly ordered (`lo < hi`),
/// and contains the physical home pose. Shared by cold validation and startup.
pub(crate) fn qualify_axis_limits_and_home(
    hardware: &SimGimbalHardware,
    physical_limits_rad: [[f64; 2]; 3],
    physical_home_rad: [f64; 3],
) -> io::Result<([[f64; 2]; 3], [f64; 3])> {
    hardware.validate()?;
    const EPS: f64 = 1e-4;
    let deg_limits = [hardware.pitch_deg, hardware.yaw_deg, hardware.roll_deg];
    let mut effective_limits_rad = [[0.0; 2]; 3];
    for (i, ([lo_deg, hi_deg], [lo_rad, hi_rad])) in
        deg_limits.into_iter().zip(physical_limits_rad).enumerate()
    {
        let home_rad = physical_home_rad[i];
        if !lo_rad.is_finite()
            || !hi_rad.is_finite()
            || lo_rad >= hi_rad
            || !home_rad.is_finite()
            || !(lo_rad..=hi_rad).contains(&home_rad)
        {
            return Err(invalid(
                "Invalid physical simulation head axis limits or home",
            ));
        }
        let (lo_cfg, hi_cfg) = (lo_deg.to_radians(), hi_deg.to_radians());
        if lo_cfg < lo_rad - EPS || hi_cfg > hi_rad + EPS {
            return Err(invalid(
                "Simulated gimbal degree limits exceed the MuJoCo head axis ranges",
            ));
        }
        if (hardware.home_deg[i].to_radians() - home_rad).abs() > EPS {
            return Err(invalid(
                "Simulated gimbal home_deg does not match the MuJoCo head home pose",
            ));
        }
        let (eff_lo, eff_hi) = (lo_rad.max(lo_cfg), hi_rad.min(hi_cfg));
        if !eff_lo.is_finite()
            || !eff_hi.is_finite()
            || eff_lo >= eff_hi
            || !(eff_lo..=eff_hi).contains(&home_rad)
        {
            return Err(invalid(
                "Simulated gimbal effective axis range is empty or excludes head home",
            ));
        }
        effective_limits_rad[i] = [eff_lo, eff_hi];
    }
    Ok((effective_limits_rad, physical_home_rad))
}

/// Cold-validate the embedded Gimbal runtime profile, physical head bounds parity,
/// and disjointness from Body's qualified paths.
pub(crate) fn qualify_config_file(
    path: &Path,
    body_paths: &QualifiedPaths,
    head_axes_json: &str,
) -> io::Result<()> {
    if !path.is_absolute() {
        return Err(invalid(
            "Simulation gimbal configuration requires an absolute path",
        ));
    }
    let (limits_rad, home_rad) = parse_head_axes_bounds(head_axes_json)?;
    let shutdown = RuntimeShutdown::default();
    let gimbal_paths = RuntimeHost::embedded(path, &shutdown)
        .allow_shared_role_uid()
        .qualify_gimbal_with_body(
            default_service_timing(),
            |input: &SimGimbalHardware| {
                qualify_axis_limits_and_home(input, limits_rad, home_rad).map(drop)
            },
            qualify_report_age,
        )?;
    body_paths.check_disjoint(&gimbal_paths)
}

pub(crate) trait HeadActuator: Send + 'static {
    fn head_limits_and_home(&self) -> io::Result<([[f64; 2]; 3], [f64; 3])>;
    fn acquire_head(&self, deadline: Instant) -> io::Result<()>;
    fn release_head(&self, deadline: Instant) -> io::Result<()>;
    fn set_head_target(
        &self,
        targets_rad: [f64; 3],
        is_closed: &dyn Fn() -> bool,
        deadline: Instant,
    ) -> io::Result<()>;
    fn disable_head(&self, deadline: Instant) -> io::Result<()>;
    fn read_head_state_fenced(
        &self,
        is_closed: &dyn Fn() -> bool,
        deadline: Instant,
    ) -> io::Result<HeadState>;
}

#[derive(Clone, Default)]
pub(crate) struct SimFence(Arc<AtomicBool>);

impl SimFence {
    fn is_closed(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl Fence for SimFence {
    fn close(&self) -> io::Result<()> {
        self.0.store(true, Ordering::Release);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct BodySampleState {
    source_generation: u64,
    received_at: Instant,
    age_at_receive: Duration,
}

impl BodySampleState {
    fn from_sample(sample: BodySample, now: Instant, now_mono_ns: u64) -> io::Result<Self> {
        let [w, x, y, z] = sample.orientation_wxyz;
        let norm_sq = w * w + x * x + y * y + z * z;
        if sample.source_generation == 0
            || !sample.orientation_wxyz.into_iter().all(f32::is_finite)
            || !sample
                .angular_velocity_rad_per_s
                .into_iter()
                .all(f32::is_finite)
            || !norm_sq.is_finite()
            || (norm_sq - 1.0).abs() > 0.001
        {
            return Err(invalid("Invalid simulated gimbal body attitude sample"));
        }
        if sample.source_time_ns == 0 || sample.source_time_ns > now_mono_ns {
            return Err(invalid(
                "Simulated gimbal body attitude sample timestamp is invalid or in the future",
            ));
        }
        let elapsed_ns =
            (now_mono_ns - sample.source_time_ns).saturating_add(sample.uncertainty_ns);
        Ok(Self {
            source_generation: sample.source_generation,
            received_at: now,
            age_at_receive: Duration::from_nanos(elapsed_ns),
        })
    }

    fn valid_until(&self, max_age: Duration) -> Option<Instant> {
        BODY_VALIDITY_WINDOW
            .min(max_age)
            .checked_sub(self.age_at_receive)
            .filter(|rem| !rem.is_zero())
            .map(|rem| self.received_at + rem)
    }
}

fn sim_capabilities() -> Arc<GimbalCapabilities> {
    Arc::new(GimbalCapabilities {
        usb: UsbIdentity {
            vid: 0,
            pid: 0,
            serial: "simulation-gimbal".into(),
        },
        firmware: "simulation-3axis-v1".into(),
        capability_bits: GimbalCapabilities::CAP_BODY_BINDING | GimbalCapabilities::CAP_BODY_JOINTS,
        watchdog_ms: 500,
    })
}

pub(crate) struct SimGimbal<H: HeadActuator = HeadGimbalBridge> {
    head: H,
    limits_rad: [[f64; 2]; 3], // [pitch, yaw, roll]
    home_rad: [f64; 3],        // [pitch, yaw, roll]
    target_rad: [f64; 3],      // [pitch, yaw, roll]
    receipt_capacity: usize,
    active_capabilities: Option<Arc<GimbalCapabilities>>,
    generation: u64,
    fence: Option<SimFence>,
    frame_sequence: u32,
    last_request_sequence: u32,
    started_at: Instant,
    bound_source: Option<u64>,
    last_body_sample: Option<BodySampleState>,
    receipts: BTreeMap<Transaction, (GimbalCommand, Receipt)>,
}

struct PreparedCommand {
    target_rad: [f64; 3],
    bound_source: Option<u64>,
    clear_sample: bool,
    dispatch_deadline: Instant,
    disable: bool,
    evidence: &'static str,
}

impl<H: HeadActuator> SimGimbal<H> {
    pub(crate) fn open(hardware: SimGimbalHardware, head: H) -> io::Result<Self> {
        let (limits_rad, home_rad) = head.head_limits_and_home()?;
        let (effective_limits_rad, home_rad) =
            qualify_axis_limits_and_home(&hardware, limits_rad, home_rad)?;
        Ok(Self {
            head,
            limits_rad: effective_limits_rad,
            home_rad,
            target_rad: home_rad,
            receipt_capacity: hardware.receipt_capacity.get(),
            active_capabilities: None,
            generation: 0,
            fence: None,
            frame_sequence: 0,
            last_request_sequence: 0,
            started_at: Instant::now(),
            bound_source: None,
            last_body_sample: None,
            receipts: BTreeMap::new(),
        })
    }

    fn clamp_rad(&self, index: usize, rad: f64) -> io::Result<f64> {
        if !rad.is_finite() {
            return Err(invalid("Non-finite gimbal target"));
        }
        let [lo, hi] = self.limits_rad[index];
        Ok(rad.clamp(lo, hi))
    }

    fn ensure_open_fence(
        &self,
        generation: Generation,
    ) -> io::Result<(SimFence, Arc<GimbalCapabilities>)> {
        let Some(binding) = self
            .active_capabilities
            .as_ref()
            .filter(|_| self.generation == generation.get())
        else {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Gimbal generation is not active",
            ));
        };
        let Some(fence) = self.fence.as_ref().filter(|f| !f.is_closed()) else {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Gimbal admission fence is closed",
            ));
        };
        Ok((fence.clone(), Arc::clone(binding)))
    }

    fn fresh_body_until(
        &self,
        expected_source: u64,
        max_age: Duration,
        now: Instant,
    ) -> io::Result<Instant> {
        let record = self
            .last_body_sample
            .filter(|r| r.source_generation == expected_source)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Simulated gimbal body sample unavailable",
                )
            })?;
        record
            .valid_until(max_age)
            .filter(|until| now < *until)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Simulated gimbal body sample expired",
                )
            })
    }

    fn prepare_command(
        &self,
        command: GimbalCommand,
        now: Instant,
        deadline: Instant,
    ) -> io::Result<PreparedCommand> {
        if now >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let mut target_rad = self.target_rad;
        let mut bound_source = self.bound_source;
        let mut clear_sample = false;
        let mut dispatch_deadline = deadline;
        let mut disable = false;
        let evidence = match command {
            GimbalCommand::Stop => {
                target_rad = self.home_rad;
                bound_source = None;
                clear_sample = true;
                disable = true;
                "simulated gimbal stopped"
            }
            GimbalCommand::Calibrate => {
                target_rad = self.home_rad;
                bound_source = None;
                clear_sample = true;
                "simulated gimbal calibrated"
            }
            GimbalCommand::Home => {
                target_rad = self.home_rad;
                "simulated gimbal homed"
            }
            GimbalCommand::BindBody { source_generation } => {
                let record = self
                    .last_body_sample
                    .ok_or_else(|| invalid("Simulated gimbal has no body attitude sample"))?;
                if record.source_generation != source_generation {
                    return Err(invalid(
                        "Simulated gimbal body attitude sample does not match requested generation",
                    ));
                }
                dispatch_deadline = deadline.min(self.fresh_body_until(
                    source_generation,
                    BODY_VALIDITY_WINDOW,
                    now,
                )?);
                bound_source = Some(source_generation);
                "simulated gimbal bound to body"
            }
            GimbalCommand::BodyJoint {
                target,
                max_report_age,
            } => {
                let bound = self
                    .bound_source
                    .ok_or_else(|| invalid("Simulated gimbal is not bound to body"))?;
                dispatch_deadline =
                    deadline.min(self.fresh_body_until(bound, max_report_age, now)?);
                match target {
                    BodyJointTarget::Pitch(deg) => {
                        target_rad[0] = self.clamp_rad(0, f64::from(deg).to_radians())?;
                    }
                    BodyJointTarget::Yaw(deg) => {
                        target_rad[1] = self.clamp_rad(1, f64::from(deg).to_radians())?;
                    }
                    BodyJointTarget::Roll(deg) => {
                        target_rad[2] = self.clamp_rad(2, f64::from(deg).to_radians())?;
                    }
                }
                "simulated gimbal body joint adopted"
            }
            GimbalCommand::Relative { yaw_deg, pitch_deg } => {
                target_rad = [
                    self.clamp_rad(0, self.home_rad[0] + f64::from(pitch_deg).to_radians())?,
                    self.clamp_rad(1, self.home_rad[1] + f64::from(yaw_deg).to_radians())?,
                    self.home_rad[2],
                ];
                "simulated gimbal relative target adopted"
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "Unsupported simulated gimbal command",
                ));
            }
        };
        Ok(PreparedCommand {
            target_rad,
            bound_source,
            clear_sample,
            dispatch_deadline,
            disable,
            evidence,
        })
    }

    fn execute_prepared(
        &mut self,
        tx: Transaction,
        command: GimbalCommand,
        prepared: PreparedCommand,
        fence: &SimFence,
    ) -> io::Result<Receipt> {
        let PreparedCommand {
            target_rad,
            bound_source,
            clear_sample,
            dispatch_deadline,
            disable,
            evidence,
        } = prepared;
        let dispatch = if disable {
            self.head.disable_head(dispatch_deadline)
        } else {
            self.head
                .set_head_target(target_rad, &|| fence.is_closed(), dispatch_deadline)
        };
        let receipt = match dispatch {
            Ok(()) => {
                self.target_rad = target_rad;
                self.bound_source = bound_source;
                if clear_sample {
                    self.last_body_sample = None;
                }
                self.last_request_sequence = self.last_request_sequence.wrapping_add(1);
                Receipt {
                    transaction: tx,
                    transmission: Transmission::Sent,
                    adoption: Adoption::Adopted,
                    observed_at: Instant::now(),
                    evidence: evidence.to_owned(),
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::TimedOut
                ) =>
            {
                Receipt {
                    transaction: tx,
                    transmission: Transmission::NotSent,
                    adoption: Adoption::NotAdopted,
                    observed_at: Instant::now(),
                    evidence: format!("simulated gimbal command not dispatched: {error}"),
                }
            }
            Err(error) => Receipt {
                transaction: tx,
                transmission: Transmission::Sent,
                adoption: Adoption::Unknown,
                observed_at: Instant::now(),
                evidence: format!("simulated gimbal command outcome uncertain: {error}"),
            },
        };
        self.receipts.insert(tx, (command, receipt.clone()));
        Ok(receipt)
    }
}

impl<H: HeadActuator> HardwareBackend for SimGimbal<H> {
    type Capabilities = Option<Arc<GimbalCapabilities>>;
    type Observation = GimbalStatus;

    fn capabilities(&self) -> &Self::Capabilities {
        &self.active_capabilities
    }

    fn read(&mut self, deadline: Instant) -> io::Result<Self::Observation> {
        let generation = Generation::new(self.generation);
        let (fence, binding) = self.ensure_open_fence(generation)?;
        let state = self
            .head
            .read_head_state_fenced(&|| fence.is_closed(), deadline)?;
        self.ensure_open_fence(generation)?;
        self.frame_sequence = self.frame_sequence.wrapping_add(1);
        let read_cutoff = Instant::now().max(state.observed_at);
        let body_joints = self
            .bound_source
            .filter(|_| state.enabled)
            .and_then(|bound| {
                self.fresh_body_until(bound, BODY_VALIDITY_WINDOW, read_cutoff)
                    .ok()
            })
            .map(|source_valid_until| BodyJointFeedback {
                yaw_target_deg: self.target_rad[1].to_degrees() as f32,
                pitch_target_deg: self.target_rad[0].to_degrees() as f32,
                roll_target_deg: self.target_rad[2].to_degrees() as f32,
                roll_deg: state.positions_rad[2].to_degrees() as f32,
                roll_rate_deg_per_s: state.velocities_rad_s[2].to_degrees() as f32,
                source_valid_until,
            });
        // Unbound CalibrationAlignment reports angles relative to configured home_rad so
        // Console's homing verification works for any valid non-zero home pose; bound
        // CommandCenter reports exact body-relative joint angles.
        let (pitch_deg, yaw_deg, pitch_reference) = if body_joints.is_some() {
            (
                state.positions_rad[0].to_degrees() as f32,
                state.positions_rad[1].to_degrees() as f32,
                PitchReference::CommandCenter,
            )
        } else {
            (
                (state.positions_rad[0] - self.home_rad[0]).to_degrees() as f32,
                (state.positions_rad[1] - self.home_rad[1]).to_degrees() as f32,
                PitchReference::CalibrationAlignment,
            )
        };
        Ok(GimbalStatus {
            binding,
            generation,
            frame_sequence: self.frame_sequence,
            received_at: state.observed_at,
            state: if state.enabled {
                STATE_STABILIZED
            } else {
                STATE_IDLE
            },
            active_axis: if body_joints.is_some() {
                ACTIVE_AXIS_BODY
            } else {
                ACTIVE_AXIS_IDLE
            },
            calibrated_mask: CALIBRATED_MASK_READY,
            fault: 0,
            uptime_ms: u32::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u32::MAX),
            last_request_sequence: self.last_request_sequence,
            attitude: Some(GimbalAttitude {
                yaw_deg,
                pitch_deg,
                pitch_reference,
                yaw_rate_deg_per_s: state.velocities_rad_s[1].to_degrees() as f32,
            }),
            body_joints,
            fault_diagnostics: None,
            body_fault_reason: None,
        })
    }
}

impl<H: HeadActuator> CommandBackend for SimGimbal<H> {
    type Command = GimbalCommand;
    type Receipt = Receipt;

    fn acquire(&mut self, deadline: Instant) -> io::Result<Generation> {
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.head.acquire_head(deadline)?;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.active_capabilities = Some(sim_capabilities());
        self.fence = Some(SimFence::default());
        self.target_rad = self.home_rad;
        self.bound_source = None;
        self.last_body_sample = None;
        Ok(Generation::new(self.generation))
    }

    fn submit(
        &mut self,
        transaction: Transaction,
        command: Self::Command,
        deadline: Instant,
    ) -> io::Result<Self::Receipt> {
        self.submit_guarded(transaction, command, deadline, || Ok(()))
    }

    fn query(&mut self, transaction: Transaction) -> Option<&Self::Receipt> {
        self.receipts.get(&transaction).map(|(_, receipt)| receipt)
    }

    fn revoke(&mut self, generation: Generation, deadline: Instant) -> io::Result<()> {
        if self.generation != generation.get() {
            return Err(invalid("Gimbal revocation generation mismatch"));
        }
        if let Some(fence) = &self.fence {
            let _ = fence.close();
        }
        let result = self.head.release_head(deadline);
        self.target_rad = self.home_rad;
        self.bound_source = None;
        self.last_body_sample = None;
        if result.is_ok() {
            self.active_capabilities = None;
        }
        result
    }
}

impl<H: HeadActuator> GimbalControl for SimGimbal<H> {
    type Fence = SimFence;

    fn service_timing(&self) -> ServiceTiming {
        default_service_timing()
    }

    fn fence(&self, generation: Generation) -> io::Result<Self::Fence> {
        if self.generation != generation.get() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Gimbal generation mismatch",
            ));
        }
        self.fence
            .clone()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "Gimbal not acquired"))
    }

    fn submit_guarded<G>(
        &mut self,
        transaction: Transaction,
        command: GimbalCommand,
        deadline: Instant,
        guard: impl FnOnce() -> io::Result<G>,
    ) -> io::Result<Receipt> {
        if let Some((original, receipt)) = self.receipts.get(&transaction) {
            return if *original == command {
                Ok(receipt.clone())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "Original gimbal transaction number is bound to a different command",
                ))
            };
        }
        self.ensure_open_fence(transaction.generation)?;
        let required = if matches!(command, GimbalCommand::Stop) {
            1
        } else {
            2
        };
        if self.receipt_capacity.saturating_sub(self.receipts.len()) < required {
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                "Simulated gimbal receipt capacity exhausted",
            ));
        }
        let prepared = self.prepare_command(command, Instant::now(), deadline)?;
        let admitted = guard()?;
        let (fence, _) = self.ensure_open_fence(transaction.generation)?;
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.receipts.insert(
            transaction,
            (
                command,
                Receipt {
                    transaction,
                    transmission: Transmission::NotSent,
                    adoption: Adoption::NotAdopted,
                    observed_at: Instant::now(),
                    evidence: String::new(),
                },
            ),
        );
        drop(admitted);
        self.execute_prepared(transaction, command, prepared, &fence)
    }
}

impl<H: HeadActuator> BodyControl for SimGimbal<H> {
    fn publish_body_sample(
        &mut self,
        generation: Generation,
        sample: BodySample,
        deadline: Instant,
    ) -> io::Result<()> {
        let now = Instant::now();
        if now >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.ensure_open_fence(generation)?;
        self.last_body_sample = Some(BodySampleState::from_sample(sample, now, monotonic_ns())?);
        Ok(())
    }
}

pub(crate) struct EmbeddedGimbal {
    shutdown: Arc<RuntimeShutdown>,
    handle: Option<JoinHandle<io::Result<()>>>,
}

impl EmbeddedGimbal {
    pub(crate) fn spawn(
        profile: PathBuf,
        bridge: HeadGimbalBridge,
        deadline: Instant,
    ) -> io::Result<Self> {
        let shutdown = Arc::new(RuntimeShutdown::default());
        let worker_shutdown = Arc::clone(&shutdown);
        let handle = thread::Builder::new()
            .name("mujoco-gimbal".into())
            .spawn(move || {
                RuntimeHost::embedded(&profile, &worker_shutdown)
                    .allow_shared_role_uid()
                    .run_gimbal_with_body(
                        |_input: &SimGimbalHardware, _reserved: &BTreeSet<PathBuf>| Ok(()),
                        |input: &SimGimbalHardware| input.validate(),
                        qualify_report_age,
                        move |input: SimGimbalHardware, _startup: Instant| {
                            let attitude_bridge = bridge.clone();
                            let gimbal = SimGimbal::open(input, bridge)?;
                            let body =
                                GimbalBody::new(move || attitude_bridge.body_attitude_sample());
                            Ok((gimbal, Some(body)))
                        },
                    )
            })?;

        if shutdown.wait_published(deadline) {
            return Ok(Self {
                shutdown,
                handle: Some(handle),
            });
        }
        shutdown.request();
        let join_deadline = Instant::now() + Duration::from_secs(2);
        if !shutdown.wait_exited(join_deadline) {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Embedded simulated gimbal did not exit within shutdown deadline",
            ));
        }
        let result = handle
            .join()
            .map_err(|_| io::Error::other("Embedded simulated gimbal panicked"))?;
        match result {
            Err(error) => Err(error),
            Ok(()) if Instant::now() >= deadline => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Embedded simulated gimbal listener publication timed out",
            )),
            Ok(()) => Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "Embedded simulated gimbal exited before publishing listeners",
            )),
        }
    }

    pub(crate) fn shutdown(&mut self) -> io::Result<()> {
        self.shutdown.request();
        if let Some(handle) = self.handle.take() {
            return handle
                .join()
                .map_err(|_| io::Error::other("Embedded simulated gimbal panicked"))?;
        }
        Ok(())
    }
}

impl Drop for EmbeddedGimbal {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            eprintln!("Embedded simulated gimbal shutdown error: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_hardware_sdk::RequestNumber;
    use std::sync::Mutex;

    struct MockHead {
        limits: [[f64; 2]; 3],
        home: [f64; 3],
        state: Arc<Mutex<([f64; 3], bool)>>,
        fail_next_target: Arc<AtomicBool>,
        observed_at: Arc<Mutex<Option<Instant>>>,
    }

    impl MockHead {
        fn new(limits: [[f64; 2]; 3], home: [f64; 3]) -> Self {
            Self {
                limits,
                home,
                state: Arc::new(Mutex::new((home, false))),
                fail_next_target: Arc::new(AtomicBool::new(false)),
                observed_at: Arc::new(Mutex::new(None)),
            }
        }

        fn default_zero() -> Self {
            let lim = [-30_f64.to_radians(), 30_f64.to_radians()];
            Self::new([lim; 3], [0.0; 3])
        }
    }

    impl HeadActuator for MockHead {
        fn head_limits_and_home(&self) -> io::Result<([[f64; 2]; 3], [f64; 3])> {
            Ok((self.limits, self.home))
        }
        fn acquire_head(&self, _: Instant) -> io::Result<()> {
            Ok(())
        }
        fn release_head(&self, _: Instant) -> io::Result<()> {
            let mut s = self.state.lock().unwrap();
            s.0 = self.home;
            s.1 = false;
            Ok(())
        }
        fn set_head_target(
            &self,
            targets_rad: [f64; 3],
            is_closed: &dyn Fn() -> bool,
            deadline: Instant,
        ) -> io::Result<()> {
            if is_closed() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Gimbal admission fence is closed",
                ));
            }
            if self.fail_next_target.swap(false, Ordering::AcqRel) || Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let mut s = self.state.lock().unwrap();
            s.0 = targets_rad;
            s.1 = true;
            Ok(())
        }
        fn disable_head(&self, _: Instant) -> io::Result<()> {
            let mut s = self.state.lock().unwrap();
            s.0 = self.home;
            s.1 = false;
            Ok(())
        }
        fn read_head_state_fenced(
            &self,
            is_closed: &dyn Fn() -> bool,
            _: Instant,
        ) -> io::Result<HeadState> {
            if is_closed() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let s = self.state.lock().unwrap();
            let observed_at = self
                .observed_at
                .lock()
                .unwrap()
                .unwrap_or_else(Instant::now);
            Ok(HeadState {
                positions_rad: s.0,
                velocities_rad_s: [0.0; 3],
                enabled: s.1,
                observed_at,
            })
        }
    }

    fn hw(receipt_capacity: usize, home_deg: [f64; 3]) -> SimGimbalHardware {
        SimGimbalHardware {
            receipt_capacity: NonZeroUsize::new(receipt_capacity).unwrap(),
            yaw_deg: [-30.0, 30.0],
            pitch_deg: [-30.0, 30.0],
            roll_deg: [-30.0, 30.0],
            home_deg,
        }
    }

    fn future() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    fn fresh_sample(generation: u64, age_ms: u64, uncertainty_ms: u64) -> BodySample {
        BodySample {
            source_generation: generation,
            source_time_ns: monotonic_ns().saturating_sub(age_ms * 1_000_000),
            uncertainty_ns: uncertainty_ms * 1_000_000,
            orientation_wxyz: [1.0, 0.0, 0.0, 0.0],
            angular_velocity_rad_per_s: [0.0; 3],
        }
    }

    fn submit(
        gimbal: &mut SimGimbal<MockHead>,
        generation: Generation,
        seq: u64,
        cmd: GimbalCommand,
    ) -> io::Result<Receipt> {
        gimbal.submit_guarded(
            Transaction::new(generation, RequestNumber::new(seq)),
            cmd,
            future(),
            || Ok(()),
        )
    }

    #[test]
    fn console_three_axis_lifecycle() {
        let mut gimbal = SimGimbal::open(hw(16, [0.0; 3]), MockHead::default_zero()).unwrap();
        let generation = gimbal.acquire(future()).unwrap();

        let idle = gimbal.read(future()).unwrap();
        assert_eq!(idle.state, STATE_IDLE);
        assert_eq!(idle.active_axis, ACTIVE_AXIS_IDLE);
        assert!(idle.body_joints.is_none());

        submit(&mut gimbal, generation, 1, GimbalCommand::Calibrate).unwrap();
        submit(&mut gimbal, generation, 2, GimbalCommand::Home).unwrap();
        let homed = gimbal.read(future()).unwrap();
        assert_eq!(homed.state, STATE_STABILIZED);
        assert_eq!(
            homed.attitude.unwrap().pitch_reference,
            PitchReference::CalibrationAlignment
        );

        gimbal
            .publish_body_sample(generation, fresh_sample(1, 0, 0), future())
            .unwrap();
        let bind = submit(
            &mut gimbal,
            generation,
            3,
            GimbalCommand::BindBody {
                source_generation: 1,
            },
        )
        .unwrap();
        // Idempotent replay succeeds; conflicting command on same tx returns AlreadyExists.
        assert_eq!(
            submit(
                &mut gimbal,
                generation,
                3,
                GimbalCommand::BindBody {
                    source_generation: 1
                },
            )
            .unwrap()
            .transaction,
            bind.transaction
        );
        assert_eq!(
            submit(&mut gimbal, generation, 3, GimbalCommand::Home)
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );

        let max_report_age = Duration::from_millis(500);
        submit(
            &mut gimbal,
            generation,
            4,
            GimbalCommand::BodyJoint {
                target: BodyJointTarget::Yaw(12.0),
                max_report_age,
            },
        )
        .unwrap();
        submit(
            &mut gimbal,
            generation,
            5,
            GimbalCommand::BodyJoint {
                target: BodyJointTarget::Pitch(-8.0),
                max_report_age,
            },
        )
        .unwrap();
        submit(
            &mut gimbal,
            generation,
            6,
            GimbalCommand::BodyJoint {
                target: BodyJointTarget::Roll(5.0),
                max_report_age,
            },
        )
        .unwrap();
        let bound = gimbal.read(future()).unwrap();
        assert_eq!(bound.active_axis, ACTIVE_AXIS_BODY);
        let att = bound.attitude.unwrap();
        assert_eq!(att.pitch_reference, PitchReference::CommandCenter);
        assert!((att.yaw_deg - 12.0).abs() < 1e-3);
        assert!((att.pitch_deg - (-8.0)).abs() < 1e-3);
        let bj = bound.body_joints.unwrap();
        assert!((bj.roll_deg - 5.0).abs() < 1e-3);

        submit(&mut gimbal, generation, 7, GimbalCommand::Stop).unwrap();
        let stopped = gimbal.read(future()).unwrap();
        assert_eq!(stopped.state, STATE_IDLE);
        assert!(stopped.body_joints.is_none());
        gimbal.revoke(generation, future()).unwrap();
    }

    #[test]
    fn failed_command_leaves_targets_and_receipts_clean() {
        let head = MockHead::default_zero();
        let fail = Arc::clone(&head.fail_next_target);
        let mut gimbal = SimGimbal::open(hw(16, [0.0; 3]), head).unwrap();
        let generation = gimbal.acquire(future()).unwrap();
        gimbal
            .publish_body_sample(generation, fresh_sample(1, 0, 0), future())
            .unwrap();
        submit(
            &mut gimbal,
            generation,
            1,
            GimbalCommand::BindBody {
                source_generation: 1,
            },
        )
        .unwrap();

        fail.store(true, Ordering::Release);
        let failed_tx = Transaction::new(generation, RequestNumber::new(2));
        let receipt = gimbal
            .submit_guarded(
                failed_tx,
                GimbalCommand::BodyJoint {
                    target: BodyJointTarget::Yaw(15.0),
                    max_report_age: Duration::from_millis(500),
                },
                future(),
                || Ok(()),
            )
            .unwrap();
        assert_eq!(receipt.transmission, Transmission::NotSent);
        assert_eq!(receipt.adoption, Adoption::NotAdopted);
        assert_eq!(gimbal.query(failed_tx), Some(&receipt));

        // Subsequent Pitch command must NOT carry over the failed Yaw=15 deg target.
        submit(
            &mut gimbal,
            generation,
            3,
            GimbalCommand::BodyJoint {
                target: BodyJointTarget::Pitch(-6.0),
                max_report_age: Duration::from_millis(500),
            },
        )
        .unwrap();
        let status = gimbal.read(future()).unwrap();
        assert!(status.attitude.unwrap().yaw_deg.abs() < 1e-3);
        assert!((status.attitude.unwrap().pitch_deg - (-6.0)).abs() < 1e-3);
    }

    #[test]
    fn non_zero_home_frame_alignment_and_relative_offset() {
        let home_deg = [4.0_f64, 5.73, -2.86];
        let home_rad = home_deg.map(f64::to_radians);
        let lim = [-30_f64.to_radians(), 30_f64.to_radians()];
        let head = MockHead::new([lim; 3], home_rad);
        let state = Arc::clone(&head.state);
        let mut gimbal = SimGimbal::open(hw(16, home_deg), head).unwrap();
        let generation = gimbal.acquire(future()).unwrap();

        submit(&mut gimbal, generation, 1, GimbalCommand::Home).unwrap();
        let homed = gimbal.read(future()).unwrap();
        let att = homed.attitude.unwrap();
        assert_eq!(att.pitch_reference, PitchReference::CalibrationAlignment);
        assert!(att.yaw_deg.abs() < 1e-3 && att.pitch_deg.abs() < 1e-3);
        assert!((state.lock().unwrap().0[1].to_degrees() - 5.73).abs() < 1e-3);

        submit(
            &mut gimbal,
            generation,
            2,
            GimbalCommand::Relative {
                yaw_deg: 2.0,
                pitch_deg: -1.0,
            },
        )
        .unwrap();
        assert!((state.lock().unwrap().0[1].to_degrees() - 7.73).abs() < 1e-3);
        assert!((state.lock().unwrap().0[0].to_degrees() - 3.0).abs() < 1e-3);

        gimbal
            .publish_body_sample(generation, fresh_sample(1, 0, 0), future())
            .unwrap();
        submit(
            &mut gimbal,
            generation,
            3,
            GimbalCommand::BindBody {
                source_generation: 1,
            },
        )
        .unwrap();
        let bound = gimbal.read(future()).unwrap();
        assert_eq!(
            bound.attitude.unwrap().pitch_reference,
            PitchReference::CommandCenter
        );
        assert!((bound.attitude.unwrap().yaw_deg - 7.73).abs() < 1e-3);
        assert!((bound.body_joints.unwrap().roll_deg - (-2.86)).abs() < 1e-3);
    }

    #[test]
    fn revoke_clears_prior_generation_targets_and_sample() {
        let mut gimbal = SimGimbal::open(hw(16, [0.0; 3]), MockHead::default_zero()).unwrap();
        let gen1 = gimbal.acquire(future()).unwrap();
        gimbal
            .publish_body_sample(gen1, fresh_sample(1, 0, 0), future())
            .unwrap();
        submit(
            &mut gimbal,
            gen1,
            1,
            GimbalCommand::BindBody {
                source_generation: 1,
            },
        )
        .unwrap();
        submit(
            &mut gimbal,
            gen1,
            2,
            GimbalCommand::BodyJoint {
                target: BodyJointTarget::Roll(10.0),
                max_report_age: Duration::from_millis(500),
            },
        )
        .unwrap();
        gimbal.revoke(gen1, future()).unwrap();

        let gen2 = gimbal.acquire(future()).unwrap();
        assert!(
            submit(
                &mut gimbal,
                gen2,
                1,
                GimbalCommand::BindBody {
                    source_generation: 1
                },
            )
            .is_err()
        );
        submit(
            &mut gimbal,
            gen2,
            2,
            GimbalCommand::Relative {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
            },
        )
        .unwrap();
        gimbal
            .publish_body_sample(gen2, fresh_sample(2, 0, 0), future())
            .unwrap();
        submit(
            &mut gimbal,
            gen2,
            3,
            GimbalCommand::BindBody {
                source_generation: 2,
            },
        )
        .unwrap();
        assert!(
            gimbal
                .read(future())
                .unwrap()
                .body_joints
                .unwrap()
                .roll_deg
                .abs()
                < 1e-3
        );
    }

    #[test]
    fn body_sample_freshness_validation_and_expiry() {
        let head = MockHead::default_zero();
        let observed_at = Arc::clone(&head.observed_at);
        let mut gimbal = SimGimbal::open(hw(16, [0.0; 3]), head).unwrap();
        let generation = gimbal.acquire(future()).unwrap();

        // Reject bad quaternion norm and future timestamps.
        let mut bad_quat = fresh_sample(1, 0, 0);
        bad_quat.orientation_wxyz = [2.0, 0.0, 0.0, 0.0];
        assert!(
            gimbal
                .publish_body_sample(generation, bad_quat, future())
                .is_err()
        );
        let mut future_ts = fresh_sample(1, 0, 0);
        future_ts.source_time_ns = monotonic_ns().saturating_add(5_000_000_000);
        assert!(
            gimbal
                .publish_body_sample(generation, future_ts, future())
                .is_err()
        );

        // Stale sample (age > 1s or uncertainty > max_report_age) fails closed.
        gimbal
            .publish_body_sample(generation, fresh_sample(1, 1500, 0), future())
            .unwrap();
        assert_eq!(
            submit(
                &mut gimbal,
                generation,
                1,
                GimbalCommand::BindBody {
                    source_generation: 1
                },
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::TimedOut
        );

        // Fresh sample binds, but uncertainty exceeding max_report_age rejects BodyJoint.
        gimbal
            .publish_body_sample(generation, fresh_sample(1, 100, 200), future())
            .unwrap();
        submit(
            &mut gimbal,
            generation,
            2,
            GimbalCommand::BindBody {
                source_generation: 1,
            },
        )
        .unwrap();
        assert_eq!(
            submit(
                &mut gimbal,
                generation,
                3,
                GimbalCommand::BodyJoint {
                    target: BodyJointTarget::Yaw(5.0),
                    max_report_age: Duration::from_millis(250),
                },
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::TimedOut
        );

        // Expired sample drops body_joints even if cached HeadState.observed_at is older.
        *observed_at.lock().unwrap() = Some(Instant::now() - Duration::from_secs(2));
        gimbal.last_body_sample.as_mut().unwrap().age_at_receive = Duration::from_secs(2);
        assert!(gimbal.read(future()).unwrap().body_joints.is_none());
    }

    #[test]
    fn receipt_capacity_reserves_stop_and_never_evicts() {
        let mut gimbal = SimGimbal::open(hw(3, [0.0; 3]), MockHead::default_zero()).unwrap();
        let generation = gimbal.acquire(future()).unwrap();
        submit(&mut gimbal, generation, 1, GimbalCommand::Home).unwrap();
        submit(&mut gimbal, generation, 2, GimbalCommand::Calibrate).unwrap();
        assert_eq!(
            submit(&mut gimbal, generation, 3, GimbalCommand::Home)
                .unwrap_err()
                .kind(),
            io::ErrorKind::StorageFull
        );
        submit(&mut gimbal, generation, 4, GimbalCommand::Stop).unwrap();
        assert_eq!(
            submit(&mut gimbal, generation, 1, GimbalCommand::Home)
                .unwrap()
                .transaction
                .request,
            RequestNumber::new(1)
        );
        assert_eq!(
            submit(&mut gimbal, generation, 1, GimbalCommand::Stop)
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
    }

    #[test]
    fn fence_closure_mid_read_returns_interrupted() {
        let mut gimbal = SimGimbal::open(hw(8, [0.0; 3]), MockHead::default_zero()).unwrap();
        let generation = gimbal.acquire(future()).unwrap();
        gimbal.fence(generation).unwrap().close().unwrap();
        assert_eq!(
            gimbal.read(future()).unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
    }

    #[test]
    fn qualify_axis_limits_and_home_rejects_inverted_intersection_and_mismatch() {
        let phys = [[-30_f64.to_radians(), 30_f64.to_radians()]; 3];
        let mut inverted = hw(8, [30.002, 0.0, 0.0]);
        inverted.pitch_deg = [30.001, 30.003];
        assert!(qualify_axis_limits_and_home(&inverted, phys, [0.0; 3]).is_err());
        assert!(qualify_axis_limits_and_home(&hw(8, [1.0, 0.0, 0.0]), phys, [0.0; 3]).is_err());
        let (eff, home) = qualify_axis_limits_and_home(&hw(8, [0.0; 3]), phys, [0.0; 3]).unwrap();
        assert_eq!(home, [0.0; 3]);
        assert!((eff[0][0] - phys[0][0]).abs() < 1e-6);
    }

    #[test]
    fn qualify_config_file_end_to_end() {
        let dir = std::env::temp_dir().join(format!("sim-gimbal-qual-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let grt = dir.join("grt");
        let gst = dir.join("gst");
        let gcfg = dir.join("gimbal.json");
        let write_cfg = |service_period_ms: u64, roll_hi: f64| {
            let body = serde_json::json!({
                "version": 2,
                "runtime_directory": grt,
                "persistent_directory": gst,
                "sockets": {
                    "lock": grt.join("lock"),
                    "control": grt.join("control.sock"),
                    "skill": grt.join("skill.sock"),
                    "management": grt.join("manage.sock"),
                    "observations": [{
                        "path": grt.join("obs.sock"),
                        "uid": 1000,
                        "feedback": true,
                        "receipts": false,
                        "capacity": 8,
                        "check_period": {"secs": 0, "nanos": 50_000_000}
                    }]
                },
                "ledger": gst.join("originals.sqlite"),
                "supervisor_uid": 1000,
                "startup_budget": {"secs": 5, "nanos": 0},
                "local_io_budget": {"secs": 2, "nanos": 0},
                "shutdown_check_period": {"secs": 0, "nanos": 20_000_000},
                "max_connections_per_endpoint": 4,
                "control": {
                    "identity": "sim-gimbal",
                    "observation_readers": 1,
                    "device": {"resource": "sim-head"},
                    "sources": [{"uid": 1000, "identity": "console", "generation": 1, "role": "independent", "modes": ["discrete"]}],
                    "modes": [{
                        "name": "discrete",
                        "priority": 1,
                        "preempts": [],
                        "scope": {
                            "yaw_deg": [-30.0, 30.0],
                            "pitch_deg": [-30.0, 30.0],
                            "service_period": {"secs": 0, "nanos": service_period_ms * 1_000_000},
                            "status_budget": {"secs": 0, "nanos": 10_000_000},
                            "command_budget": {"secs": 60, "nanos": 0}
                        }
                    }]
                },
                "hardware": {
                    "receipt_capacity": 8,
                    "yaw_deg": [-30.0, 30.0],
                    "pitch_deg": [-30.0, 30.0],
                    "roll_deg": [-30.0, roll_hi],
                    "home_deg": [0.0, 0.0, 0.0]
                }
            });
            std::fs::write(&gcfg, serde_json::to_vec(&body).unwrap()).unwrap();
        };
        let head_json = serde_json::json!({
            "schema_version": 1,
            "pitch": {"home_rad": 0.0, "range_rad": [-30_f64.to_radians(), 30_f64.to_radians()]},
            "yaw":   {"home_rad": 0.0, "range_rad": [-30_f64.to_radians(), 30_f64.to_radians()]},
            "roll":  {"home_rad": 0.0, "range_rad": [-30_f64.to_radians(), 30_f64.to_radians()]}
        })
        .to_string();
        let body_paths = QualifiedPaths {
            runtime_directory: dir.join("brt"),
            persistent_directory: dir.join("bst"),
            files: BTreeSet::new(),
        };
        write_cfg(12, 30.0);
        qualify_config_file(&gcfg, &body_paths, &head_json).unwrap();
        // Reject service window overflow, physical bound overflow, and overlapping Body paths.
        write_cfg(195, 30.0);
        assert!(qualify_config_file(&gcfg, &body_paths, &head_json).is_err());
        write_cfg(12, 45.0);
        assert!(qualify_config_file(&gcfg, &body_paths, &head_json).is_err());
        write_cfg(12, 30.0);
        let overlapping = QualifiedPaths {
            runtime_directory: grt.clone(),
            persistent_directory: dir.join("bst"),
            files: BTreeSet::new(),
        };
        assert!(qualify_config_file(&gcfg, &overlapping, &head_json).is_err());
        // Extra file placed inside the peer host's runtime/persistent dir must also be rejected.
        let mut extra_in_peer_dir = QualifiedPaths {
            runtime_directory: dir.join("brt"),
            persistent_directory: dir.join("bst"),
            files: BTreeSet::new(),
        };
        extra_in_peer_dir
            .files
            .insert(grt.join("leaked-extra.sock"));
        assert!(qualify_config_file(&gcfg, &extra_in_peer_dir, &head_json).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn submit_guarded_rejects_fence_closed_during_guard_without_energizing_head() {
        let head = MockHead::new([[-0.6, 0.6], [-0.6, 0.6], [-0.6, 0.6]], [0.0, 0.0, 0.0]);
        let head_state = Arc::clone(&head.state);
        let mut g = SimGimbal::open(hw(8, [0.0, 0.0, 0.0]), head).unwrap();
        let generation = g.acquire(future()).unwrap();
        let fence = g.fence(generation).unwrap();
        let tx = Transaction {
            generation,
            request: RequestNumber::new(42),
        };
        let err = g
            .submit_guarded(tx, GimbalCommand::Home, future(), || {
                fence.close()?;
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert!(
            !head_state.lock().unwrap().1,
            "head torque must never be energized after fence closes during guard"
        );
    }

    #[test]
    fn submit_guarded_records_not_adopted_receipt_when_fence_closes_after_admission() {
        struct CloseOnDispatchHead {
            inner: MockHead,
            fence: Arc<Mutex<Option<SimFence>>>,
        }
        impl HeadActuator for CloseOnDispatchHead {
            fn acquire_head(&self, deadline: Instant) -> io::Result<()> {
                self.inner.acquire_head(deadline)
            }
            fn release_head(&self, deadline: Instant) -> io::Result<()> {
                self.inner.release_head(deadline)
            }
            fn set_head_target(
                &self,
                targets_rad: [f64; 3],
                is_closed: &dyn Fn() -> bool,
                deadline: Instant,
            ) -> io::Result<()> {
                if let Some(fence) = self.fence.lock().unwrap().as_ref() {
                    fence.close()?;
                }
                if is_closed() {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                self.inner.set_head_target(targets_rad, is_closed, deadline)
            }
            fn disable_head(&self, deadline: Instant) -> io::Result<()> {
                self.inner.disable_head(deadline)
            }
            fn read_head_state_fenced(
                &self,
                is_closed: &dyn Fn() -> bool,
                deadline: Instant,
            ) -> io::Result<HeadState> {
                self.inner.read_head_state_fenced(is_closed, deadline)
            }
            fn head_limits_and_home(&self) -> io::Result<([[f64; 2]; 3], [f64; 3])> {
                self.inner.head_limits_and_home()
            }
        }

        let inner = MockHead::new([[-0.6, 0.6], [-0.6, 0.6], [-0.6, 0.6]], [0.0, 0.0, 0.0]);
        let head_state = Arc::clone(&inner.state);
        let fence_slot = Arc::new(Mutex::new(None));
        let head = CloseOnDispatchHead {
            inner,
            fence: Arc::clone(&fence_slot),
        };
        let mut g = SimGimbal::open(hw(8, [0.0, 0.0, 0.0]), head).unwrap();
        let generation = g.acquire(future()).unwrap();
        *fence_slot.lock().unwrap() = Some(g.fence(generation).unwrap());
        let tx = Transaction {
            generation,
            request: RequestNumber::new(43),
        };
        let receipt = g
            .submit_guarded(tx, GimbalCommand::Home, future(), || Ok(()))
            .unwrap();
        assert_eq!(receipt.transmission, Transmission::NotSent);
        assert_eq!(receipt.adoption, Adoption::NotAdopted);
        assert_eq!(g.query(tx), Some(&receipt));
        assert!(
            !head_state.lock().unwrap().1,
            "head torque must stay disabled when fenced before dispatch"
        );
        // Idempotent retry returns the exact durable receipt without re-admitting.
        let retry = g
            .submit_guarded(tx, GimbalCommand::Home, future(), || -> io::Result<()> {
                panic!("retry must not re-run admission guard")
            })
            .unwrap();
        assert_eq!(retry, receipt);
    }
}
