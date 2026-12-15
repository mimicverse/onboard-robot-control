// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Reference control service. Composition injects a validated body, run binding and record path.

mod actuation;
mod binding;
mod body;
mod cycle;
mod cycle_queue;
mod device;
mod gimbal;
mod grant;
pub use actuation::{
    BodyActuation, CommitPoweredHandoff, HANDOFF_MAX_STEP_RAD, HandoffObservation,
    HandoffWindowRecord, PoweredHandoffBackend, PoweredHandoffPreparation, SmoothstepTrajectory,
    run_powered_handoff,
};
#[cfg(feature = "simulation")]
pub use gimbal::validate_gimbal_service_timing;
pub use gimbal::{GimbalBody, GimbalDevice};
mod observation;
pub use observation::ObservationPermit;
mod operation_wait;
mod playback;
mod policy;
mod record;
mod session;
#[cfg(not(feature = "simulation"))]
mod simulation_disabled;
#[cfg(not(feature = "simulation"))]
use simulation_disabled as simulation;
#[cfg(feature = "simulation")]
mod simulation_enabled;
#[cfg(feature = "simulation")]
use simulation_enabled as simulation;
#[cfg(feature = "simulation")]
pub use simulation_enabled::{
    BodyCancelReset, BodyDynamics, ResetProgress, SimulationObservationCallbacks,
    SimulationObservations,
};
mod stop_window;
mod teaching_capture;
mod tracking;
pub use binding::{
    BodyBinding, BodyMode, BodyScope, DeviceBinding, GimbalBodyMode, GimbalMode,
    JointPositionCondition, JointRange, MissingCandidate, Mode, ModeScope, PlaybackJoint,
    PolicyMode, PrefixEvidence, ReferenceInput, ReferenceKind, RunBinding, RunConfig, Source,
    SourceRole, TrackingMode,
};
use binding::{BoundJoint, SessionSource, invalid};
pub use body::{BodyFeedback, TransitionInput, WalkAcceleration, WalkInput};
pub use device::{
    BodyHandbackNotice, BodyStopRead, BodyStopTime, Device as ManagedHardware, read_host_stop,
};
pub use stop_window::BodyStopConfirmation;

use actuation::ActuationSlot;
use device::Device;
use grant::GateState;
use onboard_hardware_sdk::joint::Control as JointControl;
use onboard_robot_control_sdk::{BootTime, ReleaseTarget, monotonic_ns};
use record::{Record, RecordUse};
use simulation::{CancelResetSlot, DynamicsSlot, ObservationsSlot};
use std::{
    collections::BTreeMap,
    io,
    num::NonZeroUsize,
    path::Path,
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle, Thread},
    time::{Duration, Instant},
};

pub struct Core<B: Device> {
    binding: RunBinding,
    joints: Vec<BoundJoint>,
    boot: String,
    anchor: (Instant, u64),
    record: Record,
    feed: Arc<observation::Feed>,
    body_observations: Option<observation::BodySource>,
    gimbal_attitude: Option<gimbal::GimbalAttitudeSource>,
    ordinary: Mutex<B>,
    stop_read: B::StopRead,
    body_handback: Option<Arc<BodyHandbackNotice>>,
    body_actuation: ActuationSlot<B>,
    body_cancel_reset: CancelResetSlot<B::Revocation>,
    body_dynamics: DynamicsSlot<B>,
    simulation_observations: ObservationsSlot,
    revoke: B::Revocation,
    policy_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    worker_exit: Arc<(Mutex<u64>, Condvar)>,
    gate: Mutex<GateState>,
    releasing: Mutex<std::collections::BTreeMap<(String, u64), ReleaseTarget>>,
    next_connection: std::sync::atomic::AtomicU64,
}

/// Optional projections, actuation hooks, and simulation dynamics supplied when opening a managed Body.
pub struct BodyOptions<B: Device> {
    pub handback: Option<Arc<BodyHandbackNotice>>,
    pub(crate) actuation: ActuationSlot<B>,
    pub(crate) cancel_reset: CancelResetSlot<B::Revocation>,
    pub(crate) dynamics: DynamicsSlot<B>,
    pub body_observations: bool,
}

impl<B: Device> Default for BodyOptions<B> {
    fn default() -> Self {
        Self {
            handback: None,
            actuation: ActuationSlot::none(),
            cancel_reset: CancelResetSlot::none(),
            dynamics: DynamicsSlot::none(),
            body_observations: false,
        }
    }
}

impl<B: Device> BodyOptions<B> {
    pub fn with_handback(mut self, notice: Arc<BodyHandbackNotice>) -> Self {
        self.handback = Some(notice);
        self
    }

    pub fn with_actuation(mut self, actuation: impl BodyActuation<B>) -> Self {
        self.actuation = ActuationSlot::some(Box::new(actuation));
        self
    }

    pub fn with_actuation_boxed(mut self, actuation: Box<dyn BodyActuation<B>>) -> Self {
        self.actuation = ActuationSlot::some(actuation);
        self
    }

    pub fn with_body_observations(mut self, enabled: bool) -> Self {
        self.body_observations = enabled;
        self
    }
}

struct DeviceProjections<B: Device> {
    stop_read: B::StopRead,
    body_handback: Option<Arc<BodyHandbackNotice>>,
    body_actuation: ActuationSlot<B>,
    body_cancel_reset: CancelResetSlot<B::Revocation>,
    body_dynamics: DynamicsSlot<B>,
    body_observations: Option<observation::BodySource>,
    gimbal_attitude: Option<gimbal::GimbalAttitudeSource>,
}

struct CoreLedger {
    feed: Arc<observation::Feed>,
    record: Record,
    gate: GateState,
}

/// Read-only inertial body feedback attached to an observation-only Body binding.
pub struct ObservedBodyFeedback {
    pub source: Arc<BodyFeedback>,
    pub max_age: Duration,
    pub max_span: Duration,
}

/// Identity, encoder domain and freshness of a Body with no command authority.
pub struct BodyObservationBinding {
    pub identity: String,
    pub joints: BTreeMap<String, JointRange>,
    pub max_feedback_age: Duration,
    pub max_sample_span: Duration,
    pub readers: NonZeroUsize,
    pub body_feedback: Option<ObservedBodyFeedback>,
}

impl<B: JointControl + Send + 'static> Core<B> {
    /// Start passive observation only after checking for unresolved control effects.
    /// The assembly must supply a Body backend without write capability.
    pub fn open_observed_body(
        input: BodyObservationBinding,
        record_path: &Path,
        open_body: impl FnOnce() -> io::Result<B>,
    ) -> io::Result<Arc<Self>> {
        if input.identity.trim().is_empty()
            || input.joints.is_empty()
            || input.max_feedback_age.is_zero()
            || input.max_sample_span.is_zero()
            || input.joints.values().any(|range| {
                !range.min_rad.is_finite()
                    || !range.max_rad.is_finite()
                    || range.min_rad > range.max_rad
            })
        {
            return Err(invalid("invalid observation-only Body binding"));
        }
        let body_observations = input
            .body_feedback
            .map(|body| observation::BodySource::new(body.source, body.max_age, body.max_span))
            .transpose()?;
        let binding = RunBinding {
            config: RunConfig {
                identity: input.identity,
                device: DeviceBinding::Body(BodyBinding {
                    joints: input.joints,
                    max_feedback_age: input.max_feedback_age,
                    max_sample_span: input.max_sample_span,
                    locomotion_session: false,
                    adoption_margin: Duration::ZERO,
                    stopped_velocity_rad_per_s: 0.0,
                    feedback_limit_margin_rad: 0.0,
                    max_active_velocity_rad_per_s: None,
                    max_tracking_error_rad: None,
                    stop_confirmation: BodyStopConfirmation {
                        minimum_duration: Duration::ZERO,
                        max_sample_gap: Duration::ZERO,
                        cancel_settlement_max_wait: None,
                    },
                }),
                sources: BTreeMap::new(),
                modes: Vec::new(),
                observation_readers: input.readers.get(),
                max_grant: Duration::ZERO,
                protection_budget: Duration::ZERO,
            },
            valid_for: Duration::ZERO,
            reclaim_after: Duration::ZERO,
        };
        let feed = Arc::new(observation::Feed::new(input.readers.get())?);
        let record = Record::open(record_path, Arc::clone(&feed), RecordUse::Observation)?;
        let boot = read_boot_id()?;
        let body = open_body()?;
        let joints = binding
            .config
            .body()
            .bind_device(body.capabilities(), &[])?;
        let revoke = body.revocation();
        Ok(Self::from_device(
            binding,
            body,
            revoke,
            DeviceProjections {
                stop_read: read_host_stop,
                body_handback: None,
                body_actuation: ActuationSlot::none(),
                body_cancel_reset: CancelResetSlot::none(),
                body_dynamics: DynamicsSlot::none(),
                body_observations,
                gimbal_attitude: None,
            },
            joints,
            boot,
            CoreLedger {
                feed,
                record,
                gate: GateState::new(false),
            },
        ))
    }

    /// Check the run configuration before calling the assembly's body opener.
    /// Qualify the actual capabilities before opening the control record.
    pub fn open_with(
        binding: RunBinding,
        record_path: &Path,
        open_body: impl FnOnce() -> io::Result<(B, BodyStopRead<B>)>,
    ) -> io::Result<Arc<Self>> {
        Self::open_body(binding, record_path, open_body, BodyOptions::default())
    }

    /// Open a managed Body with explicit handback, observation, and simulation options.
    pub fn open_body(
        binding: RunBinding,
        record_path: &Path,
        open_body: impl FnOnce() -> io::Result<(B, BodyStopRead<B>)>,
        options: BodyOptions<B>,
    ) -> io::Result<Arc<Self>> {
        if options.handback.is_some() && options.cancel_reset.is_configured() {
            return Err(invalid(
                "Body cancellation requires a single device completion path",
            ));
        }
        let boot = read_boot_id()?;
        binding.validate_config()?;
        let DeviceBinding::Body(body_binding) = &binding.config.device else {
            return Err(invalid("body host requires a joint or body run binding"));
        };
        let body_source = options
            .body_observations
            .then(|| observation::BodySource::bind(&binding.config.modes))
            .transpose()?;
        let (body, stop_read) = open_body()?;
        let joints = body_binding.bind_device(body.capabilities(), &binding.config.modes)?;
        let revoke = body.revocation();
        Self::open_device(
            binding,
            body,
            revoke,
            DeviceProjections {
                stop_read,
                body_handback: options.handback,
                body_actuation: options.actuation,
                body_cancel_reset: options.cancel_reset,
                body_dynamics: options.dynamics,
                body_observations: body_source,
                gimbal_attitude: None,
            },
            joints,
            boot,
            record_path,
        )
    }
}

impl<B: Device> Core<B> {
    /// The installed identity used to authorize observation sockets.
    pub fn observation_binding(&self) -> &str {
        &self.binding.config.identity
    }

    fn open_device(
        binding: RunBinding,
        ordinary: B,
        revoke: B::Revocation,
        projections: DeviceProjections<B>,
        joints: Vec<BoundJoint>,
        boot: String,
        record_path: &Path,
    ) -> io::Result<Arc<Self>> {
        let feed = Arc::new(observation::Feed::new(binding.config.observation_readers)?);
        let record = Record::open(
            record_path,
            Arc::clone(&feed),
            RecordUse::Motion {
                cancel_resets: projections.body_cancel_reset.is_configured(),
            },
        )?;
        let unresolved = record.occupied()?;
        let core = Self::from_device(
            binding,
            ordinary,
            revoke,
            projections,
            joints,
            boot,
            CoreLedger {
                feed,
                record,
                gate: GateState::new(!unresolved.is_empty()),
            },
        );
        core.reconcile(unresolved)?;
        Ok(core)
    }

    fn from_device(
        binding: RunBinding,
        ordinary: B,
        revoke: B::Revocation,
        projections: DeviceProjections<B>,
        joints: Vec<BoundJoint>,
        boot: String,
        ledger: CoreLedger,
    ) -> Arc<Self> {
        let simulation_observations = projections.body_dynamics.init_observations(&ordinary);
        Arc::new(Self {
            binding,
            joints,
            boot,
            anchor: bracket_clock_anchor(),
            record: ledger.record,
            feed: ledger.feed,
            body_observations: projections.body_observations,
            gimbal_attitude: projections.gimbal_attitude,
            ordinary: Mutex::new(ordinary),
            stop_read: projections.stop_read,
            body_handback: projections.body_handback,
            body_actuation: projections.body_actuation,
            body_cancel_reset: projections.body_cancel_reset,
            body_dynamics: projections.body_dynamics,
            simulation_observations,
            policy_workers: Mutex::new(Vec::new()),
            workers: Mutex::default(),
            worker_exit: Arc::new((Mutex::new(0), Condvar::new())),
            revoke,
            gate: Mutex::new(ledger.gate),
            releasing: Mutex::default(),
            next_connection: 0.into(),
        })
    }

    fn spawn_worker(&self, work: impl FnOnce() + Send + 'static) -> Thread {
        struct ExitSignal(Arc<(Mutex<u64>, Condvar)>);
        impl Drop for ExitSignal {
            fn drop(&mut self) {
                let mut seq = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
                *seq = seq.wrapping_add(1);
                self.0.1.notify_all();
            }
        }
        let mut workers = self.workers.lock().unwrap();
        workers.retain(|worker| !worker.is_finished());
        let signal = ExitSignal(Arc::clone(&self.worker_exit));
        let worker = thread::spawn(move || {
            let _signal = signal;
            work();
        });
        let handle = worker.thread().clone();
        workers.push(worker);
        handle
    }

    /// Join the binding's background work after draining and closing its sessions.
    pub fn join_workers(&self) -> io::Result<()> {
        self.join_workers_inner(None)
    }

    /// Join the binding's background work within `deadline`, returning `TimedOut` if any worker
    /// does not finish before the shutdown budget expires.
    pub fn join_workers_before(&self, deadline: Instant) -> io::Result<()> {
        self.join_workers_inner(Some(deadline))
    }

    fn join_workers_inner(&self, deadline: Option<Instant>) -> io::Result<()> {
        {
            let gate = self.gate.lock().unwrap();
            if !gate.shutdown_complete() {
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        let mut workers = std::mem::take(&mut *self.workers.lock().unwrap());
        let mut policy = std::mem::take(&mut *self.policy_workers.lock().unwrap());
        for worker in &workers {
            worker.thread().unpark();
        }
        let mut result = Ok(());
        let Some(end) = deadline else {
            for worker in workers.into_iter().chain(policy) {
                if worker.join().is_err() {
                    result = Err(io::Error::other("control background worker panicked"));
                }
            }
            return result;
        };
        let drain_finished = |handles: &mut Vec<JoinHandle<()>>, res: &mut io::Result<()>| {
            let mut i = 0;
            while i < handles.len() {
                if handles[i].is_finished() {
                    if handles.swap_remove(i).join().is_err() {
                        *res = Err(io::Error::other("control background worker panicked"));
                    }
                } else {
                    i += 1;
                }
            }
        };
        let (lock, cv) = &*self.worker_exit;
        loop {
            drain_finished(&mut workers, &mut result);
            drain_finished(&mut policy, &mut result);
            if workers.is_empty() && policy.is_empty() {
                return result;
            }
            let remaining = end.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.workers.lock().unwrap().extend(workers);
                self.policy_workers.lock().unwrap().extend(policy);
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "control background workers did not exit within shutdown deadline",
                ));
            }
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if workers.iter().any(JoinHandle::is_finished)
                || policy.iter().any(JoinHandle::is_finished)
            {
                continue;
            }
            let wait = if policy.is_empty() {
                remaining
            } else {
                remaining.min(Duration::from_millis(5))
            };
            let _ = cv.wait_timeout(guard, wait);
        }
    }

    pub(crate) fn lock_ordinary_until(
        &self,
        end: Instant,
        timeout_message: &'static str,
        poison_message: &'static str,
    ) -> io::Result<std::sync::MutexGuard<'_, B>> {
        loop {
            match self.ordinary.try_lock() {
                Ok(device) => return Ok(device),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let remaining = end.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, timeout_message));
                    }
                    std::thread::sleep(remaining.min(Duration::from_millis(1)));
                }
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    return Err(io::Error::other(poison_message));
                }
            }
        }
    }

    fn deadline(&self, until: &BootTime) -> io::Result<Instant> {
        if until.boot != self.boot {
            return Err(invalid("deadline belongs to another boot"));
        }
        if until.ns <= monotonic_ns() {
            return Err(invalid("deadline expired"));
        }
        self.instant_at(until.ns)
            .ok_or_else(|| invalid("deadline out of range"))
    }

    pub(crate) fn instant_at(&self, timestamp: u64) -> Option<Instant> {
        let (anchor, ns) = self.anchor;
        let delta = Duration::from_nanos(ns.abs_diff(timestamp));
        if timestamp >= ns {
            anchor.checked_add(delta)
        } else {
            anchor.checked_sub(delta)
        }
    }

    fn stamp(&self, observed_at: Instant) -> io::Result<BootTime> {
        let (base, ns) = self.anchor;
        let delta = u64::try_from(
            observed_at
                .max(base)
                .duration_since(observed_at.min(base))
                .as_nanos(),
        )
        .map_err(io::Error::other)?;
        let ns = if observed_at >= base {
            ns.checked_add(delta)
        } else {
            ns.checked_sub(delta)
        }
        .ok_or_else(|| invalid("observation timestamp out of range"))?;
        Ok(BootTime {
            boot: self.boot.clone(),
            ns,
        })
    }
}

pub fn bracket_clock_anchor() -> (Instant, u64) {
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

pub(crate) fn read_boot_id() -> io::Result<String> {
    Ok(std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?
        .trim()
        .to_owned())
}
