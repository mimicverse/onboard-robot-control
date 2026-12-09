// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Reference control service. Composition injects a validated body, run binding and record path.

mod binding;
mod body;
mod cycle;
mod cycle_queue;
mod device;
mod gimbal;
mod grant;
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
    BodyDynamics, CommitPoweredHandoff, PoweredHandoffPreparation, SimulationObservationCallbacks,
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
    BodyCancelReset, BodyHandbackNotice, BodyStopRead, BodyStopTime, Device as ManagedHardware,
    ResetProgress, read_host_stop,
};
pub use stop_window::BodyStopConfirmation;

use device::Device;
use grant::GateState;
use onboard_hardware_sdk::joint::Control as JointControl;
use onboard_robot_control_sdk::{BootTime, ReleaseTarget, monotonic_ns};
use record::{Record, RecordUse};
use simulation::{DynamicsSlot, ObservationsSlot};
use std::{
    collections::BTreeMap,
    io,
    num::NonZeroUsize,
    path::Path,
    sync::{Arc, Mutex},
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
    body_cancel_reset: Option<BodyCancelReset<B::Revocation>>,
    body_dynamics: DynamicsSlot<B>,
    simulation_observations: ObservationsSlot,
    revoke: B::Revocation,
    policy_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    gate: Mutex<GateState>,
    releasing: Mutex<std::collections::BTreeMap<(String, u64), ReleaseTarget>>,
    next_connection: std::sync::atomic::AtomicU64,
}

/// Optional projections and simulation dynamics supplied when opening a managed Body.
pub struct BodyOptions<B: Device> {
    pub handback: Option<Arc<BodyHandbackNotice>>,
    pub cancel_reset: Option<BodyCancelReset<B::Revocation>>,
    pub(crate) dynamics: DynamicsSlot<B>,
    pub body_observations: bool,
}

impl<B: Device> Default for BodyOptions<B> {
    fn default() -> Self {
        Self {
            handback: None,
            cancel_reset: None,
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

    pub fn with_cancel_reset(mut self, reset: BodyCancelReset<B::Revocation>) -> Self {
        self.cancel_reset = Some(reset);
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
    body_cancel_reset: Option<BodyCancelReset<B::Revocation>>,
    body_dynamics: DynamicsSlot<B>,
    body_observations: Option<observation::BodySource>,
    gimbal_attitude: Option<gimbal::GimbalAttitudeSource>,
}

struct CoreLedger {
    feed: Arc<observation::Feed>,
    record: Record,
    gate: GateState,
}

/// Identity, encoder domain and freshness of a Body with no command authority.
pub struct BodyObservationBinding {
    pub identity: String,
    pub joints: BTreeMap<String, JointRange>,
    pub max_feedback_age: Duration,
    pub max_sample_span: Duration,
    pub readers: NonZeroUsize,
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
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?
            .trim()
            .to_owned();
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
                body_cancel_reset: None,
                body_dynamics: DynamicsSlot::none(),
                body_observations: None,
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
        if options.handback.is_some() && options.cancel_reset.is_some() {
            return Err(invalid(
                "Body cancellation requires a single device completion path",
            ));
        }
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?
            .trim()
            .to_owned();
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
                cancel_resets: projections.body_cancel_reset.is_some(),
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
            anchor: (Instant::now(), monotonic_ns()),
            record: ledger.record,
            feed: ledger.feed,
            body_observations: projections.body_observations,
            gimbal_attitude: projections.gimbal_attitude,
            ordinary: Mutex::new(ordinary),
            stop_read: projections.stop_read,
            body_handback: projections.body_handback,
            body_cancel_reset: projections.body_cancel_reset,
            body_dynamics: projections.body_dynamics,
            simulation_observations,
            policy_workers: Mutex::new(Vec::new()),
            workers: Mutex::default(),
            revoke,
            gate: Mutex::new(ledger.gate),
            releasing: Mutex::default(),
            next_connection: 0.into(),
        })
    }

    fn spawn_worker(&self, work: impl FnOnce() + Send + 'static) -> Thread {
        let mut workers = self.workers.lock().unwrap();
        workers.retain(|worker| !worker.is_finished());
        let worker = thread::spawn(work);
        let handle = worker.thread().clone();
        workers.push(worker);
        handle
    }

    /// Join the binding's background work after draining and closing its sessions.
    pub fn join_workers(&self) -> io::Result<()> {
        {
            let gate = self.gate.lock().unwrap();
            if !gate.shutdown_complete() {
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        let workers = std::mem::take(&mut *self.workers.lock().unwrap());
        let policy = std::mem::take(&mut *self.policy_workers.lock().unwrap());
        for worker in &workers {
            worker.thread().unpark();
        }
        let mut result = Ok(());
        for worker in workers.into_iter().chain(policy) {
            if worker.join().is_err() {
                result = Err(io::Error::other("control background worker panicked"));
            }
        }
        result
    }

    fn deadline(&self, until: &BootTime) -> io::Result<Instant> {
        let anchor = Instant::now();
        if until.boot != self.boot {
            return Err(invalid("deadline belongs to another boot"));
        }
        let ns = until
            .ns
            .checked_sub(monotonic_ns())
            .filter(|ns| *ns > 0)
            .ok_or_else(|| invalid("deadline expired"))?;
        anchor
            .checked_add(Duration::from_nanos(ns))
            .ok_or_else(|| invalid("deadline out of range"))
    }

    fn instant_at(&self, timestamp: u64) -> Option<Instant> {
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
