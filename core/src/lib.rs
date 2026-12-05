// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Reference control service. Composition injects a validated fleet, run binding and record path.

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
mod stop_window;
mod teaching_capture;
mod tracking;
use binding::{BoundJoint, SessionSource, invalid};
pub use binding::{
    DeviceBinding, FleetBinding, FleetMode, FleetScope, GimbalBodyMode, GimbalMode,
    JointPositionCondition, JointRange, MissingCandidate, Mode, ModeScope, PlaybackJoint,
    PolicyMode, PrefixEvidence, ReferenceInput, ReferenceKind, RunBinding, RunConfig, Source,
    SourceRole, TrackingMode,
};
pub use body::{BodyFeedback, TransitionInput, WalkAcceleration, WalkInput};
pub use device::{
    Device as ManagedHardware, FleetCancelReset, FleetHandbackNotice, FleetStopRead, FleetStopTime,
    ResetProgress, read_host_stop,
};
pub use stop_window::FleetStopConfirmation;

use device::Device;
use grant::GateState;
use onboard_hardware_sdk::{Transaction, joint::FleetControl};
use onboard_robot_control_sdk::{
    ActuationPhase, Deadline, ManagementReport, ReleaseTarget, monotonic_ns,
};
use record::Record;
use std::{
    io,
    path::Path,
    sync::{Arc, Mutex, RwLock},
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
    fleet_handback: Option<Arc<FleetHandbackNotice>>,
    fleet_cancel_reset: Option<FleetCancelReset<B::Revocation>>,
    fleet_dynamics: Option<FleetDynamics<B>>,
    simulation_observations: Option<SimulationObservations>,
    revoke: B::Revocation,
    policy_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    gate: Mutex<GateState>,
    releasing: Mutex<std::collections::BTreeMap<(String, u64), ReleaseTarget>>,
    next_connection: std::sync::atomic::AtomicU64,
}

/// Simulation-only dynamics on the acquisition and original submission paths.
pub struct FleetDynamics<B> {
    pub select_mode: fn(&mut B, Option<&str>, Instant) -> io::Result<()>,
    pub prepare_actuation: fn(&mut B, Transaction, Instant, ActuationPhase) -> io::Result<()>,
    pub verify_fresh_world: fn(&B, &str) -> io::Result<Instant>,
    pub observations: fn(&B) -> SimulationObservations,
    pub refresh_standby_body: fn(&mut B) -> bool,
    pub capture_confirmation:
        Option<fn(&mut B, &onboard_hardware_sdk::joint::FleetReceipt, Deadline)>,
}

pub struct SimulationObservationCallbacks {
    pub status: Box<dyn Fn() -> io::Result<ManagementReport> + Send + Sync>,
    pub refresh_standby_body: Box<dyn Fn() -> bool + Send + Sync>,
}

pub type SimulationObservations = Arc<RwLock<Option<SimulationObservationCallbacks>>>;

struct DeviceProjections<B: Device> {
    stop_read: B::StopRead,
    fleet_handback: Option<Arc<FleetHandbackNotice>>,
    fleet_cancel_reset: Option<FleetCancelReset<B::Revocation>>,
    fleet_dynamics: Option<FleetDynamics<B>>,
    body_observations: Option<observation::BodySource>,
    gimbal_attitude: Option<gimbal::GimbalAttitudeSource>,
}

impl<B: FleetControl + Send + 'static> Core<B> {
    /// Check the run configuration before calling the assembly's fleet opener.
    /// Qualify the actual capabilities before opening the control record.
    pub fn open_with(
        binding: RunBinding,
        record_path: &Path,
        open_fleet: impl FnOnce() -> io::Result<(B, FleetStopRead<B>)>,
    ) -> io::Result<Arc<Self>> {
        Self::open_managed_fleet(binding, record_path, open_fleet, None, false)
    }

    /// Open a fleet and publish its committed handbacks to the assembly.
    /// Supply a new notice for this service instance.
    pub fn open_with_handback(
        binding: RunBinding,
        record_path: &Path,
        open_fleet: impl FnOnce() -> io::Result<(B, FleetStopRead<B>)>,
        notice: Arc<FleetHandbackNotice>,
    ) -> io::Result<Arc<Self>> {
        Self::open_managed_fleet(binding, record_path, open_fleet, Some(notice), false)
    }

    /// Open the managed Fleet with its requested observation and handback projections.
    pub fn open_managed_fleet(
        binding: RunBinding,
        record_path: &Path,
        open_fleet: impl FnOnce() -> io::Result<(B, FleetStopRead<B>)>,
        notice: Option<Arc<FleetHandbackNotice>>,
        body_observations: bool,
    ) -> io::Result<Arc<Self>> {
        Self::open_managed_fleet_with_cancel_reset(
            binding,
            record_path,
            open_fleet,
            notice,
            None,
            body_observations,
        )
    }

    /// Configure a verified simulation reset as the explicit cancellation operation.
    pub fn open_managed_fleet_with_cancel_reset(
        binding: RunBinding,
        record_path: &Path,
        open_fleet: impl FnOnce() -> io::Result<(B, FleetStopRead<B>)>,
        notice: Option<Arc<FleetHandbackNotice>>,
        cancel_reset: Option<FleetCancelReset<B::Revocation>>,
        body_observations: bool,
    ) -> io::Result<Arc<Self>> {
        Self::open_managed_fleet_with_dynamics(
            binding,
            record_path,
            open_fleet,
            notice,
            (cancel_reset, None),
            body_observations,
        )
    }

    /// Open a simulation Fleet with cancellation and mode selection hooks.
    pub fn open_managed_fleet_with_dynamics(
        binding: RunBinding,
        record_path: &Path,
        open_fleet: impl FnOnce() -> io::Result<(B, FleetStopRead<B>)>,
        notice: Option<Arc<FleetHandbackNotice>>,
        (cancel_reset, dynamics): (
            Option<FleetCancelReset<B::Revocation>>,
            Option<FleetDynamics<B>>,
        ),
        body_observations: bool,
    ) -> io::Result<Arc<Self>> {
        if notice.is_some() && cancel_reset.is_some() {
            return Err(invalid(
                "Fleet cancellation requires a single device completion path",
            ));
        }
        let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?
            .trim()
            .to_owned();
        binding.validate_config()?;
        let DeviceBinding::Fleet(fleet_binding) = &binding.config.device else {
            return Err(invalid("fleet host requires a joint or fleet run binding"));
        };
        let body_source = body_observations
            .then(|| observation::BodySource::bind(&binding.config.modes))
            .transpose()?;
        let (fleet, stop_read) = open_fleet()?;
        let joints = fleet_binding.bind_device(fleet.capabilities(), &binding.config.modes)?;
        let revoke = fleet.revocation();
        Self::open_device(
            binding,
            fleet,
            revoke,
            DeviceProjections {
                stop_read,
                fleet_handback: notice,
                fleet_cancel_reset: cancel_reset,
                fleet_dynamics: dynamics,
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
    /// Connect the assembled simulation's read-only observations after startup qualification.
    pub fn publish_simulation_observations(self: &Arc<Self>) {
        if let Some(observations) = &self.simulation_observations {
            let core = Arc::downgrade(self);
            let refresh_core = core.clone();
            *observations.write().unwrap() = Some(SimulationObservationCallbacks {
                status: Box::new(move || {
                    core.upgrade()
                        .map(|core| core.management_status())
                        .ok_or_else(|| io::ErrorKind::BrokenPipe.into())
                }),
                refresh_standby_body: Box::new(move || {
                    refresh_core.upgrade().is_some_and(|core| {
                        let Ok(mut fleet) = core.ordinary.try_lock() else {
                            return false;
                        };
                        // Keep the ordinary owner across the read, but never hold
                        // the gate across it. Acquisition prepares its own frame.
                        core.managed_state() == onboard_robot_control_sdk::ManagedState::Standby
                            && core
                                .fleet_dynamics
                                .as_ref()
                                .is_some_and(|hooks| (hooks.refresh_standby_body)(&mut fleet))
                    })
                }),
            });
        }
    }

    /// Wait for outstanding observation reads before dropping the host.
    pub fn revoke_simulation_observations(&self) {
        if let Some(observations) = &self.simulation_observations {
            observations.write().unwrap().take();
        }
    }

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
            projections.fleet_cancel_reset.is_some(),
        )?;
        let unresolved = record.occupied()?;
        let simulation_observations = projections
            .fleet_dynamics
            .as_ref()
            .map(|hooks| (hooks.observations)(&ordinary));
        let core = Arc::new(Self {
            binding,
            joints,
            boot,
            anchor: (Instant::now(), monotonic_ns()),
            record,
            feed,
            body_observations: projections.body_observations,
            gimbal_attitude: projections.gimbal_attitude,
            ordinary: Mutex::new(ordinary),
            stop_read: projections.stop_read,
            fleet_handback: projections.fleet_handback,
            fleet_cancel_reset: projections.fleet_cancel_reset,
            fleet_dynamics: projections.fleet_dynamics,
            simulation_observations,
            policy_workers: Mutex::new(Vec::new()),
            workers: Mutex::default(),
            revoke,
            gate: Mutex::new(GateState::new(!unresolved.is_empty())),
            releasing: Mutex::default(),
            next_connection: 0.into(),
        });
        core.reconcile(unresolved)?;
        Ok(core)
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

    fn deadline(&self, until: &Deadline) -> io::Result<Instant> {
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

    fn stamp(&self, observed_at: Instant) -> io::Result<Deadline> {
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
        Ok(Deadline {
            boot: self.boot.clone(),
            ns,
        })
    }
}
