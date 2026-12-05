// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod config;
mod endpoint;
mod fleet_policy;

use config::{Config, FleetDevice, FleetModeInput, SkillDispatch};
use endpoint::{Endpoint, Listeners};
pub use fleet_policy::{
    BodyFeedback, BodyObservationLimits, FleetPolicy, JointPositionCondition, LocomotionReference,
    MissingCandidate, PlaybackJoint, PolicyEvaluation, PrefixEvidence, WalkAcceleration,
};
use onboard_hardware_sdk::{gimbal, joint::FleetControl};
use onboard_robot_control_core::{Core, GimbalDevice, ManagedHardware, ObservationPermit};
pub use onboard_robot_control_core::{
    FleetCancelReset, FleetDynamics, FleetHandbackNotice, FleetStopConfirmation, FleetStopRead,
    FleetStopTime, GimbalBody, JointRange, ReferenceKind, ResetProgress, SimulationObservations,
    read_host_stop,
};
use onboard_robot_control_sdk::{Client, ManagedState, Management};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    mem::MaybeUninit,
    num::NonZeroU32,
    os::{
        fd::AsRawFd,
        linux::net::SocketAddrExt,
        unix::{
            ffi::OsStrExt,
            fs::OpenOptionsExt,
            net::{SocketAddr, UnixDatagram, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

pub struct FleetPolicySelection<Fleet, Policy, Setup> {
    pub binding: String,
    pub mode_index: usize,
    pub control_socket: PathBuf,
    pub fleet: Fleet,
    pub policy: Policy,
    /// Other full-Fleet tracking policies from the same profile.
    pub peers: Vec<FleetTrackingPolicy<Policy>>,
    /// The selected mode's configured tracking slot limit and period.
    pub slots: NonZeroU32,
    pub period: Duration,
    /// Timing and feedback conditions decoded for the selected mode.
    pub protection: FleetProtection,
    /// The process-wide policy inputs from the same effective profile.
    pub policy_setup: Option<Setup>,
}

/// One named tracking policy and the grid supplied by the decoded profile.
pub struct FleetTrackingPolicy<Policy> {
    pub name: String,
    pub period: Duration,
    pub slots: NonZeroU32,
    pub policy: Policy,
}

/// Portable timing and feedback conditions for the selected Fleet mode.
#[derive(Serialize)]
pub struct FleetProtection {
    valid_for: Duration,
    reclaim_after: Duration,
    max_grant: Duration,
    protection_budget: Duration,
    max_feedback_age: Duration,
    max_sample_span: Duration,
    adoption_margin: Duration,
    stopped_velocity_rad_per_s: f64,
    stop_confirmation: FleetStopConfirmation,
    synchronized_feedback: bool,
    startup_timeout: Duration,
    cycle_budget: Duration,
}

impl FleetProtection {
    /// Return the same stop window that Core uses for this profile.
    pub fn stop_confirmation(&self) -> FleetStopConfirmation {
        self.stop_confirmation
    }
}

/// Select the configured binding, local control socket and named Fleet policy.
///
/// Decode the same versioned profile as `run`. The assembly can qualify the
/// model, tracking grid, protection conditions and prepared fleet layout
/// before starting any service. The zero-based mode index refers to the
/// original profile's `control.modes` array.
pub fn fleet_policy<Input: DeserializeOwned, Policy: DeserializeOwned, Setup: DeserializeOwned>(
    profile: &[u8],
    mode: &str,
) -> io::Result<FleetPolicySelection<Input, Policy, Setup>> {
    Config::<Input, FleetModeInput<Policy>, FleetDevice<Setup>>::decode(profile)?.fleet_policy(mode)
}

/// Run the control service or its management client for the assembled fleet.
/// The assembly validates endpoint paths before the instance lock and prepares
/// the fleet configuration and joint ranges in fleet result order before opening it.
/// The same stop window is available to fleet preparation for configuration checks
/// that depend on the assembly's physical sampling source.
/// The assembly classifies the reference family and shared setup consumption
/// of each typed policy without preparing it. The setup callback builds one preparer for the configured
/// tracking modes in this process.
pub fn run<Input, Prepared, Backend, Policy, Setup, PreparePolicy>(
    validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
    prepare_fleet: impl FnOnce(
        Input,
        FleetStopConfirmation,
    ) -> io::Result<(Prepared, Vec<(String, JointRange)>)>,
    open_fleet: impl FnOnce(Prepared, Instant) -> io::Result<(Backend, FleetStopRead<Backend>)>,
    classify_policy: impl Fn(&Policy) -> (ReferenceKind, bool),
    prepare_policies: impl FnOnce(
        Option<Setup>,
        Instant,
        &[FleetTrackingPolicy<&Policy>],
    ) -> io::Result<PreparePolicy>,
) -> io::Result<()>
where
    Input: DeserializeOwned,
    Policy: DeserializeOwned,
    Setup: DeserializeOwned,
    PreparePolicy: FnMut(&str, Policy) -> io::Result<FleetPolicy>,
    Backend: FleetControl + Send + 'static,
{
    RuntimeHost::command_line().run_fleet(
        validate_endpoints,
        prepare_fleet,
        open_fleet,
        classify_policy,
        prepare_policies,
    )
}

/// Run one physically independent G474 binding through the same managed
/// lifecycle. The assembly verifies USB identity without acquiring the writer.
pub fn run_gimbal<Input, Backend>(
    validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
    prepare: impl FnOnce(Input) -> io::Result<Backend>,
) -> io::Result<()>
where
    Input: DeserializeOwned,
    Backend: gimbal::Control + Send + 'static,
    Backend::Fence: 'static,
{
    RuntimeHost::command_line().run_gimbal(validate_endpoints, |input, _| prepare(input))
}

/// Run the existing G474 binding with optional samples from the installed attitude source.
pub fn run_gimbal_with_body<Input, Backend>(
    validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
    qualify_hardware: impl FnOnce(&Input) -> io::Result<()>,
    qualify_report_age: impl Fn(&Input, Duration) -> io::Result<()>,
    prepare: impl FnOnce(Input, Instant) -> io::Result<(Backend, Option<GimbalBody<Backend>>)>,
) -> io::Result<()>
where
    Input: DeserializeOwned,
    Backend: gimbal::Control + Send + 'static,
    Backend::Fence: 'static,
{
    RuntimeHost::command_line().run_gimbal_with_body(
        validate_endpoints,
        qualify_hardware,
        qualify_report_age,
        prepare,
    )
}

/// One managed runtime invocation within an assembly host.
pub struct RuntimeHost<'a> {
    launch: Launch<'a>,
    fleet_handback: Option<Arc<FleetHandbackNotice>>,
}

/// A persistent shutdown notification shared by the bindings of one host.
#[derive(Default)]
pub struct RuntimeShutdown {
    requested: Mutex<bool>,
    changed: Condvar,
}

impl RuntimeShutdown {
    /// Wake all bindings and prevent later bindings from publishing listeners.
    pub fn request(&self) {
        *self.requested.lock().unwrap() = true;
        self.changed.notify_all();
    }

    fn requested(&self) -> bool {
        *self.requested.lock().unwrap()
    }

    fn start(&self, listeners: &Listeners) -> bool {
        let requested = self.requested.lock().unwrap();
        if *requested {
            return false;
        }
        listeners.start();
        true
    }

    fn wait(&self) {
        drop(
            self.changed
                .wait_while(self.requested.lock().unwrap(), |requested| !*requested)
                .unwrap(),
        );
    }

    fn wait_for_request(&self, duration: Duration) -> bool {
        let (requested, _) = self
            .changed
            .wait_timeout_while(self.requested.lock().unwrap(), duration, |requested| {
                !*requested
            })
            .unwrap();
        *requested
    }
}

impl<'a> RuntimeHost<'a> {
    /// Use the normal command-line entry point for a managed device binding.
    pub fn command_line() -> Self {
        Self {
            launch: Launch::CommandLine,
            fleet_handback: None,
        }
    }

    /// Share a newly allocated handback notice with the assembled Fleet backend.
    pub fn with_fleet_handback(mut self, notice: Arc<FleetHandbackNotice>) -> Self {
        self.fleet_handback = Some(notice);
        self
    }

    /// Use the specified profile and the host's shutdown notification.
    /// Each binding must have distinct sockets, lock, and ledger. The host
    /// must wake every binding on shutdown and if a peer fails to start.
    /// Each binding drains its own device effects before returning.
    pub fn embedded(profile: &'a Path, shutdown: &'a RuntimeShutdown) -> Self {
        Self {
            launch: Launch::Embedded { profile, shutdown },
            fleet_handback: None,
        }
    }

    /// Run a managed Fleet binding with the normal assembly callbacks.
    pub fn run_fleet<Input, Prepared, Backend, Policy, Setup, PreparePolicy>(
        self,
        validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
        prepare_fleet: impl FnOnce(
            Input,
            FleetStopConfirmation,
        ) -> io::Result<(Prepared, Vec<(String, JointRange)>)>,
        open_fleet: impl FnOnce(Prepared, Instant) -> io::Result<(Backend, FleetStopRead<Backend>)>,
        classify_policy: impl Fn(&Policy) -> (ReferenceKind, bool),
        prepare_policies: impl FnOnce(
            Option<Setup>,
            Instant,
            &[FleetTrackingPolicy<&Policy>],
        ) -> io::Result<PreparePolicy>,
    ) -> io::Result<()>
    where
        Input: DeserializeOwned,
        Policy: DeserializeOwned,
        Setup: DeserializeOwned,
        PreparePolicy: FnMut(&str, Policy) -> io::Result<FleetPolicy>,
        Backend: FleetControl + Send + 'static,
    {
        self.run_fleet_with_cancel_reset(
            validate_endpoints,
            prepare_fleet,
            open_fleet,
            classify_policy,
            prepare_policies,
            None,
        )
    }

    /// Run a Fleet whose simulation can verify a reset on explicit cancellation.
    pub fn run_fleet_with_cancel_reset<Input, Prepared, Backend, Policy, Setup, PreparePolicy>(
        self,
        validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
        prepare_fleet: impl FnOnce(
            Input,
            FleetStopConfirmation,
        ) -> io::Result<(Prepared, Vec<(String, JointRange)>)>,
        open_fleet: impl FnOnce(Prepared, Instant) -> io::Result<(Backend, FleetStopRead<Backend>)>,
        classify_policy: impl Fn(&Policy) -> (ReferenceKind, bool),
        prepare_policies: impl FnOnce(
            Option<Setup>,
            Instant,
            &[FleetTrackingPolicy<&Policy>],
        ) -> io::Result<PreparePolicy>,
        cancel_reset: Option<FleetCancelReset<Backend::Revocation>>,
    ) -> io::Result<()>
    where
        Input: DeserializeOwned,
        Policy: DeserializeOwned,
        Setup: DeserializeOwned,
        PreparePolicy: FnMut(&str, Policy) -> io::Result<FleetPolicy>,
        Backend: FleetControl + Send + 'static,
    {
        self.run_fleet_with_mode_configuration(
            validate_endpoints,
            |input, stop, _| prepare_fleet(input, stop),
            open_fleet,
            classify_policy,
            prepare_policies,
            (cancel_reset, None),
        )
    }

    /// Run a Fleet whose hardware configuration depends on its named tracking policies.
    pub fn run_fleet_with_mode_configuration<
        Input,
        Prepared,
        Backend,
        Policy,
        Setup,
        PreparePolicy,
    >(
        self,
        validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
        prepare_fleet: impl FnOnce(
            Input,
            FleetStopConfirmation,
            &[FleetTrackingPolicy<&Policy>],
        ) -> io::Result<(Prepared, Vec<(String, JointRange)>)>,
        open_fleet: impl FnOnce(Prepared, Instant) -> io::Result<(Backend, FleetStopRead<Backend>)>,
        classify_policy: impl Fn(&Policy) -> (ReferenceKind, bool),
        prepare_policies: impl FnOnce(
            Option<Setup>,
            Instant,
            &[FleetTrackingPolicy<&Policy>],
        ) -> io::Result<PreparePolicy>,
        hooks: (
            Option<FleetCancelReset<Backend::Revocation>>,
            Option<FleetDynamics<Backend>>,
        ),
    ) -> io::Result<()>
    where
        Input: DeserializeOwned,
        Policy: DeserializeOwned,
        Setup: DeserializeOwned,
        PreparePolicy: FnMut(&str, Policy) -> io::Result<FleetPolicy>,
        Backend: FleetControl + Send + 'static,
    {
        let Self {
            launch,
            fleet_handback,
        } = self;
        let can_settle_cancel = fleet_handback.is_some() || hooks.0.is_some();
        run_device(
            launch,
            validate_endpoints,
            |input, control, dispatch, body_observations| {
                let stop = control.stop_confirmation();
                if stop.cancel_settlement_max_wait.is_some() && !can_settle_cancel {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "explicit Cancel settlement requires Fleet handback",
                    ));
                }
                let (fleet, joints) = prepare_fleet(input, stop, &control.tracking_policies())?;
                Ok((
                    fleet,
                    control.qualify_fleet(joints, classify_policy, dispatch, body_observations)?,
                    body_observations,
                ))
            },
            move |(fleet, control, body_observations), ledger, startup| {
                let binding = control.bind(|setup, modes| {
                    check_startup(startup)?;
                    let mut prepare = prepare_policies(setup, startup, modes)?;
                    Ok(move |name: &str, policy| {
                        check_startup(startup)?;
                        prepare(name, policy).map(|policy| policy.0)
                    })
                })?;
                let open = || {
                    check_startup(startup)?;
                    open_fleet(fleet, startup)
                };
                Core::open_managed_fleet_with_dynamics(
                    binding,
                    ledger,
                    open,
                    fleet_handback,
                    hooks,
                    body_observations,
                )
            },
        )
    }

    /// Run a managed gimbal binding with the configured absolute startup deadline.
    pub fn run_gimbal<Input, Backend>(
        self,
        validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
        prepare: impl FnOnce(Input, Instant) -> io::Result<Backend>,
    ) -> io::Result<()>
    where
        Input: DeserializeOwned,
        Backend: gimbal::Control + Send + 'static,
        Backend::Fence: 'static,
    {
        self.run_gimbal_with_body(
            validate_endpoints,
            |_| Ok(()),
            |_, _| {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "gimbal body joints require a configured attitude source",
                ))
            },
            |input, startup| Ok((prepare(input, startup)?, None)),
        )
    }

    fn run_gimbal_with_body<Input, Backend>(
        self,
        validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
        qualify_hardware: impl FnOnce(&Input) -> io::Result<()>,
        qualify_report_age: impl Fn(&Input, Duration) -> io::Result<()>,
        prepare: impl FnOnce(Input, Instant) -> io::Result<(Backend, Option<GimbalBody<Backend>>)>,
    ) -> io::Result<()>
    where
        Input: DeserializeOwned,
        Backend: gimbal::Control + Send + 'static,
        Backend::Fence: 'static,
    {
        run_device(
            self.launch,
            validate_endpoints,
            |input,
             control: config::Control<config::GimbalModeInput, config::GimbalResource>,
             dispatch,
             body_observations| {
                if body_observations {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "body observation requires a Fleet binding",
                    ));
                }
                qualify_hardware(&input)?;
                let control =
                    control.qualify_gimbal(dispatch, |age| qualify_report_age(&input, age))?;
                Ok((input, control))
            },
            move |(input, control), ledger, startup| {
                let binding = control.bind();
                Core::<GimbalDevice<Backend>>::open_gimbal_with_body(binding, ledger, || {
                    check_startup(startup)?;
                    prepare(input, startup)
                })
            },
        )
    }
}

enum Launch<'a> {
    CommandLine,
    Embedded {
        profile: &'a Path,
        shutdown: &'a RuntimeShutdown,
    },
}

enum Supervision<'a> {
    Process(Option<&'a OsStr>),
    Embedded(&'a RuntimeShutdown),
}

impl Supervision<'_> {
    fn notify_socket(&self) -> Option<&OsStr> {
        match self {
            Self::Process(socket) => *socket,
            Self::Embedded(_) => None,
        }
    }
}

fn run_device<Input, Mode, Device, Qualified, Backend>(
    launch: Launch<'_>,
    validate_endpoints: impl FnOnce(&Input, &BTreeSet<PathBuf>) -> io::Result<()>,
    qualify: impl FnOnce(
        Input,
        config::Control<Mode, Device>,
        &[SkillDispatch],
        bool,
    ) -> io::Result<Qualified>,
    open: impl FnOnce(Qualified, &Path, Instant) -> io::Result<Arc<Core<Backend>>>,
) -> io::Result<()>
where
    Input: DeserializeOwned,
    Mode: DeserializeOwned,
    Device: DeserializeOwned,
    Backend: ManagedHardware,
{
    let args;
    let notify_socket;
    let (action, profile, rest, supervision) = match launch {
        Launch::CommandLine => {
            args = env::args_os().skip(1).collect::<Vec<_>>();
            if args == ["--version"] {
                println!("onboard-robot-control-runtime 1");
                return Ok(());
            }
            let [action, option, profile, rest @ ..] = args.as_slice() else {
                return Err(usage());
            };
            if option != "--config" {
                return Err(usage());
            }
            notify_socket = env::var_os("NOTIFY_SOCKET");
            (
                action.to_str(),
                Path::new(profile),
                rest,
                Supervision::Process(notify_socket.as_deref()),
            )
        }
        Launch::Embedded { profile, shutdown } => (
            Some("serve"),
            profile,
            &[][..],
            Supervision::Embedded(shutdown),
        ),
    };
    let bytes = fs::read(profile)?;
    let mut config: Config<Input, Mode, Device> = Config::decode(&bytes)?;
    let body_observations = config
        .sockets
        .observations
        .iter()
        .any(|row| row.body_feedback);
    let profile_sha256 = || format!("{:x}", Sha256::digest(&bytes));
    let request = match (action, rest) {
        (Some("serve"), _) => {
            let settlement_only = match rest {
                [] => false,
                [flag] if flag == "--settlement-only" => true,
                _ => return Err(usage()),
            };
            let startup = Instant::now()
                .checked_add(config.startup_budget)
                .ok_or_else(|| io::Error::other("startup budget exceeds the monotonic clock"))?;
            config.validate_profile()?;
            let paths = config.validate_host_paths(supervision.notify_socket().is_some())?;
            validate_endpoints(&config.hardware, &paths)?;
            return serve(
                config,
                &profile_sha256(),
                startup,
                supervision,
                settlement_only,
                |input, control| qualify(input, control, &[], body_observations),
                open,
            );
        }
        (Some("check-config"), _) => {
            let mut dispatch: Vec<SkillDispatch> = match rest {
                [] => Vec::new(),
                [flag] if flag == "--skill-dispatch-stdin" => {
                    serde_json::from_reader(io::stdin().lock())?
                }
                _ => return Err(usage()),
            };
            config.validate_profile()?;
            dispatch.retain(|request| request.socket_path == config.sockets.skill);
            qualify(
                config.hardware,
                config.control,
                &dispatch,
                body_observations,
            )?;
            println!(
                "{}",
                json!({
                    "config_sha256": profile_sha256(),
                    "control_skill_endpoint_requirements": [],
                    "control_skill_endpoint_offers": [{
                        "socket_path": config.sockets.skill,
                        "connections": config.max_connections_per_endpoint,
                    }],
                })
            );
            return Ok(());
        }
        (Some("status"), []) => Management::Status,
        (Some("drain"), []) => Management::Drain,
        (Some("revoke-observation"), [endpoint]) => Management::RevokeObservation {
            endpoint: PathBuf::from(endpoint),
        },
        _ => return Err(usage()),
    };
    if !config.sockets.management.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "management socket must be absolute",
        ));
    }
    let socket = UnixStream::connect(&config.sockets.management)?;
    socket.set_read_timeout(Some(config.local_io_budget))?;
    socket.set_write_timeout(Some(config.local_io_budget))?;
    let draining = matches!(request, Management::Drain);
    let report = Client::from(socket).manage(request)?;
    println!("{}", serde_json::to_string(&report)?);
    if draining && report.state != ManagedState::Drained {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "control handoff has not been confirmed",
        ));
    }
    Ok(())
}

fn usage() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "usage: onboard-robot-control-runtime serve --config PATH [--settlement-only] | status|drain --config PATH | check-config --config PATH [--skill-dispatch-stdin] | revoke-observation --config PATH SOCKET",
    )
}

fn check_startup(end: Instant) -> io::Result<()> {
    if Instant::now() >= end {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "control startup deadline expired",
        ));
    }
    Ok(())
}

fn wait_for_readiness(
    core: &Core<impl ManagedHardware>,
    end: Instant,
    supervision: &Supervision<'_>,
    signals: Option<&libc::sigset_t>,
    require_body: bool,
) -> io::Result<bool> {
    let wait_for_stop = |duration| match (supervision, signals) {
        (Supervision::Embedded(shutdown), _) => Ok(shutdown.wait_for_request(duration)),
        (Supervision::Process(_), Some(signals)) => poll_stop_signal(signals, duration),
        (Supervision::Process(_), None) => unreachable!("process stop signals were initialized"),
    };
    if wait_for_stop(Duration::ZERO)? {
        return Ok(false);
    }
    loop {
        if !require_body || core.body_feedback_available() != Some(false) {
            if wait_for_stop(Duration::ZERO)? {
                return Ok(false);
            }
            check_startup(end)?;
            return Ok(true);
        }
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "body feedback unavailable at the control startup deadline",
            ));
        }
        if wait_for_stop(remaining.min(Duration::from_millis(10)))? {
            return Ok(false);
        }
    }
}

fn serve<Input, Backend, Mode, Device, Qualified>(
    config: Config<Input, Mode, Device>,
    profile_sha256: &str,
    startup: Instant,
    supervision: Supervision<'_>,
    settlement_only: bool,
    qualify: impl FnOnce(Input, config::Control<Mode, Device>) -> io::Result<Qualified>,
    open: impl FnOnce(Qualified, &Path, Instant) -> io::Result<Arc<Core<Backend>>>,
) -> io::Result<()>
where
    Backend: ManagedHardware,
{
    let qualified = qualify(config.hardware, config.control)?;
    check_startup(startup)?;
    let signals = match supervision {
        Supervision::Process(_) => Some(stop_signals()?),
        Supervision::Embedded(_) => None,
    };
    let _endpoint_lock = lock_paths(&config.sockets.lock)?;
    check_startup(startup)?;
    let core = open(qualified, &config.ledger, startup)?;
    let identity = core.observation_binding();
    let state = core.managed_state();
    let startup_deadline = (state == ManagedState::Standby).then_some(startup);
    if startup_deadline.is_some() {
        core.verify_standby(startup)?;
    }
    let state = if settlement_only {
        core.close_admission();
        core.managed_state()
    } else {
        state
    };

    let control = Endpoint::bind(config.sockets.control)?;
    let skill = Endpoint::bind(config.sockets.skill)?;
    let management = Endpoint::bind(config.sockets.management)?;
    let observers = config
        .sockets
        .observations
        .into_iter()
        .map(|permit| Ok((Endpoint::bind(permit.path.clone())?, permit)))
        .collect::<io::Result<Vec<_>>>()?;

    let max_connections = config.max_connections_per_endpoint.get();
    let io_budget = config.local_io_budget;
    let supervisor_uid = config.supervisor_uid;
    let mut drained = false;
    let served = thread::scope(|scope| {
        let listeners = Listeners::new()?;
        let direct_core = Arc::clone(&core);
        listeners.accept(scope, &control, max_connections, move |peer| {
            direct_core.serve(peer, None)
        })?;
        let skill_core = Arc::clone(&core);
        listeners.accept(scope, &skill, max_connections, move |peer| {
            skill_core.serve_execution(peer, io_budget)
        })?;
        let mut observation_permits = BTreeMap::new();
        for (endpoint, permit) in &observers {
            let observation_core = Arc::clone(&core);
            let permit = Arc::new(ObservationPermit {
                uid: permit.uid,
                binding: identity.to_owned(),
                feedback: permit.feedback,
                receipts: permit.receipts,
                body_feedback: permit.body_feedback,
                active: Mutex::new(true),
                capacity: permit.capacity,
                check_period: permit.check_period,
            });
            observation_permits.insert(endpoint.path.clone(), Arc::clone(&permit));
            listeners.accept(scope, endpoint, max_connections, move |peer| {
                observation_core.serve_observations(peer, &permit)
            })?;
        }
        let observation_permits = Arc::new(observation_permits);
        let management_permits = Arc::clone(&observation_permits);
        let supervisor_core = Arc::clone(&core);
        listeners.accept(scope, &management, max_connections, move |peer| {
            peer.set_read_timeout(Some(io_budget))?;
            peer.set_write_timeout(Some(io_budget))?;
            supervisor_core.serve_management(peer, supervisor_uid, |endpoint| {
                let endpoint = fs::canonicalize(endpoint)?;
                let permit = management_permits
                    .get(&endpoint)
                    .ok_or(io::ErrorKind::NotFound)?;
                supervisor_core.revoke_observation(permit);
                Ok(())
            })
        })?;

        let serving = (|| {
            let check_readiness = || match startup_deadline {
                Some(end) => {
                    wait_for_readiness(&core, end, &supervision, signals.as_ref(), !settlement_only)
                }
                None => Ok(true),
            };
            if !check_readiness()? {
                return Ok(());
            }
            if startup_deadline.is_none()
                && let Supervision::Embedded(shutdown) = &supervision
                && shutdown.requested()
            {
                core.close_admission();
            }
            core.publish_simulation_observations();
            let ready = writeln!(
                io::stdout().lock(),
                "{}",
                json!({"binding": identity, "configuration_sha256": profile_sha256, "state": state})
            )
            .and_then(|()| {
                notify(
                    supervision.notify_socket(),
                    &format!("READY=1\nSTATUS={state:?}; configuration {profile_sha256}"),
                    // The startup report may block. Check again before the datagram or
                    // before unsupervised and embedded bindings start their listeners.
                    check_readiness,
                )
            });
            match ready {
                Ok(true) => {}
                Ok(false) => return Ok(()),
                Err(error) => {
                    if startup_deadline.is_some() {
                        return Err(error);
                    }
                    eprintln!("Supervisor readiness failed during recovery: {error}");
                    if let Err(error) = core.drain() {
                        eprintln!("Control recovery: {error}");
                    }
                }
            }
            match (&supervision, signals) {
                (Supervision::Process(_), Some(signals)) => {
                    // Process readiness still commits before listener publication.
                    listeners.start();
                    wait_for_signal(&signals)
                }
                (Supervision::Embedded(shutdown), _) => {
                    if !shutdown.start(&listeners) {
                        core.close_admission();
                        if startup_deadline.is_none() {
                            // Preserve authorized recovery of an already occupied ledger.
                            listeners.start();
                        }
                    }
                    shutdown.wait();
                    Ok(())
                }
                (Supervision::Process(_), None) => {
                    unreachable!("process stop signals were initialized")
                }
            }
        })();
        loop {
            match core.drain() {
                Ok(ManagedState::Drained) => {
                    drained = true;
                    break;
                }
                Ok(_) => {}
                Err(error) => eprintln!("control drain: {error}"),
            }
            thread::sleep(config.shutdown_check_period);
        }
        core.revoke_simulation_observations();
        for permit in observation_permits.values() {
            core.revoke_observation(permit);
        }
        serving
    });
    let workers = if drained { core.join_workers() } else { Ok(()) };
    served.and(workers)?;
    notify(
        supervision.notify_socket(),
        "STOPPING=1\nSTATUS=Control effects settled",
        || Ok(true),
    )?;
    Ok(())
}

fn poll_stop_signal(signals: &libc::sigset_t, duration: Duration) -> io::Result<bool> {
    // Readiness waits at most one short polling interval for the original stop signals.
    let timeout = libc::timespec {
        tv_sec: 0,
        tv_nsec: duration.subsec_nanos().into(),
    };
    // SAFETY: Both inputs remain valid and no signal information is requested.
    if unsafe { libc::sigtimedwait(signals, std::ptr::null_mut(), &timeout) } >= 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    match error.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted => Ok(false),
        _ => Err(error),
    }
}

fn wait_for_signal(signals: &libc::sigset_t) -> io::Result<()> {
    let mut signal = 0;
    // SAFETY: The initialized mask is shared only as input and signal is writable.
    let result = unsafe { libc::sigwait(signals, &mut signal) };
    if result != 0 {
        return Err(io::Error::from_raw_os_error(result));
    }
    Ok(())
}

fn stop_signals() -> io::Result<libc::sigset_t> {
    let mut mask = MaybeUninit::<libc::sigset_t>::uninit();
    // SAFETY: sigemptyset initializes owned storage before sigaddset or pthread_sigmask.
    let mask = unsafe {
        libc::sigemptyset(mask.as_mut_ptr());
        let mut mask = mask.assume_init();
        libc::sigaddset(&mut mask, libc::SIGTERM);
        libc::sigaddset(&mut mask, libc::SIGINT);
        let result = libc::pthread_sigmask(libc::SIG_BLOCK, &mask, std::ptr::null_mut());
        if result != 0 {
            return Err(io::Error::from_raw_os_error(result));
        }
        mask
    };
    Ok(mask)
}

fn notify(
    socket: Option<&OsStr>,
    message: &str,
    before_send: impl FnOnce() -> io::Result<bool>,
) -> io::Result<bool> {
    let Some(socket) = socket else {
        return before_send();
    };
    let address = if let Some(name) = socket.as_bytes().strip_prefix(b"@") {
        SocketAddr::from_abstract_name(name)?
    } else {
        SocketAddr::from_pathname(socket)?
    };
    let socket = UnixDatagram::unbound()?;
    socket.set_nonblocking(true)?;
    if !before_send()? {
        return Ok(false);
    }
    socket.send_to_addr(message.as_bytes(), &address)?;
    Ok(true)
}

fn lock_paths(path: &Path) -> io::Result<File> {
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    if !lock.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "endpoint lease is not a file",
        ));
    }
    // SAFETY: The descriptor remains held for the entire endpoint lifetime.
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(lock)
}
