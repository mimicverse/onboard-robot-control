// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod body_policy;
mod config;
mod endpoint;
#[cfg(not(feature = "simulation"))]
mod simulation_disabled;
#[cfg(not(feature = "simulation"))]
pub use simulation_disabled::SimulationHooks;
#[cfg(feature = "simulation")]
mod simulation_enabled;
#[cfg(feature = "simulation")]
pub use simulation_enabled::{
    BodyCancelReset, BodyDynamics, ResetProgress, SimulationHooks, SimulationObservations,
};

pub use body_policy::{
    BodyFeedback, BodyObservationLimits, BodyPolicy, JointPositionCondition, LocomotionReference,
    MissingCandidate, PlaybackJoint, PolicyEvaluation, PrefixEvidence, WalkAcceleration,
};
pub use config::QualifiedPaths;
use config::{
    BodyDevice, BodyHostControl, BodyModeInput, Config, Control, HostControl, ObserverBodyFeedback,
    SkillDispatch, StandbySampling,
};
use endpoint::{Endpoint, Listeners};
use onboard_hardware_sdk::{gimbal, joint::Control as JointControl};
pub use onboard_robot_control_core::bracket_clock_anchor;
pub use onboard_robot_control_core::{
    BodyActuation, BodyHandbackNotice, BodyStopConfirmation, BodyStopRead, BodyStopTime,
    CommitPoweredHandoff, GimbalBody, HANDOFF_MAX_STEP_RAD, HandoffObservation,
    HandoffWindowRecord, JointRange, PoweredHandoffBackend, PoweredHandoffPreparation,
    ReferenceKind, SmoothstepTrajectory, read_host_stop, run_powered_handoff,
};
use onboard_robot_control_core::{
    BodyObservationBinding, BodyOptions, Core, GimbalDevice, ManagedHardware, ObservationPermit,
    ObservedBodyFeedback,
};
use onboard_robot_control_sdk::{Client, ManagedState, Management};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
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
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

pub struct BodyPolicySelection<Body, Policy, Setup> {
    pub binding: String,
    pub mode_index: usize,
    pub control_socket: PathBuf,
    pub body: Body,
    pub policy: Policy,
    /// Other full-Body tracking policies from the same profile.
    pub peers: Vec<BodyTrackingPolicy<Policy>>,
    /// All configured control mode names (both tracking and non-tracking) in this profile.
    pub modes: Vec<String>,
    /// The selected mode's configured tracking slot limit and period.
    pub slots: NonZeroU32,
    pub period: Duration,
    /// Timing and feedback conditions decoded for the selected mode.
    pub protection: BodyProtection,
    /// The process-wide policy inputs from the same effective profile.
    pub policy_setup: Option<Setup>,
}

/// One named tracking policy and the grid supplied by the decoded profile.
pub struct BodyTrackingPolicy<Policy> {
    pub name: String,
    pub period: Duration,
    pub slots: NonZeroU32,
    pub policy: Policy,
}

/// Device-independent timing and scope of a configured tracking mode.
pub struct BodyTrackingTiming<'a> {
    /// None means the entire body. Otherwise only these resources may write.
    pub resources: Option<&'a [String]>,
    pub cycle_budget: Duration,
    pub adoption_margin: Duration,
    pub max_feedback_age: Duration,
    pub max_sample_span: Duration,
}

/// Effective budget and maximum sample span of an opted-in standby Body read.
pub struct BodyStandbyTiming {
    pub read_budget: Duration,
    pub max_sample_span: Duration,
}

/// Context passed to [`BodyAssembly::prepare_body`] according to the configured authority.
pub enum BodyPrepareContext<'a, Policy> {
    Motion {
        binding: &'a str,
        stop_confirmation: BodyStopConfirmation,
        feedback_limit_margin_rad: f64,
        modes: Vec<String>,
        policies: Vec<BodyTrackingPolicy<&'a Policy>>,
        standby: Option<BodyStandbyTiming>,
        feedback_retention_capacity: usize,
    },
    ObservationOnly {
        binding: &'a str,
        timing: BodyStandbyTiming,
    },
}

/// Prepared Body hardware together with its validated joint ranges in device order.
pub struct PreparedBody<T> {
    pub hardware: T,
    pub joints: Vec<(String, JointRange)>,
}

/// Typed policy preparer returned once per process by [`BodyAssembly::prepare_policies`].
pub type PolicyPreparer<Policy> = Box<dyn FnMut(&str, Policy) -> io::Result<BodyPolicy>>;

/// Uninhabited `BodyAssembly::BodySource` for assemblies without passive body feedback.
#[derive(Deserialize)]
pub enum NoBodySource {}

/// Hardware preparation, opening, and policy binding for a managed Body service.
pub trait BodyAssembly {
    type Input: DeserializeOwned;
    type Prepared;
    type Backend: JointControl + Send + 'static;
    type Policy: DeserializeOwned;
    type Setup: DeserializeOwned;
    type BodySource: DeserializeOwned;

    fn validate_endpoints(_input: &Self::Input, _reserved: &BTreeSet<PathBuf>) -> io::Result<()> {
        Ok(())
    }

    fn validate_paths(input: &Self::Input, paths: &QualifiedPaths) -> io::Result<()> {
        Self::validate_endpoints(input, &paths.reserved())
    }

    fn validate_body_source(
        _source: &Self::BodySource,
        _reserved: &BTreeSet<PathBuf>,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "this host does not supply observation-only body feedback",
        ))
    }

    fn open_body_source(
        &mut self,
        _source: Self::BodySource,
        _deadline: Instant,
    ) -> io::Result<BodyFeedback> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this host does not supply observation-only body feedback",
        ))
    }

    fn standby_feedback(&self) -> bool {
        false
    }

    fn qualify_tracking(
        &self,
        _input: &Self::Input,
        _mode: &str,
        _policy: &Self::Policy,
        _timing: BodyTrackingTiming<'_>,
    ) -> io::Result<()> {
        Ok(())
    }

    fn prepare_body(
        &mut self,
        input: Self::Input,
        context: BodyPrepareContext<'_, Self::Policy>,
    ) -> io::Result<PreparedBody<Self::Prepared>>;

    fn open_body(
        &mut self,
        prepared: Self::Prepared,
        deadline: Instant,
    ) -> io::Result<(Self::Backend, BodyStopRead<Self::Backend>)>;

    fn classify_policy(&self, policy: &Self::Policy) -> (ReferenceKind, bool);

    fn prepare_policies(
        &mut self,
        setup: Option<Self::Setup>,
        deadline: Instant,
        policies: &[BodyTrackingPolicy<&Self::Policy>],
    ) -> io::Result<PolicyPreparer<Self::Policy>>;

    fn body_actuation(&mut self) -> Option<Box<dyn BodyActuation<Self::Backend>>> {
        None
    }

    fn simulation_hooks(&mut self) -> SimulationHooks<Self::Backend> {
        SimulationHooks::default()
    }
}

enum QualifiedBody<Policy, Setup, BodySource> {
    Motion(Box<config::BodyConfig<Policy, Setup>>, bool),
    Observation(
        BodyObservationBinding,
        Option<ObserverBodyFeedback<BodySource>>,
    ),
}

/// Portable timing and feedback conditions for the selected Body mode.
#[derive(Serialize)]
pub struct BodyProtection {
    valid_for: Duration,
    reclaim_after: Duration,
    max_grant: Duration,
    protection_budget: Duration,
    max_feedback_age: Duration,
    max_sample_span: Duration,
    adoption_margin: Duration,
    stopped_velocity_rad_per_s: f64,
    feedback_limit_margin_rad: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_active_velocity_rad_per_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tracking_error_rad: Option<f64>,
    stop_confirmation: BodyStopConfirmation,
    synchronized_feedback: bool,
    startup_timeout: Duration,
    cycle_budget: Duration,
}

impl BodyProtection {
    /// Return the same stop window that Core uses for this profile.
    pub fn stop_confirmation(&self) -> BodyStopConfirmation {
        self.stop_confirmation
    }
}

/// Select the configured binding, local control socket and named Body policy.
///
/// Decode the same versioned profile as `run`. The assembly can qualify the
/// model, tracking grid, protection conditions and prepared body layout
/// before starting any service. The zero-based mode index refers to the
/// original profile's `control.modes` array.
pub fn body_policy<Input: DeserializeOwned, Policy: DeserializeOwned, Setup: DeserializeOwned>(
    profile: &[u8],
    mode: &str,
) -> io::Result<BodyPolicySelection<Input, Policy, Setup>> {
    Config::<Input, Control<BodyModeInput<Policy>, BodyDevice<Setup>>>::decode(profile)?
        .body_policy(mode)
}

/// Select a tracking policy after the assembly checks its device timing.
pub fn qualified_body_policy<
    Input: DeserializeOwned,
    Policy: DeserializeOwned,
    Setup: DeserializeOwned,
>(
    profile: &[u8],
    mode: &str,
    qualify: impl Fn(&Input, &str, &Policy, BodyTrackingTiming<'_>) -> io::Result<()>,
) -> io::Result<BodyPolicySelection<Input, Policy, Setup>> {
    let config =
        Config::<Input, Control<BodyModeInput<Policy>, BodyDevice<Setup>>>::decode(profile)?;
    config
        .control
        .qualify_tracking(Some(mode), |name, policy, timing| {
            qualify(&config.hardware, name, policy, timing)
        })?;
    config.body_policy(mode)
}

/// Run the existing gimbal binding with optional samples from the installed attitude source.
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
    body_handback: Option<Arc<BodyHandbackNotice>>,
    allow_shared_role_uid: bool,
}

#[derive(Default)]
struct ShutdownState {
    requested: bool,
    published: bool,
    exited: bool,
}

#[derive(Default)]
struct ShutdownInner {
    state: Mutex<ShutdownState>,
    changed: Condvar,
}

impl ShutdownInner {
    fn request(&self) {
        self.state.lock().unwrap().requested = true;
        self.changed.notify_all();
    }
}

/// A persistent shutdown notification shared by the bindings of one host.
#[derive(Default)]
pub struct RuntimeShutdown {
    inner: Arc<ShutdownInner>,
}

impl RuntimeShutdown {
    /// Wake all bindings and prevent later bindings from publishing listeners.
    pub fn request(&self) {
        self.inner.request();
    }

    fn request_callback(&self) -> Arc<dyn Fn() + Send + Sync> {
        let inner = Arc::clone(&self.inner);
        Arc::new(move || inner.request())
    }

    fn wait_until(&self, deadline: Instant, done: impl Fn(&ShutdownState) -> bool) -> bool {
        let mut state = self.inner.state.lock().unwrap();
        while !done(&state) {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            let (guard, timeout) = self.inner.changed.wait_timeout(state, remaining).unwrap();
            state = guard;
            if timeout.timed_out() {
                break;
            }
        }
        done(&state)
    }

    /// Block until an embedded binding has published its listeners, exited, or timed out.
    ///
    /// Returns `true` only when the binding published its listeners while shutdown
    /// was not yet requested.
    pub fn wait_published(&self, deadline: Instant) -> bool {
        self.wait_until(deadline, |s| s.published || s.requested || s.exited);
        let state = self.inner.state.lock().unwrap();
        state.published && !state.requested && !state.exited
    }

    /// Block until an embedded binding has exited or the deadline expires.
    pub fn wait_exited(&self, deadline: Instant) -> bool {
        self.wait_until(deadline, |s| s.exited)
    }

    fn mark_exited(&self) {
        self.inner.state.lock().unwrap().exited = true;
        self.inner.changed.notify_all();
    }

    fn requested(&self) -> bool {
        self.inner.state.lock().unwrap().requested
    }

    fn start(&self, listeners: &Listeners) -> bool {
        let mut state = self.inner.state.lock().unwrap();
        if state.requested {
            return false;
        }
        listeners.start();
        state.published = true;
        self.inner.changed.notify_all();
        true
    }

    fn wait(&self) {
        drop(
            self.inner
                .changed
                .wait_while(self.inner.state.lock().unwrap(), |state| !state.requested)
                .unwrap(),
        );
    }

    fn wait_for_request(&self, duration: Duration) -> bool {
        let (state, _) = self
            .inner
            .changed
            .wait_timeout_while(self.inner.state.lock().unwrap(), duration, |state| {
                !state.requested
            })
            .unwrap();
        state.requested
    }
}

struct EmbeddedExitGuard<'a>(&'a RuntimeShutdown);

impl Drop for EmbeddedExitGuard<'_> {
    fn drop(&mut self) {
        self.0.mark_exited();
    }
}

impl<'a> RuntimeHost<'a> {
    /// Use the normal command-line entry point for a managed device binding.
    pub fn command_line() -> Self {
        Self {
            launch: Launch::CommandLine,
            body_handback: None,
            allow_shared_role_uid: false,
        }
    }

    /// Share a newly allocated handback notice with the assembled Body backend.
    pub fn with_body_handback(mut self, notice: Arc<BodyHandbackNotice>) -> Self {
        self.body_handback = Some(notice);
        self
    }

    /// Use the specified profile and the host's shutdown notification.
    /// Each binding must have distinct sockets, lock, and ledger. The host
    /// must wake every binding on shutdown and if a peer fails to start.
    /// Each binding drains its own device effects before returning.
    pub fn embedded(profile: &'a Path, shutdown: &'a RuntimeShutdown) -> Self {
        Self {
            launch: Launch::Embedded { profile, shutdown },
            body_handback: None,
            allow_shared_role_uid: false,
        }
    }

    /// Run a managed Body binding using the supplied [`BodyAssembly`] implementation.
    pub fn run_body<A: BodyAssembly>(self, mut assembly: A) -> io::Result<()> {
        let Self {
            launch,
            body_handback,
            allow_shared_role_uid,
        } = self;
        let standby_feedback = assembly.standby_feedback();
        let hooks = assembly.simulation_hooks();
        let can_settle_cancel = body_handback.is_some() || hooks.has_cancel_reset();
        run_device(
            launch,
            A::validate_paths,
            standby_feedback,
            move |input,
                  control: BodyHostControl<A::Policy, A::Setup, A::BodySource>,
                  dispatch,
                  paths,
                  body_observations,
                  feedback_retention_capacity,
                  settlement_only,
                  standby| {
                let control = match control {
                    BodyHostControl::Motion(control) => control,
                    BodyHostControl::Observation(control) => {
                        let settings = standby
                            .filter(|_| standby_feedback && !settlement_only)
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    "observation-only Body requires a supported passive sampling schedule",
                                )
                            })?;
                        if !dispatch.is_empty() {
                            return Err(io::Error::new(
                                io::ErrorKind::PermissionDenied,
                                "observation-only Body does not accept Skill dispatch",
                            ));
                        }
                        let timing = control.timing(settings)?;
                        control.validate_body_feedback(body_observations)?;
                        if let Some(body) = &control.body_feedback {
                            A::validate_body_source(&body.source, &paths.reserved())?;
                        }
                        let prepared = assembly.prepare_body(
                            input,
                            BodyPrepareContext::ObservationOnly {
                                binding: &control.identity,
                                timing,
                            },
                        )?;
                        return Ok((
                            assembly,
                            prepared.hardware,
                            QualifiedBody::Observation(
                                BodyObservationBinding {
                                    identity: control.identity,
                                    joints: prepared.joints.into_iter().collect(),
                                    readers: control.observation_readers,
                                    max_feedback_age: control.max_feedback_age,
                                    max_sample_span: control.max_sample_span,
                                    body_feedback: None,
                                },
                                control.body_feedback,
                            ),
                        ));
                    }
                };
                let stop = control.stop_confirmation();
                if stop.cancel_settlement_max_wait.is_some() && !can_settle_cancel {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "explicit Cancel settlement requires Body handback",
                    ));
                }
                // Recovery starts with admission closed. It must still settle old grants.
                if !settlement_only {
                    control.qualify_tracking(None, |name, policy, timing| {
                        assembly.qualify_tracking(&input, name, policy, timing)
                    })?;
                }
                let standby = standby.map(|sampling| control.standby_timing(sampling));
                let context = BodyPrepareContext::Motion {
                    binding: &control.identity,
                    stop_confirmation: stop,
                    feedback_limit_margin_rad: control.feedback_limit_margin_rad(),
                    modes: control.mode_names(),
                    policies: control.tracking_policies(),
                    standby,
                    feedback_retention_capacity,
                };
                let prepared = assembly.prepare_body(input, context)?;
                let qualified = control.qualify_body(
                    prepared.joints,
                    |policy| assembly.classify_policy(policy),
                    dispatch,
                    body_observations,
                    allow_shared_role_uid,
                )?;
                Ok((
                    assembly,
                    prepared.hardware,
                    QualifiedBody::Motion(Box::new(qualified), body_observations),
                ))
            },
            move |(mut assembly, prepared, qualified), ledger, startup| {
                let (control, body_observations) = match qualified {
                    QualifiedBody::Motion(control, body_observations) => {
                        (control, body_observations)
                    }
                    QualifiedBody::Observation(mut binding, body_feedback) => {
                        if let Some(body) = body_feedback {
                            check_startup(startup)?;
                            let source =
                                assembly.open_body_source(body.source, startup)?.into_core();
                            binding.body_feedback = Some(ObservedBodyFeedback {
                                source,
                                max_age: body.max_age,
                                max_span: body.max_span,
                            });
                        }
                        return Core::open_observed_body(binding, ledger, || {
                            check_startup(startup)?;
                            assembly.open_body(prepared, startup).map(|(body, _)| body)
                        });
                    }
                };
                let binding = control.bind(|setup, modes| {
                    check_startup(startup)?;
                    let mut prepare = assembly.prepare_policies(setup, startup, modes)?;
                    Ok(move |name: &str, policy| {
                        check_startup(startup)?;
                        prepare(name, policy).map(|policy| policy.0)
                    })
                })?;
                let mut options = BodyOptions::default().with_body_observations(body_observations);
                options.handback = body_handback;
                if let Some(actuation) = assembly.body_actuation() {
                    options = options.with_actuation_boxed(actuation);
                }
                hooks.apply_to(&mut options);
                Core::open_body(
                    binding,
                    ledger,
                    || {
                        check_startup(startup)?;
                        assembly.open_body(prepared, startup)
                    },
                    options,
                )
            },
        )
    }

    pub fn run_gimbal_with_body<Input, Backend>(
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
        let allow_shared_role_uid = self.allow_shared_role_uid;
        run_device(
            self.launch,
            |input, paths| validate_endpoints(input, &paths.reserved()),
            false,
            move |input,
                  control: config::GimbalControl,
                  dispatch,
                  _,
                  body_observations,
                  _,
                  _,
                  _| {
                if body_observations {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "body observation requires a Body binding",
                    ));
                }
                qualify_hardware(&input)?;
                let control = control.qualify_gimbal(
                    dispatch,
                    |age| qualify_report_age(&input, age),
                    allow_shared_role_uid,
                )?;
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

    /// Cold-validate an embedded Gimbal profile (runtime, control, hardware,
    /// retention bounds, and service timing) without starting listeners.
    #[cfg(feature = "simulation")]
    pub fn qualify_gimbal_with_body<Input>(
        self,
        service_timing: gimbal::ServiceTiming,
        qualify_hardware: impl FnOnce(&Input) -> io::Result<()>,
        qualify_report_age: impl Fn(&Input, Duration) -> io::Result<()>,
    ) -> io::Result<QualifiedPaths>
    where
        Input: DeserializeOwned,
    {
        let Launch::Embedded { profile, .. } = self.launch else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "qualify_gimbal_with_body requires an embedded RuntimeHost",
            ));
        };
        let bytes = fs::read(profile)?;
        let config: Config<Input, config::GimbalControl> = Config::decode(&bytes)?;
        if config.standby_sampling()?.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this host does not supply standby Body feedback",
            ));
        }
        if config
            .sockets
            .observations
            .iter()
            .any(|row| row.body_feedback)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "body observation requires a Body binding",
            ));
        }
        let _ = config.max_retained_feedback_batches()?;
        let paths = config.validate_profile()?;
        qualify_hardware(&config.hardware)?;
        let qualified = config
            .control
            .qualify_gimbal(
                &[],
                |age| qualify_report_age(&config.hardware, age),
                self.allow_shared_role_uid,
            )?
            .bind();
        onboard_robot_control_core::validate_gimbal_service_timing(&qualified, service_timing)?;
        Ok(paths)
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

enum ActiveSupervision<'a> {
    Process {
        notify: Option<&'a OsStr>,
        signals: libc::sigset_t,
    },
    Embedded(&'a RuntimeShutdown),
}

impl<'a> ActiveSupervision<'a> {
    fn activate(supervision: Supervision<'a>) -> io::Result<Self> {
        match supervision {
            Supervision::Process(notify) => Ok(Self::Process {
                notify,
                signals: stop_signals()?,
            }),
            Supervision::Embedded(shutdown) => Ok(Self::Embedded(shutdown)),
        }
    }

    fn notify_socket(&self) -> Option<&OsStr> {
        match self {
            Self::Process { notify, .. } => *notify,
            Self::Embedded(_) => None,
        }
    }

    fn wait_for_stop(&self, duration: Duration) -> io::Result<bool> {
        match self {
            Self::Embedded(shutdown) => Ok(shutdown.wait_for_request(duration)),
            Self::Process { signals, .. } => poll_stop_signal(signals, duration),
        }
    }
}

#[derive(Clone, Copy)]
enum ServeMode {
    Ordinary(Option<StandbySampling>),
    SettlementOnly,
}

impl ServeMode {
    fn standby_sampling(self) -> Option<StandbySampling> {
        match self {
            Self::Ordinary(sampling) => sampling,
            Self::SettlementOnly => None,
        }
    }
}

fn run_device<Input, C, Qualified, Backend>(
    launch: Launch<'_>,
    validate_paths: impl FnOnce(&Input, &QualifiedPaths) -> io::Result<()>,
    allow_standby_feedback: bool,
    qualify: impl FnOnce(
        Input,
        C,
        &[SkillDispatch],
        &QualifiedPaths,
        bool,
        usize,
        bool,
        Option<StandbySampling>,
    ) -> io::Result<Qualified>,
    open: impl FnOnce(Qualified, &Path, Instant) -> io::Result<Arc<Core<Backend>>>,
) -> io::Result<()>
where
    Input: DeserializeOwned,
    C: HostControl + DeserializeOwned,
    Backend: ManagedHardware,
{
    let args;
    let notify_socket;
    let (action, profile, rest, supervision) = match launch {
        Launch::CommandLine => {
            args = env::args_os().skip(1).collect::<Vec<_>>();
            if args == ["--version"] {
                println!("{} {}", binary_name(), env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            if args == ["--help"] || args == ["-h"] {
                println!("{}", usage_text());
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
    let _embedded_exit = match supervision {
        Supervision::Embedded(shutdown) => Some(EmbeddedExitGuard(shutdown)),
        Supervision::Process(_) => None,
    };
    let bytes = fs::read(profile)?;
    let mut config: Config<Input, C> = Config::decode(&bytes)?;
    let standby = config.standby_sampling()?;
    if standby.is_some() && !allow_standby_feedback {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "this host does not supply standby Body feedback",
        ));
    }
    let body_observations = config
        .sockets
        .observations
        .iter()
        .any(|row| row.body_feedback);
    let feedback_retention_capacity = config.max_retained_feedback_batches()?;
    let profile_sha256 = || format!("{:x}", Sha256::digest(&bytes));
    let request = match (action, rest) {
        (Some("serve"), _) => {
            let mode = match rest {
                [] => ServeMode::Ordinary(standby),
                [flag] if flag == "--settlement-only" => ServeMode::SettlementOnly,
                _ => return Err(usage()),
            };
            let startup = Instant::now()
                .checked_add(config.startup_budget)
                .ok_or_else(|| io::Error::other("startup budget exceeds the monotonic clock"))?;
            config.validate_profile()?;
            let paths = config.validate_host_paths(supervision.notify_socket().is_some())?;
            validate_paths(&config.hardware, &paths)?;
            return serve(
                config,
                &profile_sha256(),
                startup,
                supervision,
                mode,
                |input, control| {
                    qualify(
                        input,
                        control,
                        &[],
                        &paths,
                        body_observations,
                        feedback_retention_capacity,
                        matches!(mode, ServeMode::SettlementOnly),
                        mode.standby_sampling(),
                    )
                },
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
            let paths = config.validate_profile()?;
            let observation_only = config.control.observation_only();
            validate_paths(&config.hardware, &paths)?;
            dispatch.retain(|request| request.socket_path == config.sockets.skill);
            qualify(
                config.hardware,
                config.control,
                &dispatch,
                &paths,
                body_observations,
                feedback_retention_capacity,
                false,
                standby,
            )?;
            if observation_only {
                println!(
                    "{}",
                    json!({
                        "config_sha256": profile_sha256(),
                        "body_observation_only": true,
                        "control_skill_endpoint_requirements": [],
                        "control_skill_endpoint_offers": [],
                    })
                );
                return Ok(());
            }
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
    if config.local_io_budget.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "local_io_budget must be positive",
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

fn binary_name() -> String {
    env::args_os()
        .next()
        .and_then(|arg| {
            Path::new(&arg)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| String::from("onboard-robot-control-runtime"))
}

fn usage_text() -> String {
    format!(
        "usage: {} serve --config PATH [--settlement-only] | status|drain --config PATH | check-config --config PATH [--skill-dispatch-stdin] | revoke-observation --config PATH SOCKET",
        binary_name(),
    )
}

fn usage() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, usage_text())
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
    supervision: &ActiveSupervision<'_>,
    require_body: bool,
) -> io::Result<bool> {
    if supervision.wait_for_stop(Duration::ZERO)? {
        return Ok(false);
    }
    loop {
        if !require_body || core.body_feedback_available() != Some(false) {
            if supervision.wait_for_stop(Duration::ZERO)? {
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
        if supervision.wait_for_stop(remaining.min(Duration::from_millis(10)))? {
            return Ok(false);
        }
    }
}

fn serve<Input, Backend, C, Qualified>(
    config: Config<Input, C>,
    profile_sha256: &str,
    startup: Instant,
    supervision: Supervision<'_>,
    mode: ServeMode,
    qualify: impl FnOnce(Input, C) -> io::Result<Qualified>,
    open: impl FnOnce(Qualified, &Path, Instant) -> io::Result<Arc<Core<Backend>>>,
) -> io::Result<()>
where
    Backend: ManagedHardware,
    C: HostControl,
{
    let standby_sampling = mode.standby_sampling();
    let settlement_only = matches!(mode, ServeMode::SettlementOnly);
    let observation_only = config.control.observation_only();
    // Block SIGTERM/SIGINT before qualify() or open() can spawn ONNX Runtime or
    // backend worker threads so every thread inherits the masked signal mask.
    let supervision = ActiveSupervision::activate(supervision)?;
    let qualified = qualify(config.hardware, config.control)?;
    check_startup(startup)?;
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

    let commands = (!observation_only)
        .then(|| {
            Ok::<_, io::Error>((
                Endpoint::bind(config.sockets.control)?,
                Endpoint::bind(config.sockets.skill)?,
            ))
        })
        .transpose()?;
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
    let mut shutdown_deadline = None;
    let mut sampler = standby_sampling.map(|settings| StandbySampler::spawn(&core, settings));
    let on_listener_fatal: Arc<dyn Fn() + Send + Sync> = match &supervision {
        ActiveSupervision::Embedded(shutdown) => shutdown.request_callback(),
        ActiveSupervision::Process { .. } => Arc::new(|| {
            // SAFETY: stop_signals() masked SIGTERM so sigwait on the main thread
            // wakes cleanly and runs the full shutdown drain.
            unsafe {
                let _ = libc::kill(libc::getpid(), libc::SIGTERM);
            }
        }),
    };
    let served = thread::scope(|scope| {
        let listeners = Listeners::new(on_listener_fatal)?;
        if let Some((control, skill)) = &commands {
            let direct_core = Arc::clone(&core);
            listeners.accept(scope, control, max_connections, move |peer| {
                direct_core.serve(peer, None)
            })?;
            let skill_core = Arc::clone(&core);
            listeners.accept(scope, skill, max_connections, move |peer| {
                skill_core.serve_execution(peer, io_budget)
            })?;
        }
        let mut observation_permits = BTreeMap::new();
        for (endpoint, permit) in &observers {
            let observation_core = Arc::clone(&core);
            let permit = Arc::new(ObservationPermit {
                uid: permit.uid,
                binding: identity.to_owned(),
                feedback: permit.feedback,
                receipts: permit.receipts,
                body_feedback: permit.body_feedback,
                standby_feedback: permit.standby_feedback.is_some(),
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
                Some(end) => wait_for_readiness(&core, end, &supervision, !settlement_only),
                None => Ok(true),
            };
            if !check_readiness()? {
                return Ok(());
            }
            if startup_deadline.is_none()
                && let ActiveSupervision::Embedded(shutdown) = &supervision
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
            match &supervision {
                ActiveSupervision::Process { signals, .. } => {
                    // Process readiness still commits before listener publication.
                    listeners.start();
                    wait_for_signal(signals)
                }
                ActiveSupervision::Embedded(shutdown) => {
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
            }
        })();
        let deadline = Instant::now() + MAX_SHUTDOWN_DRAIN;
        shutdown_deadline = Some(deadline);
        // Stage 1: bar all new writes and initiate device torque release.
        core.close_admission();
        listeners.stop();
        if let Some(sampler) = &sampler {
            sampler.request_stop();
        }
        // Stage 2: poll real protection/drain settlement within the single absolute deadline.
        let report = drain_within_budget(deadline, config.shutdown_check_period, || {
            core.drain_before(deadline)
        });
        if report.drained {
            drained = true;
        } else {
            eprintln!(
                "control drain did not settle within {:?} ({} attempts; admission closed and release requested, device disarm unconfirmed)",
                report.elapsed, report.attempts
            );
        }
        core.revoke_simulation_observations();
        for permit in observation_permits.values() {
            core.revoke_observation(permit);
        }
        // Stage 3: join the standby sampler sharing the same absolute shutdown deadline.
        let sampler_result = if let Some(sampler) = sampler.take() {
            sampler.join_before(deadline)
        } else {
            Ok(())
        };
        serving
            .and(sampler_result)
            .and_then(|()| listeners.take_fatal().map_or(Ok(()), Err))
    });
    let workers = match (drained, shutdown_deadline) {
        (true, Some(deadline)) => core.join_workers_before(deadline),
        _ => Ok(()),
    };
    served.and(workers)?;
    if !drained {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "control drain did not settle within shutdown budget",
        ));
    }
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
        tv_sec: duration.as_secs().try_into().unwrap_or(libc::time_t::MAX),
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
    loop {
        // SAFETY: The descriptor remains held for the entire endpoint lifetime.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            break;
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(lock)
}

const MAX_SHUTDOWN_DRAIN: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ShutdownDrainReport {
    drained: bool,
    attempts: u32,
    elapsed: Duration,
}

fn drain_within_budget(
    deadline: Instant,
    check_period: Duration,
    mut step: impl FnMut() -> io::Result<ManagedState>,
) -> ShutdownDrainReport {
    let started = Instant::now();
    let mut attempts = 0u32;
    loop {
        if Instant::now() >= deadline {
            return ShutdownDrainReport {
                drained: false,
                attempts,
                elapsed: started.elapsed(),
            };
        }
        attempts = attempts.saturating_add(1);
        match step() {
            Ok(ManagedState::Drained) if Instant::now() <= deadline => {
                return ShutdownDrainReport {
                    drained: true,
                    attempts,
                    elapsed: started.elapsed(),
                };
            }
            Ok(ManagedState::Drained) => {
                return ShutdownDrainReport {
                    drained: false,
                    attempts,
                    elapsed: started.elapsed(),
                };
            }
            Ok(_) => {}
            Err(error) => eprintln!("control drain: {error}"),
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return ShutdownDrainReport {
                drained: false,
                attempts,
                elapsed: started.elapsed(),
            };
        }
        thread::sleep(remaining.min(check_period));
    }
}

struct SamplerDoneGuard(Arc<(Mutex<bool>, Condvar)>);

impl Drop for SamplerDoneGuard {
    fn drop(&mut self) {
        let (done, signal) = &*self.0;
        *done.lock().unwrap() = true;
        signal.notify_all();
    }
}

struct StandbySampler {
    stop: Arc<AtomicBool>,
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: thread::JoinHandle<()>,
}

impl StandbySampler {
    fn spawn<Backend: ManagedHardware>(
        core: &Arc<Core<Backend>>,
        settings: StandbySampling,
    ) -> Self {
        let core = Arc::clone(core);
        Self::spawn_loop(settings.period, move || {
            core.poll_standby_feedback(settings.read_budget);
        })
    }

    fn spawn_loop(period: Duration, mut poll: impl FnMut() + Send + 'static) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let thread_stop = Arc::clone(&stop);
        let thread_done = Arc::clone(&done);
        let handle = thread::spawn(move || {
            let _guard = SamplerDoneGuard(thread_done);
            while !thread_stop.load(Ordering::Acquire) {
                poll();
                if thread_stop.load(Ordering::Acquire) {
                    break;
                }
                thread::park_timeout(period);
            }
        });
        Self { stop, done, handle }
    }

    fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.handle.thread().unpark();
    }

    fn join_before(self, deadline: Instant) -> io::Result<()> {
        self.request_stop();
        let (done, signal) = &*self.done;
        let mut finished = done.lock().unwrap();
        while !*finished {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "standby sampler did not exit within shutdown budget",
                ));
            }
            let (guard, timeout) = signal.wait_timeout(finished, remaining).unwrap();
            finished = guard;
            if timeout.timed_out() && !*finished {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "standby sampler did not exit within shutdown budget",
                ));
            }
        }
        drop(finished);
        self.handle
            .join()
            .map_err(|_| io::Error::other("standby sampler panicked"))
    }
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;

    #[test]
    fn drain_within_budget_honors_absolute_deadline_even_when_check_period_exceeds_budget() {
        let budget = Duration::from_millis(80);
        let deadline = Instant::now() + budget;
        let report = drain_within_budget(deadline, Duration::from_secs(8), || {
            Ok(ManagedState::Draining)
        });
        assert!(!report.drained);
        assert!(report.attempts >= 1);
        assert!(
            report.elapsed < Duration::from_millis(400),
            "drain overran absolute deadline when check_period > budget: {:?}",
            report.elapsed
        );
    }

    #[test]
    fn drain_within_budget_returns_immediately_when_settled() {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut calls = 0u32;
        let report = drain_within_budget(deadline, Duration::from_secs(8), || {
            calls += 1;
            Ok(ManagedState::Drained)
        });
        assert!(report.drained);
        assert_eq!(report.attempts, 1);
        assert_eq!(calls, 1);
    }

    #[test]
    fn drain_within_budget_rejects_late_drained_after_deadline() {
        let deadline = Instant::now() + Duration::from_millis(25);
        let report = drain_within_budget(deadline, Duration::from_millis(5), || {
            thread::sleep(Duration::from_millis(45));
            Ok(ManagedState::Drained)
        });
        assert!(!report.drained);
        assert_eq!(report.attempts, 1);
    }

    #[test]
    fn standby_sampler_join_enforces_shutdown_deadline() {
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_entered = Arc::clone(&entered);
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_release = Arc::clone(&release);
        let sampler = StandbySampler::spawn_loop(Duration::from_millis(10), move || {
            let (in_poll, entered_cv) = &*worker_entered;
            *in_poll.lock().unwrap() = true;
            entered_cv.notify_all();
            let (flag, cv) = &*worker_release;
            let mut guard = flag.lock().unwrap();
            while !*guard {
                guard = cv.wait(guard).unwrap();
            }
        });
        {
            let (in_poll, entered_cv) = &*entered;
            let mut guard = in_poll.lock().unwrap();
            while !*guard {
                guard = entered_cv.wait(guard).unwrap();
            }
        }
        let started = Instant::now();
        let err = sampler
            .join_before(started + Duration::from_millis(60))
            .expect_err("blocked sampler must time out at shutdown deadline");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(started.elapsed() < Duration::from_millis(400));
        let (flag, cv) = &*release;
        *flag.lock().unwrap() = true;
        cv.notify_all();
    }

    #[test]
    fn runtime_shutdown_wait_exited_and_request_callback_wake_cleanly() {
        let shutdown = RuntimeShutdown::default();
        assert!(!shutdown.wait_exited(Instant::now() + Duration::from_millis(15)));
        let callback = shutdown.request_callback();
        callback();
        assert!(shutdown.requested());
        shutdown.mark_exited();
        assert!(shutdown.wait_exited(Instant::now() + Duration::from_secs(1)));
    }
}
