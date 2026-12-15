// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{BodyPolicySelection, BodyStopConfirmation, BodyTrackingPolicy};
use onboard_robot_control_core::{
    BodyBinding, BodyMode, BodyScope, DeviceBinding, GimbalBodyMode, GimbalMode, JointRange, Mode,
    ModeScope, PolicyMode, ReferenceKind, RunBinding, RunConfig, Source, SourceRole, TrackingMode,
};
use serde::{Deserialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    num::{NonZeroU32, NonZeroUsize},
    os::unix::{fs::MetadataExt, net::SocketAddr},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config<Input, Control> {
    pub version: u16,
    pub sockets: Sockets,
    pub runtime_directory: PathBuf,
    pub persistent_directory: PathBuf,
    pub ledger: PathBuf,
    pub supervisor_uid: u32,
    pub startup_budget: Duration,
    pub local_io_budget: Duration,
    pub shutdown_check_period: Duration,
    pub max_connections_per_endpoint: NonZeroUsize,
    pub hardware: Input,
    pub control: Control,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sockets {
    pub lock: PathBuf,
    pub control: PathBuf,
    pub skill: PathBuf,
    pub management: PathBuf,
    pub observations: Vec<Observation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub path: PathBuf,
    pub uid: u32,
    pub feedback: bool,
    pub receipts: bool,
    #[serde(default)]
    pub body_feedback: bool,
    #[serde(default)]
    pub(super) standby_feedback: Option<StandbySampling>,
    pub capacity: NonZeroUsize,
    pub check_period: Duration,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct StandbySampling {
    pub period: Duration,
    pub read_budget: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control<Mode, Device> {
    pub(super) identity: String,
    valid_for: Duration,
    reclaim_after: Duration,
    sources: Vec<SourceInput>,
    modes: Vec<Mode>,
    device: Device,
    pub observation_readers: usize,
    max_grant: Duration,
    protection_budget: Duration,
}

fn default_gimbal_control_lifetime() -> Duration {
    Duration::from_secs(3600)
}

fn default_gimbal_protection_budget() -> Duration {
    Duration::from_secs(1)
}

/// Low-power watchdog-protected gimbal control profile with explicit gimbal-only timing defaults.
/// Writable body `Control<BodyModeInput<..>, BodyDevice<..>>` deliberately does NOT share these
/// defaults and requires all safety lifetimes to be declared explicitly.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GimbalControl {
    identity: String,
    #[serde(default = "default_gimbal_control_lifetime")]
    valid_for: Duration,
    #[serde(default = "default_gimbal_control_lifetime")]
    reclaim_after: Duration,
    sources: Vec<SourceInput>,
    modes: Vec<GimbalModeInput>,
    device: GimbalResource,
    observation_readers: usize,
    #[serde(default = "default_gimbal_control_lifetime")]
    max_grant: Duration,
    #[serde(default = "default_gimbal_protection_budget")]
    protection_budget: Duration,
}

impl HostControl for GimbalControl {
    fn observation_readers(&self) -> usize {
        self.observation_readers
    }
}

impl GimbalControl {
    pub(super) fn qualify_gimbal(
        self,
        dispatch: &[SkillDispatch],
        qualify_report_age: impl Fn(Duration) -> io::Result<()>,
        allow_shared_role_uid: bool,
    ) -> io::Result<ControlConfig<PolicyMode>> {
        Control {
            identity: self.identity,
            valid_for: self.valid_for,
            reclaim_after: self.reclaim_after,
            sources: self.sources,
            modes: self.modes,
            device: self.device,
            observation_readers: self.observation_readers,
            max_grant: self.max_grant,
            protection_budget: self.protection_budget,
        }
        .qualify_gimbal(dispatch, qualify_report_age, allow_shared_role_uid)
    }
}

pub(super) trait HostControl {
    fn observation_readers(&self) -> usize;

    fn observation_only(&self) -> bool {
        false
    }
}

impl<Mode, Device> HostControl for Control<Mode, Device> {
    fn observation_readers(&self) -> usize {
        self.observation_readers
    }
}

pub(super) enum BodyHostControl<Policy, Setup, BodySource> {
    Motion(Box<Control<BodyModeInput<Policy>, BodyDevice<Setup>>>),
    Observation(ObserverControl<BodySource>),
}

impl<'de, Policy: DeserializeOwned, Setup: DeserializeOwned, BodySource: DeserializeOwned>
    Deserialize<'de> for BodyHostControl<Policy, Setup, BodySource>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Authority {
            observation_only: Option<bool>,
        }

        let value = Box::<serde_json::value::RawValue>::deserialize(deserializer)?;
        let authority: Authority =
            serde_json::from_str(value.get()).map_err(serde::de::Error::custom)?;
        if authority.observation_only.is_some() {
            serde_json::from_str(value.get()).map(Self::Observation)
        } else {
            serde_json::from_str(value.get()).map(|control| Self::Motion(Box::new(control)))
        }
        .map_err(serde::de::Error::custom)
    }
}

impl<Policy, Setup, BodySource> HostControl for BodyHostControl<Policy, Setup, BodySource> {
    fn observation_readers(&self) -> usize {
        match self {
            Self::Motion(control) => control.observation_readers,
            Self::Observation(control) => control.observation_readers.get(),
        }
    }

    fn observation_only(&self) -> bool {
        matches!(self, Self::Observation(_))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ObserverBodyFeedback<Source> {
    pub(super) source: Source,
    pub(super) max_age: Duration,
    pub(super) max_span: Duration,
}

fn default_observer_max_feedback_age() -> Duration {
    Duration::from_millis(1500)
}

fn default_observer_max_sample_span() -> Duration {
    Duration::from_millis(50)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(bound(deserialize = "Source: Deserialize<'de>"))]
pub(super) struct ObserverControl<Source> {
    observation_only: bool,
    pub(super) identity: String,
    pub(super) observation_readers: NonZeroUsize,
    #[serde(default = "default_observer_max_feedback_age")]
    pub(super) max_feedback_age: Duration,
    #[serde(default = "default_observer_max_sample_span")]
    pub(super) max_sample_span: Duration,
    #[serde(default = "Option::default")]
    pub(super) body_feedback: Option<ObserverBodyFeedback<Source>>,
}

impl<Source> ObserverControl<Source> {
    pub(super) fn timing(&self, sampling: StandbySampling) -> io::Result<crate::BodyStandbyTiming> {
        if !self.observation_only
            || self.identity.trim().is_empty()
            || self.max_feedback_age.is_zero()
            || self.max_sample_span.is_zero()
            || Instant::now().checked_add(self.max_feedback_age).is_none()
        {
            return Err(invalid("invalid observation-only Body binding"));
        }
        Ok(crate::BodyStandbyTiming {
            read_budget: sampling.read_budget.min(self.max_feedback_age),
            max_sample_span: self.max_sample_span,
        })
    }

    pub(super) fn validate_body_feedback(&self, requested: bool) -> io::Result<()> {
        match (&self.body_feedback, requested) {
            (Some(body), true) => {
                if body.max_age.is_zero()
                    || body.max_span.is_zero()
                    || Instant::now().checked_add(body.max_age).is_none()
                {
                    return Err(invalid("invalid observation-only body_feedback timing"));
                }
                Ok(())
            }
            (Some(_), false) => Err(invalid(
                "observation-only body_feedback has no configured observation consumer",
            )),
            (None, true) => Err(invalid(
                "body_feedback observation requires control.body_feedback",
            )),
            (None, false) => Ok(()),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BodyDevice<Setup> {
    #[serde(default)]
    locomotion_session: bool,
    max_feedback_age: Duration,
    max_sample_span: Duration,
    adoption_margin: Duration,
    stopped_velocity_rad_per_s: f64,
    #[serde(default)]
    feedback_limit_margin_rad: f64,
    #[serde(default)]
    max_active_velocity_rad_per_s: Option<f64>,
    #[serde(default)]
    max_tracking_error_rad: Option<f64>,
    stop_confirmation: BodyStopConfirmation,
    policy_setup: Option<Setup>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GimbalResource {
    resource: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceInput {
    uid: u32,
    identity: String,
    generation: u64,
    role: Role,
    modes: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SkillDispatch {
    pub socket_path: PathBuf,
    uid: u32,
    run_binding: String,
    mode: String,
    resources: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    Independent,
    SkillRuntime,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Scope {
    Body,
    Joint,
    Joints {
        resources: Vec<String>,
    },
    Teaching {
        period: Duration,
        read_budget: Duration,
    },
}

fn default_gimbal_service_period() -> Duration {
    Duration::from_millis(12)
}

fn default_gimbal_status_budget() -> Duration {
    Duration::from_millis(10)
}

fn default_gimbal_command_budget() -> Duration {
    Duration::from_secs(120)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GimbalInput {
    yaw_deg: [f32; 2],
    pitch_deg: [f32; 2],
    body_joints: Option<GimbalBodyInput>,
    #[serde(default = "default_gimbal_service_period")]
    service_period: Duration,
    #[serde(default = "default_gimbal_status_budget")]
    status_budget: Duration,
    #[serde(default = "default_gimbal_command_budget")]
    command_budget: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GimbalBodyInput {
    roll_deg: [f32; 2],
    max_report_age: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BodyModeInput<Policy> {
    name: String,
    priority: u32,
    preempts: BTreeSet<String>,
    scope: Scope,
    synchronized_feedback: bool,
    tracking: Option<TrackingInput<Policy>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GimbalModeInput {
    name: String,
    priority: u32,
    preempts: BTreeSet<String>,
    scope: GimbalInput,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrackingInput<Policy> {
    slots: NonZeroU32,
    period: Duration,
    startup_timeout: Duration,
    cycle_budget: Duration,
    policy: Policy,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl<Input, C: HostControl> Config<Input, C> {
    pub(super) fn standby_sampling(&self) -> io::Result<Option<StandbySampling>> {
        let mut schedules = self
            .sockets
            .observations
            .iter()
            .filter_map(|permit| permit.standby_feedback);
        let Some(schedule) = schedules.next() else {
            return Ok(None);
        };
        if schedule.period.is_zero()
            || schedule.read_budget.is_zero()
            || Instant::now().checked_add(schedule.period).is_none()
            || Instant::now().checked_add(schedule.read_budget).is_none()
            || schedules.any(|other| other != schedule)
        {
            return Err(invalid(
                "standby observers require one positive Body sampling schedule",
            ));
        }
        Ok(Some(schedule))
    }

    /// Exact worst-case number of simultaneously retained `Arc<joint::Batch>` feedback
    /// frames across all admitted observation readers plus active control-cycle headroom.
    pub(super) fn max_retained_feedback_batches(&self) -> io::Result<usize> {
        let mut remaining_readers = self.control.observation_readers();
        let per_endpoint = self.max_connections_per_endpoint.get();
        let mut capacities: Vec<usize> = self
            .sockets
            .observations
            .iter()
            .filter(|permit| permit.feedback)
            .map(|permit| {
                // Each connected feedback reader can hold `capacity` queued batches plus
                // one popped batch currently being encoded/written on its socket.
                permit
                    .capacity
                    .get()
                    .checked_add(1)
                    .ok_or_else(|| invalid("observation feedback retention capacity overflow"))
            })
            .collect::<io::Result<_>>()?;
        capacities.sort_unstable_by(|a, b| b.cmp(a));
        let mut retained = 0usize;
        for per_reader in capacities {
            if remaining_readers == 0 {
                break;
            }
            let slots = remaining_readers.min(per_endpoint);
            let added = slots
                .checked_mul(per_reader)
                .ok_or_else(|| invalid("observation feedback retention capacity overflow"))?;
            retained = retained
                .checked_add(added)
                .ok_or_else(|| invalid("observation feedback retention capacity overflow"))?;
            remaining_readers -= slots;
        }
        // Headroom: active cycle (`Body::cycle`), caller local `Arc`, and incoming tick slot.
        retained
            .checked_add(3)
            .ok_or_else(|| invalid("observation feedback retention capacity overflow"))
    }

    pub(super) fn decode(bytes: &[u8]) -> io::Result<Self>
    where
        Input: DeserializeOwned,
        C: DeserializeOwned,
    {
        let config: Self = serde_json::from_slice(bytes)?;
        if config.version != 2 {
            return Err(invalid("unsupported runtime configuration"));
        }
        Ok(config)
    }

    pub(super) fn validate_profile(&self) -> io::Result<QualifiedPaths> {
        let sockets = &self.sockets;
        if [
            self.startup_budget,
            self.local_io_budget,
            self.shutdown_check_period,
        ]
        .iter()
        .any(Duration::is_zero)
            || Instant::now().checked_add(self.startup_budget).is_none()
            || (self.control.observation_readers() == 0) != sockets.observations.is_empty()
        {
            return Err(invalid(
                "invalid runtime budgets or observation configuration",
            ));
        }
        let endpoints = [&sockets.control, &sockets.skill, &sockets.management]
            .into_iter()
            .chain(sockets.observations.iter().map(|permit| &permit.path));
        if !self.runtime_directory.is_absolute() || !self.persistent_directory.is_absolute() {
            return Err(invalid("provider directories and files must be absolute"));
        }
        let runtime_dir = normalize_abs_path(&self.runtime_directory);
        let persistent_dir = normalize_abs_path(&self.persistent_directory);
        if runtime_dir.starts_with(&persistent_dir) || persistent_dir.starts_with(&runtime_dir) {
            return Err(invalid(
                "persistent directory overlaps the runtime directory",
            ));
        }
        let mut files = BTreeSet::new();
        let check_child = |path: &Path,
                           expected_parent: &Path,
                           files: &mut BTreeSet<PathBuf>|
         -> io::Result<()> {
            if !path.is_absolute() {
                return Err(invalid("provider directories and files must be absolute"));
            }
            provider_filename(path)?;
            let parent = path
                .parent()
                .ok_or_else(|| invalid("missing provider directory"))?;
            if normalize_abs_path(parent) != expected_parent {
                return Err(invalid("provider file is outside its configured directory"));
            }
            let normalized = normalize_abs_path(path);
            if normalized == runtime_dir
                || normalized == persistent_dir
                || !files.insert(normalized)
            {
                return Err(invalid("runtime endpoint paths must be distinct"));
            }
            Ok(())
        };
        check_child(&self.ledger, &persistent_dir, &mut files)?;
        check_child(&sockets.lock, &runtime_dir, &mut files)?;
        for path in endpoints.clone() {
            check_child(path, &runtime_dir, &mut files)?;
        }
        for path in endpoints {
            SocketAddr::from_pathname(path)?;
        }
        if sockets.observations.iter().any(|permit| {
            (!permit.feedback
                && !permit.receipts
                && !permit.body_feedback
                && permit.standby_feedback.is_none())
                || permit.check_period.is_zero()
        }) {
            return Err(invalid("invalid observation permission"));
        }
        if self.control.observation_only()
            && sockets.observations.iter().any(|permit| {
                permit.feedback || permit.receipts || permit.standby_feedback.is_none()
            })
        {
            return Err(invalid(
                "observation-only Body requires passive observation permissions",
            ));
        }
        Ok(QualifiedPaths {
            runtime_directory: runtime_dir,
            persistent_directory: persistent_dir,
            files,
        })
    }

    pub(super) fn validate_host_paths(
        &mut self,
        require_service_directories: bool,
    ) -> io::Result<QualifiedPaths> {
        let sockets = &mut self.sockets;
        let runtime = directory(&self.runtime_directory)?;
        let persistent = directory(&self.persistent_directory)?;
        if overlaps(&runtime, &persistent)? {
            return Err(invalid(
                "persistent directory overlaps the runtime directory",
            ));
        }
        for (key, expected) in [
            ("RUNTIME_DIRECTORY", &runtime),
            ("STATE_DIRECTORY", &persistent),
        ] {
            let Some(paths) = env::var_os(key) else {
                if require_service_directories {
                    return Err(invalid(&format!(
                        "{key} is required when NOTIFY_SOCKET is set"
                    )));
                }
                continue;
            };
            let actual = env::split_paths(&paths)
                .map(|path| directory(&path))
                .collect::<io::Result<Vec<_>>>()?;
            if !actual.contains(expected) {
                return Err(invalid(
                    "profile directory differs from service manager directory",
                ));
            }
            if key == "RUNTIME_DIRECTORY" {
                for path in &actual {
                    if overlaps(path, &persistent)? {
                        return Err(invalid(
                            "persistent directory overlaps a service manager runtime directory",
                        ));
                    }
                }
            }
        }
        self.ledger = child(&self.ledger, &persistent)?;
        check_ledger(&self.ledger)?;
        sockets.lock = child(&sockets.lock, &runtime)?;
        let endpoints = [
            &mut sockets.control,
            &mut sockets.skill,
            &mut sockets.management,
        ]
        .into_iter()
        .chain(
            sockets
                .observations
                .iter_mut()
                .map(|permit| &mut permit.path),
        );
        let mut files = BTreeSet::from([sockets.lock.clone(), self.ledger.clone()]);
        for path in endpoints {
            *path = child(path, &runtime)?;
            SocketAddr::from_pathname(&*path)?;
            if *path == runtime || *path == persistent || !files.insert(path.clone()) {
                return Err(invalid("runtime endpoint paths must be distinct"));
            }
        }
        Ok(QualifiedPaths {
            runtime_directory: runtime,
            persistent_directory: persistent,
            files,
        })
    }
}

/// Normalized runtime/persistent directories and endpoint files for one qualified host profile.
#[derive(Clone, Debug)]
pub struct QualifiedPaths {
    pub runtime_directory: PathBuf,
    pub persistent_directory: PathBuf,
    pub files: BTreeSet<PathBuf>,
}

impl QualifiedPaths {
    pub fn reserved(&self) -> BTreeSet<PathBuf> {
        let mut all = self.files.clone();
        all.insert(self.runtime_directory.clone());
        all.insert(self.persistent_directory.clone());
        all
    }

    pub fn insert_extra(&mut self, path: &Path, message: &str) -> io::Result<()> {
        if !path.is_absolute() {
            return Err(invalid(message));
        }
        let normalized = normalize_abs_path(path);
        if normalized == self.runtime_directory
            || normalized == self.persistent_directory
            || !self.files.insert(normalized)
        {
            return Err(invalid(message));
        }
        Ok(())
    }

    pub fn check_disjoint(&self, other: &Self) -> io::Result<()> {
        for a in [&self.runtime_directory, &self.persistent_directory] {
            for b in [&other.runtime_directory, &other.persistent_directory] {
                if a.starts_with(b) || b.starts_with(a) {
                    return Err(invalid(
                        "host runtime and persistent directories must not overlap",
                    ));
                }
            }
        }
        let self_all = self.reserved();
        let other_all = other.reserved();
        let overlaps = |a: &Path, b: &Path| a.starts_with(b) || b.starts_with(a);
        if self_all
            .iter()
            .any(|s| other_all.iter().any(|o| overlaps(s, o)))
        {
            return Err(invalid("host runtime paths must be disjoint"));
        }
        Ok(())
    }
}

/// Normalize an absolute path by canonicalizing existing ancestor prefixes
/// (resolving symlinks) and lexically collapsing `.` and `..` components on
/// any not-yet-created suffix so cold validation detects aliased paths.
pub(crate) fn normalize_abs_path(path: &Path) -> PathBuf {
    use std::path::Component;

    let mut normalized = PathBuf::new();
    let mut prefix_exists = true;
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::Normal(segment) => {
                normalized.push(segment);
                if prefix_exists {
                    match fs::canonicalize(&normalized) {
                        Ok(canonical) => normalized = canonical,
                        Err(_) => prefix_exists = false,
                    }
                }
            }
            Component::ParentDir => {
                normalized.pop();
                if !prefix_exists && let Ok(canonical) = fs::canonicalize(&normalized) {
                    normalized = canonical;
                    prefix_exists = true;
                }
            }
        }
    }
    normalized
}

fn directory(path: &Path) -> io::Result<PathBuf> {
    if !path.is_absolute() {
        return Err(invalid("provider directories must be absolute"));
    }
    let path = fs::canonicalize(path)?;
    if !path.is_dir() {
        return Err(invalid("provider directory is not a directory"));
    }
    Ok(path)
}

fn provider_filename(path: &Path) -> io::Result<&std::ffi::OsStr> {
    path.file_name()
        .ok_or_else(|| invalid("missing provider filename"))
}

fn child(path: &Path, root: &Path) -> io::Result<PathBuf> {
    let name = provider_filename(path)?;
    let parent = path
        .parent()
        .ok_or_else(|| invalid("missing provider directory"))?;
    if directory(parent)? != root {
        return Err(invalid("provider file is outside its configured directory"));
    }
    Ok(root.join(name))
}

fn contains_directory(root: &Path, child: &Path) -> io::Result<bool> {
    let root = fs::metadata(root)?;
    for ancestor in child.ancestors() {
        let actual = fs::metadata(ancestor)?;
        if (root.dev(), root.ino()) == (actual.dev(), actual.ino()) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn overlaps(first: &Path, second: &Path) -> io::Result<bool> {
    Ok(contains_directory(first, second)? || contains_directory(second, first)?)
}

fn check_ledger(path: &Path) -> io::Result<()> {
    for suffix in ["", "-wal", "-shm", "-journal"] {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        match fs::symlink_metadata(name) {
            Ok(metadata) if metadata.is_file() && metadata.nlink() == 1 => {}
            Ok(_) => {
                return Err(invalid(
                    "control ledger and sidecars must be regular unaliased files",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

impl<Input, Policy, Setup> Config<Input, Control<BodyModeInput<Policy>, BodyDevice<Setup>>> {
    pub(super) fn body_policy(
        self,
        mode: &str,
    ) -> io::Result<BodyPolicySelection<Input, Policy, Setup>> {
        if !self.sockets.control.is_absolute() {
            return Err(invalid("control socket must be absolute"));
        }
        self.control.device.stop_confirmation.validate(
            self.control.protection_budget,
            self.control.device.max_sample_span,
        )?;
        if !BodyBinding::valid_feedback_limit_margin(self.control.device.feedback_limit_margin_rad)
        {
            return Err(invalid("invalid feedback_limit_margin_rad"));
        }
        if !BodyBinding::valid_optional_positive_bound(
            self.control.device.max_active_velocity_rad_per_s,
        ) {
            return Err(invalid("invalid max_active_velocity_rad_per_s"));
        }
        if !BodyBinding::valid_optional_positive_bound(self.control.device.max_tracking_error_rad) {
            return Err(invalid("invalid max_tracking_error_rad"));
        }
        let mut modes = self.control.modes;
        let mut matching = modes
            .iter()
            .enumerate()
            .filter(|(_, input)| input.name == mode);
        let (
            Some((
                mode_index,
                BodyModeInput {
                    scope: Scope::Body | Scope::Joints { .. },
                    tracking: Some(_),
                    ..
                },
            )),
            None,
        ) = (matching.next(), matching.next())
        else {
            return Err(invalid(
                "profile must select one Body tracking mode by name",
            ));
        };
        let all_modes: Vec<String> = modes.iter().map(|mode| mode.name.clone()).collect();
        let selected = modes.remove(mode_index);
        let tracking = selected.tracking.expect("selected tracking mode");
        let peers = modes
            .into_iter()
            .filter_map(|mode| {
                let (Scope::Body | Scope::Joints { .. }, Some(tracking)) =
                    (mode.scope, mode.tracking)
                else {
                    return None;
                };
                Some(BodyTrackingPolicy {
                    name: mode.name,
                    period: tracking.period,
                    slots: tracking.slots,
                    policy: tracking.policy,
                })
            })
            .collect();
        Ok(BodyPolicySelection {
            binding: self.control.identity,
            mode_index,
            control_socket: self.sockets.control,
            body: self.hardware,
            policy: tracking.policy,
            peers,
            modes: all_modes,
            slots: tracking.slots,
            period: tracking.period,
            protection: crate::BodyProtection {
                valid_for: self.control.valid_for,
                reclaim_after: self.control.reclaim_after,
                max_grant: self.control.max_grant,
                protection_budget: self.control.protection_budget,
                max_feedback_age: self.control.device.max_feedback_age,
                max_sample_span: self.control.device.max_sample_span,
                adoption_margin: self.control.device.adoption_margin,
                stopped_velocity_rad_per_s: self.control.device.stopped_velocity_rad_per_s,
                feedback_limit_margin_rad: self.control.device.feedback_limit_margin_rad,
                max_active_velocity_rad_per_s: self.control.device.max_active_velocity_rad_per_s,
                max_tracking_error_rad: self.control.device.max_tracking_error_rad,
                stop_confirmation: self.control.device.stop_confirmation,
                synchronized_feedback: selected.synchronized_feedback,
                startup_timeout: tracking.startup_timeout,
                cycle_budget: tracking.cycle_budget,
            },
            policy_setup: self.control.device.policy_setup,
        })
    }
}

pub(super) struct ControlConfig<Policy> {
    config: RunConfig<Policy>,
    valid_for: Duration,
    reclaim_after: Duration,
}

impl<Policy> ControlConfig<Policy> {
    fn validate(
        &self,
        reference_kind: impl Fn(&Policy) -> ReferenceKind,
        dispatch: &[SkillDispatch],
    ) -> io::Result<()> {
        self.config.validate(reference_kind)?;
        for selection in dispatch {
            self.config.validate_skill_dispatch(
                selection.uid,
                &selection.run_binding,
                &selection.mode,
                &selection.resources,
            )?;
        }
        Ok(())
    }
}

pub(super) struct BodyConfig<Policy, Setup> {
    control: ControlConfig<Policy>,
    policy_setup: Option<Setup>,
    layout: Vec<String>,
}

impl<Policy, Setup> Control<BodyModeInput<Policy>, BodyDevice<Setup>> {
    pub(super) fn standby_timing(&self, sampling: StandbySampling) -> crate::BodyStandbyTiming {
        crate::BodyStandbyTiming {
            read_budget: sampling.read_budget.min(self.device.max_feedback_age),
            max_sample_span: self.device.max_sample_span,
        }
    }

    pub(super) fn qualify_tracking(
        &self,
        selection: Option<&str>,
        mut qualify: impl FnMut(&str, &Policy, crate::BodyTrackingTiming<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        for mode in &self.modes {
            let Some(tracking) = mode.tracking.as_ref() else {
                continue;
            };
            if selection.is_some_and(|name| name != mode.name) {
                continue;
            }
            let resources = match &mode.scope {
                Scope::Body => None,
                Scope::Joints { resources } => Some(resources.as_slice()),
                _ => continue,
            };
            qualify(
                &mode.name,
                &tracking.policy,
                crate::BodyTrackingTiming {
                    resources,
                    cycle_budget: tracking.cycle_budget,
                    adoption_margin: self.device.adoption_margin,
                    max_feedback_age: self.device.max_feedback_age,
                    max_sample_span: self.device.max_sample_span,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn stop_confirmation(&self) -> BodyStopConfirmation {
        self.device.stop_confirmation
    }

    pub(super) fn feedback_limit_margin_rad(&self) -> f64 {
        self.device.feedback_limit_margin_rad
    }

    pub(super) fn mode_names(&self) -> Vec<String> {
        self.modes.iter().map(|mode| mode.name.clone()).collect()
    }

    pub(super) fn tracking_policies(&self) -> Vec<BodyTrackingPolicy<&Policy>> {
        self.modes
            .iter()
            .filter_map(|mode| {
                let tracking = mode.tracking.as_ref()?;
                Some(BodyTrackingPolicy {
                    name: mode.name.clone(),
                    period: tracking.period,
                    slots: tracking.slots,
                    policy: &tracking.policy,
                })
            })
            .collect()
    }

    pub(super) fn qualify_body(
        self,
        joints: Vec<(String, JointRange)>,
        classify_policy: impl Fn(&Policy) -> (ReferenceKind, bool),
        dispatch: &[SkillDispatch],
        body_observations: bool,
        allow_shared_role_uid: bool,
    ) -> io::Result<BodyConfig<Policy, Setup>> {
        let layout: Vec<_> = joints.iter().map(|(name, _)| name.clone()).collect();
        let joints: BTreeMap<_, _> = joints.into_iter().collect();
        if joints.len() != layout.len() {
            return Err(invalid("duplicate joint name in the prepared body"));
        }
        let (control, policy_setup) =
            self.configure(allow_shared_role_uid, |feedback, modes| {
                let modes = modes
                    .into_iter()
                    .map(|mode| Mode {
                        name: mode.name,
                        priority: mode.priority,
                        preempts: mode.preempts,
                        scope: ModeScope::Body(BodyMode {
                            scope: match mode.scope {
                                Scope::Body => BodyScope::Body,
                                Scope::Joint => BodyScope::Joint,
                                Scope::Joints { resources } => BodyScope::Joints(resources),
                                Scope::Teaching {
                                    period,
                                    read_budget,
                                } => BodyScope::Teaching {
                                    period,
                                    read_budget,
                                },
                            },
                            tracking: mode.tracking.map(|input| {
                                Box::new(TrackingMode {
                                    policy: input.policy,
                                    slots: input.slots,
                                    period: input.period,
                                    startup_timeout: input.startup_timeout,
                                    cycle_budget: input.cycle_budget,
                                })
                            }),
                            synchronized_feedback: mode.synchronized_feedback,
                        }),
                    })
                    .collect();
                (
                    DeviceBinding::Body(BodyBinding {
                        locomotion_session: feedback.locomotion_session,
                        joints,
                        max_feedback_age: feedback.max_feedback_age,
                        max_sample_span: feedback.max_sample_span,
                        adoption_margin: feedback.adoption_margin,
                        stopped_velocity_rad_per_s: feedback.stopped_velocity_rad_per_s,
                        feedback_limit_margin_rad: feedback.feedback_limit_margin_rad,
                        max_active_velocity_rad_per_s: feedback.max_active_velocity_rad_per_s,
                        max_tracking_error_rad: feedback.max_tracking_error_rad,
                        stop_confirmation: feedback.stop_confirmation,
                    }),
                    modes,
                    feedback.policy_setup,
                )
            })?;
        control.validate(|policy| classify_policy(policy).0, dispatch)?;
        if body_observations && !control.config.modes.iter().any(|mode| {
            matches!(&mode.scope, ModeScope::Body(mode)
                if mode.tracking.as_ref().is_some_and(|tracking| {
                    matches!(classify_policy(&tracking.policy).0, ReferenceKind::Walk | ReferenceKind::Transition)
                }))
        }) {
            return Err(invalid("body observation requires a locomotion mode"));
        }
        let consumes_setup = control.config.modes.iter().any(|mode| {
            matches!(&mode.scope, ModeScope::Body(mode)
                if mode.tracking.as_ref().is_some_and(|tracking| classify_policy(&tracking.policy).1))
        });
        match (policy_setup.is_some(), consumes_setup) {
            (true, false) => return Err(invalid("policy_setup has no configured consumer")),
            (false, true) => {
                return Err(invalid(
                    "a configured tracking policy requires policy_setup",
                ));
            }
            _ => {}
        }
        Ok(BodyConfig {
            control,
            policy_setup,
            layout,
        })
    }
}

impl<Policy, Setup> BodyConfig<Policy, Setup> {
    pub(super) fn bind<PreparePolicy>(
        self,
        prepare_policies: impl FnOnce(
            Option<Setup>,
            &[BodyTrackingPolicy<&Policy>],
        ) -> io::Result<PreparePolicy>,
    ) -> io::Result<RunBinding>
    where
        PreparePolicy: FnMut(&str, Policy) -> io::Result<PolicyMode>,
    {
        let config = self.control.config;
        let policies: Vec<_> = config
            .modes
            .iter()
            .filter_map(|mode| {
                let ModeScope::Body(body) = &mode.scope else {
                    return None;
                };
                let tracking = body.tracking.as_ref()?;
                Some(BodyTrackingPolicy {
                    name: mode.name.clone(),
                    period: tracking.period,
                    slots: tracking.slots,
                    policy: &tracking.policy,
                })
            })
            .collect();
        let mut prepare = (!policies.is_empty())
            .then(|| prepare_policies(self.policy_setup, &policies))
            .transpose()?;
        drop(policies);
        let mut modes = Vec::with_capacity(config.modes.len());
        for mode in config.modes {
            let ModeScope::Body(body) = mode.scope else {
                unreachable!("qualified Body mode")
            };
            let tracking = match body.tracking {
                Some(input) => Some(Box::new(TrackingMode {
                    policy: prepare.as_mut().expect("configured tracking mode")(
                        &mode.name,
                        input.policy,
                    )?,
                    slots: input.slots,
                    period: input.period,
                    startup_timeout: input.startup_timeout,
                    cycle_budget: input.cycle_budget,
                })),
                None => None,
            };
            let mode = Mode {
                name: mode.name,
                priority: mode.priority,
                preempts: mode.preempts,
                scope: ModeScope::Body(BodyMode {
                    scope: body.scope,
                    tracking,
                    synchronized_feedback: body.synchronized_feedback,
                }),
            };
            mode.validate_policy_layout(self.layout.iter().map(String::as_str))?;
            modes.push(mode);
        }
        Ok(RunBinding {
            config: RunConfig {
                identity: config.identity,
                device: config.device,
                sources: config.sources,
                modes,
                observation_readers: config.observation_readers,
                max_grant: config.max_grant,
                protection_budget: config.protection_budget,
            },
            valid_for: self.control.valid_for,
            reclaim_after: self.control.reclaim_after,
        })
    }
}

impl Control<GimbalModeInput, GimbalResource> {
    pub(super) fn qualify_gimbal(
        self,
        dispatch: &[SkillDispatch],
        qualify_report_age: impl Fn(Duration) -> io::Result<()>,
        allow_shared_role_uid: bool,
    ) -> io::Result<ControlConfig<PolicyMode>> {
        for body in self
            .modes
            .iter()
            .filter_map(|mode| mode.scope.body_joints.as_ref())
        {
            qualify_report_age(body.max_report_age)?;
        }
        let (control, ()) = self.configure(allow_shared_role_uid, |device, modes| {
            let modes = modes
                .into_iter()
                .map(|mode| Mode {
                    name: mode.name,
                    priority: mode.priority,
                    preempts: mode.preempts,
                    scope: ModeScope::Gimbal(GimbalMode {
                        yaw_deg: mode.scope.yaw_deg,
                        pitch_deg: mode.scope.pitch_deg,
                        body_joints: mode.scope.body_joints.map(|body| GimbalBodyMode {
                            roll_deg: body.roll_deg,
                            max_report_age: body.max_report_age,
                        }),
                        service_period: mode.scope.service_period,
                        status_budget: mode.scope.status_budget,
                        command_budget: mode.scope.command_budget,
                    }),
                })
                .collect();
            (
                DeviceBinding::Gimbal {
                    resource: device.resource,
                },
                modes,
                (),
            )
        })?;
        control.validate(|_| unreachable!("gimbal has no tracking policy"), dispatch)?;
        Ok(control)
    }
}

impl<InputMode, Device> Control<InputMode, Device> {
    fn configure<Policy, Extra>(
        self,
        allow_shared_role_uid: bool,
        convert: impl FnOnce(Device, Vec<InputMode>) -> (DeviceBinding, Vec<Mode<Policy>>, Extra),
    ) -> io::Result<(ControlConfig<Policy>, Extra)> {
        let mut sources = BTreeMap::new();
        let mut seen_uids = BTreeSet::new();
        for input in self.sources {
            let role = match input.role {
                Role::Independent => SourceRole::Independent,
                Role::SkillRuntime => SourceRole::SkillRuntime,
            };
            if !allow_shared_role_uid && !seen_uids.insert(input.uid) {
                return Err(invalid("multiple sources use the same UID"));
            }
            let source = Source {
                identity: input.identity,
                generation: input.generation,
                role,
                modes: input.modes,
            };
            if sources.insert((input.uid, role), source).is_some() {
                return Err(invalid("multiple sources use the same UID and role"));
            }
        }
        if [self.valid_for, self.reclaim_after]
            .iter()
            .any(|duration| duration.is_zero() || u64::try_from(duration.as_nanos()).is_err())
        {
            return Err(invalid("invalid run binding lifetime"));
        }
        let (device, modes, extra) = convert(self.device, self.modes);
        Ok((
            ControlConfig {
                config: RunConfig {
                    identity: self.identity,
                    sources,
                    modes,
                    device,
                    observation_readers: self.observation_readers,
                    max_grant: self.max_grant,
                    protection_budget: self.protection_budget,
                },
                valid_for: self.valid_for,
                reclaim_after: self.reclaim_after,
            },
            extra,
        ))
    }
}

impl ControlConfig<PolicyMode> {
    pub(super) fn bind(self) -> RunBinding {
        RunBinding {
            config: self.config,
            valid_for: self.valid_for,
            reclaim_after: self.reclaim_after,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_control(sources: Vec<SourceInput>) -> Control<BodyModeInput<()>, BodyDevice<()>> {
        Control {
            identity: "sim/run-1".into(),
            valid_for: Duration::from_secs(10),
            reclaim_after: Duration::from_secs(20),
            sources,
            modes: vec![
                BodyModeInput {
                    name: "walk".into(),
                    priority: 2,
                    preempts: BTreeSet::new(),
                    scope: Scope::Body,
                    synchronized_feedback: false,
                    tracking: None,
                },
                BodyModeInput {
                    name: "joint".into(),
                    priority: 1,
                    preempts: BTreeSet::new(),
                    scope: Scope::Joint,
                    synchronized_feedback: false,
                    tracking: None,
                },
            ],
            device: BodyDevice {
                locomotion_session: false,
                max_feedback_age: Duration::from_millis(50),
                max_sample_span: Duration::from_millis(5),
                adoption_margin: Duration::from_millis(5),
                stopped_velocity_rad_per_s: 0.05,
                feedback_limit_margin_rad: 0.0,
                max_active_velocity_rad_per_s: None,
                max_tracking_error_rad: None,
                stop_confirmation: BodyStopConfirmation {
                    minimum_duration: Duration::from_millis(10),
                    max_sample_gap: Duration::from_millis(20),
                    cancel_settlement_max_wait: None,
                },
                policy_setup: None,
            },
            observation_readers: 0,
            max_grant: Duration::from_secs(5),
            protection_budget: Duration::from_secs(1),
        }
    }

    fn joints() -> Vec<(String, JointRange)> {
        vec![(
            "hip".into(),
            JointRange {
                device_id: 1,
                min_rad: -1.0,
                max_rad: 1.0,
            },
        )]
    }

    fn source(uid: u32, identity: &str, role: Role, mode: &str) -> SourceInput {
        SourceInput {
            uid,
            identity: identity.into(),
            generation: 1,
            role,
            modes: BTreeSet::from([mode.into()]),
        }
    }

    #[test]
    fn strict_mode_rejects_shared_uid_across_roles() {
        let control = sample_control(vec![
            source(1000, "skill", Role::SkillRuntime, "walk"),
            source(1000, "console", Role::Independent, "joint"),
        ]);
        let error = control
            .qualify_body(
                joints(),
                |()| (ReferenceKind::Positions, false),
                &[],
                false,
                false,
            )
            .err()
            .expect("strict mode must reject duplicate UIDs");
        assert!(
            error
                .to_string()
                .contains("multiple sources use the same UID")
        );
    }

    #[test]
    fn shared_role_uid_mode_allows_distinct_roles_and_rejects_same_role_or_identity() {
        let valid = sample_control(vec![
            source(1000, "skill", Role::SkillRuntime, "walk"),
            source(1000, "console", Role::Independent, "joint"),
        ]);
        let qualified = valid
            .qualify_body(
                joints(),
                |()| (ReferenceKind::Positions, false),
                &[],
                false,
                true,
            )
            .expect("simulation mode should allow distinct roles on the same UID");
        let binding = qualified
            .bind(|_, _| Ok(|_: &str, ()| unreachable!("no tracking modes")))
            .expect("binding should succeed");
        assert_eq!(binding.config.sources.len(), 2);
        assert!(
            binding
                .config
                .sources
                .contains_key(&(1000, SourceRole::SkillRuntime))
        );
        assert!(
            binding
                .config
                .sources
                .contains_key(&(1000, SourceRole::Independent))
        );

        let duplicate_role = sample_control(vec![
            source(1000, "console-a", Role::Independent, "joint"),
            source(1000, "console-b", Role::Independent, "walk"),
        ]);
        assert!(
            duplicate_role
                .qualify_body(
                    joints(),
                    |()| (ReferenceKind::Positions, false),
                    &[],
                    false,
                    true
                )
                .is_err()
        );

        let duplicate_identity = sample_control(vec![
            source(1000, "shared-id", Role::SkillRuntime, "walk"),
            source(1000, "shared-id", Role::Independent, "joint"),
        ]);
        assert!(
            duplicate_identity
                .qualify_body(
                    joints(),
                    |()| (ReferenceKind::Positions, false),
                    &[],
                    false,
                    true
                )
                .is_err()
        );
    }

    #[test]
    fn feedback_limit_margin_validation_enforces_bounds() {
        for invalid_margin in [-0.001, 0.051, f64::NAN, f64::INFINITY] {
            let mut control =
                sample_control(vec![source(1000, "skill", Role::SkillRuntime, "walk")]);
            control.device.feedback_limit_margin_rad = invalid_margin;
            assert!(
                control
                    .qualify_body(
                        joints(),
                        |()| (ReferenceKind::Positions, false),
                        &[],
                        false,
                        false
                    )
                    .is_err(),
                "margin {invalid_margin:?} should be rejected"
            );
        }

        let mut control = sample_control(vec![source(1000, "skill", Role::SkillRuntime, "walk")]);
        control.device.feedback_limit_margin_rad = 0.02;
        let qualified = control
            .qualify_body(
                joints(),
                |()| (ReferenceKind::Positions, false),
                &[],
                false,
                false,
            )
            .expect("valid feedback_limit_margin_rad should qualify");
        let binding = qualified
            .bind(|_, _| Ok(|_: &str, ()| unreachable!("no tracking modes")))
            .expect("binding should succeed");
        let DeviceBinding::Body(body) = &binding.config.device else {
            panic!("expected body binding");
        };
        assert_eq!(body.feedback_limit_margin_rad, 0.02);
    }

    #[test]
    fn max_retained_feedback_batches_matches_worst_case_observer_retention() {
        let obs = |path: &str, feedback: bool, capacity: usize| Observation {
            path: PathBuf::from(path),
            uid: 1000,
            feedback,
            receipts: false,
            body_feedback: false,
            standby_feedback: None,
            capacity: NonZeroUsize::new(capacity).unwrap(),
            check_period: Duration::from_millis(10),
        };
        let make_config = |readers: usize, max_conn: usize, observations: Vec<Observation>| {
            let mut control =
                sample_control(vec![source(1000, "skill", Role::SkillRuntime, "walk")]);
            control.observation_readers = readers;
            Config {
                version: 2,
                runtime_directory: PathBuf::from("/run/onboard"),
                persistent_directory: PathBuf::from("/var/lib/onboard"),
                ledger: PathBuf::from("/var/lib/onboard/ledger.sqlite3"),
                supervisor_uid: 0,
                startup_budget: Duration::from_secs(5),
                local_io_budget: Duration::from_secs(1),
                shutdown_check_period: Duration::from_millis(50),
                max_connections_per_endpoint: NonZeroUsize::new(max_conn).unwrap(),
                sockets: Sockets {
                    lock: PathBuf::from("/run/onboard/body.lock"),
                    control: PathBuf::from("/run/onboard/control.sock"),
                    skill: PathBuf::from("/run/onboard/skill.sock"),
                    management: PathBuf::from("/run/onboard/mgmt.sock"),
                    observations,
                },
                hardware: (),
                control,
            }
        };

        // No readers -> headroom only (3).
        assert_eq!(
            make_config(0, 4, vec![])
                .max_retained_feedback_batches()
                .unwrap(),
            3
        );
        // 1 feedback reader with capacity 8 -> (8 + 1) + 3 = 12.
        assert_eq!(
            make_config(1, 4, vec![obs("/run/onboard/obs0.sock", true, 8)])
                .max_retained_feedback_batches()
                .unwrap(),
            12
        );
        // Non-feedback observer endpoints do not retain joint::Batch frames.
        assert_eq!(
            make_config(2, 4, vec![obs("/run/onboard/obs0.sock", false, 64)])
                .max_retained_feedback_batches()
                .unwrap(),
            3
        );
        // 3 readers across mixed endpoints (max_conn=2): takes 2*(16+1) + 1*(8+1) + 3 = 46.
        assert_eq!(
            make_config(
                3,
                2,
                vec![
                    obs("/run/onboard/obs0.sock", true, 8),
                    obs("/run/onboard/obs1.sock", true, 16),
                    obs("/run/onboard/obs2.sock", false, 100),
                ]
            )
            .max_retained_feedback_batches()
            .unwrap(),
            46
        );
        // Arithmetic overflow is rejected cleanly.
        assert!(
            make_config(1, 1, vec![obs("/run/onboard/obs0.sock", true, usize::MAX)])
                .max_retained_feedback_batches()
                .is_err()
        );
    }

    fn gimbal_control_json(sources_json: &str) -> String {
        format!(
            r#"{{
                "identity": "test-gimbal",
                "observation_readers": 1,
                "device": {{ "resource": "gimbal-0" }},
                "sources": {sources_json},
                "modes": [{{
                    "name": "discrete",
                    "priority": 1,
                    "preempts": [],
                    "scope": {{ "yaw_deg": [-30.0, 30.0], "pitch_deg": [-15.0, 20.0] }}
                }}]
            }}"#
        )
    }

    #[test]
    fn gimbal_defaults_observer_defaults_and_shared_role_uid_isolation() {
        let single_source = r#"[{"uid":982,"identity":"console","generation":1,"role":"independent","modes":["discrete"]}]"#;
        let qualified = serde_json::from_str::<GimbalControl>(&gimbal_control_json(single_source))
            .unwrap()
            .qualify_gimbal(&[], |_| Ok(()), false)
            .unwrap();
        assert_eq!(qualified.valid_for, Duration::from_secs(3600));
        assert_eq!(qualified.reclaim_after, Duration::from_secs(3600));
        assert_eq!(qualified.config.max_grant, Duration::from_secs(3600));
        assert_eq!(qualified.config.protection_budget, Duration::from_secs(1));
        let ModeScope::Gimbal(mode) = &qualified.config.modes[0].scope else {
            panic!("expected gimbal mode");
        };
        assert_eq!(mode.service_period, Duration::from_millis(12));
        assert_eq!(mode.status_budget, Duration::from_millis(10));
        assert_eq!(mode.command_budget, Duration::from_secs(120));

        // Writable body Control MUST reject configs that omit any safety lifetime field.
        let body_missing_lifetimes = r#"{
            "identity": "test-body",
            "observation_readers": 1,
            "device": {
                "max_feedback_age": { "secs": 0, "nanos": 50000000 },
                "max_sample_span": { "secs": 0, "nanos": 5000000 },
                "adoption_margin": { "secs": 0, "nanos": 5000000 },
                "stopped_velocity_rad_per_s": 0.05,
                "stop_confirmation": {
                    "minimum_duration": { "secs": 0, "nanos": 10000000 },
                    "max_sample_gap": { "secs": 0, "nanos": 20000000 }
                }
            },
            "sources": [],
            "modes": []
        }"#;
        let err = serde_json::from_str::<Control<BodyModeInput<()>, BodyDevice<()>>>(
            body_missing_lifetimes,
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("valid_for"), "got: {err}");

        // Observer defaults max_feedback_age >= 1500ms.
        let observer: ObserverControl<()> = serde_json::from_str(
            r#"{"observation_only":true,"identity":"test-observer","observation_readers":1}"#,
        )
        .unwrap();
        assert!(observer.max_feedback_age >= Duration::from_millis(1500));
        assert_eq!(observer.max_sample_span, Duration::from_millis(50));

        // Shared UID across distinct roles requires opt-in allow_shared_role_uid.
        let shared_sources = r#"[
            {"uid":1000,"identity":"console","generation":1,"role":"independent","modes":["discrete"]},
            {"uid":1000,"identity":"skill","generation":1,"role":"skill_runtime","modes":["discrete"]}
        ]"#;
        let raw = gimbal_control_json(shared_sources);
        assert!(
            serde_json::from_str::<GimbalControl>(&raw)
                .unwrap()
                .qualify_gimbal(&[], |_| Ok(()), false)
                .err()
                .unwrap()
                .to_string()
                .contains("multiple sources use the same UID")
        );
        let shared = serde_json::from_str::<GimbalControl>(&raw)
            .unwrap()
            .qualify_gimbal(&[], |_| Ok(()), true)
            .unwrap();
        assert_eq!(shared.config.sources.len(), 2);
    }

    #[test]
    fn validate_profile_and_qualified_paths_reject_aliasing_nesting_and_overflow() {
        let make_config =
            |rt: &str, st: &str| Config::<(), Control<BodyModeInput<()>, BodyDevice<()>>> {
                version: 2,
                runtime_directory: PathBuf::from(rt),
                persistent_directory: PathBuf::from(st),
                sockets: Sockets {
                    lock: PathBuf::from(format!("{rt}/lock")),
                    control: PathBuf::from(format!("{rt}/control.sock")),
                    skill: PathBuf::from(format!("{rt}/skill.sock")),
                    management: PathBuf::from(format!("{rt}/manage.sock")),
                    observations: Vec::new(),
                },
                ledger: PathBuf::from(format!("{st}/originals.sqlite")),
                supervisor_uid: 1000,
                startup_budget: Duration::from_secs(5),
                local_io_budget: Duration::from_secs(2),
                shutdown_check_period: Duration::from_millis(10),
                max_connections_per_endpoint: NonZeroUsize::new(4).unwrap(),
                control: sample_control(Vec::new()),
                hardware: (),
            };

        let body = make_config("/nonexistent/rt", "/nonexistent/state")
            .validate_profile()
            .unwrap();
        let gimbal = make_config("/nonexistent/grt", "/nonexistent/gstate")
            .validate_profile()
            .unwrap();
        body.check_disjoint(&gimbal).unwrap();

        // Cross-class directory nesting & file-as-ancestor are rejected cleanly.
        let nested = make_config("/nonexistent/grt", "/nonexistent/rt/gstate")
            .validate_profile()
            .unwrap();
        assert!(body.check_disjoint(&nested).is_err());
        let mut with_extra = body.clone();
        with_extra
            .insert_extra(Path::new("/nonexistent/grt/control.sock"), "collision")
            .unwrap();
        assert!(with_extra.check_disjoint(&gimbal).is_err());

        // Parent dir parity and startup_budget overflow.
        let mut bad = make_config("/nonexistent/rt", "/nonexistent/state");
        bad.sockets.control = PathBuf::from("/nonexistent/other/control.sock");
        assert!(bad.validate_profile().is_err());
        let mut bad_ledger = make_config("/nonexistent/rt", "/nonexistent/state");
        bad_ledger.ledger = PathBuf::from("/nonexistent/rt/originals.sqlite");
        assert!(bad_ledger.validate_profile().is_err());
        let mut overflow = make_config("/nonexistent/rt", "/nonexistent/state");
        overflow.startup_budget = Duration::MAX;
        assert!(overflow.validate_profile().is_err());

        // Symlink and `..` normalization.
        let dir = std::env::temp_dir().join(format!("runtime-norm-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let real = dir.join("real");
        fs::create_dir_all(&real).unwrap();
        let link = dir.join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(
            normalize_abs_path(&link.join("sub").join("..").join("control.sock")),
            fs::canonicalize(&real).unwrap().join("control.sock")
        );
        assert_eq!(
            normalize_abs_path(Path::new("/nonexistent/a/b/../c.sock")),
            PathBuf::from("/nonexistent/a/c.sock")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
