// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{FleetPolicySelection, FleetStopConfirmation, FleetTrackingPolicy};
use onboard_robot_control_core::{
    DeviceBinding, FleetBinding, FleetMode, FleetScope, GimbalBodyMode, GimbalMode, JointRange,
    Mode, ModeScope, PolicyMode, ReferenceKind, RunBinding, RunConfig, Source, SourceRole,
    TrackingMode,
};
use serde::{Deserialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    num::{NonZeroU32, NonZeroUsize},
    os::unix::{fs::MetadataExt, net::SocketAddr},
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config<Input, Mode, Device> {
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
    pub control: Control<Mode, Device>,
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
    pub capacity: NonZeroUsize,
    pub check_period: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control<Mode, Device> {
    identity: String,
    valid_for: Duration,
    reclaim_after: Duration,
    sources: Vec<SourceInput>,
    modes: Vec<Mode>,
    device: Device,
    pub observation_readers: usize,
    max_grant: Duration,
    protection_budget: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FleetDevice<Setup> {
    #[serde(default)]
    locomotion_session: bool,
    max_feedback_age: Duration,
    max_sample_span: Duration,
    adoption_margin: Duration,
    stopped_velocity_rad_per_s: f64,
    stop_confirmation: FleetStopConfirmation,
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
    Fleet,
    Joint,
    Joints {
        resources: Vec<String>,
    },
    Teaching {
        period: Duration,
        read_budget: Duration,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GimbalInput {
    yaw_deg: [f32; 2],
    pitch_deg: [f32; 2],
    body_joints: Option<GimbalBodyInput>,
    service_period: Duration,
    status_budget: Duration,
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
pub(super) struct FleetModeInput<Policy> {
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

impl<Input, Mode, Device> Config<Input, Mode, Device> {
    pub(super) fn decode(bytes: &[u8]) -> io::Result<Self>
    where
        Input: DeserializeOwned,
        Mode: DeserializeOwned,
        Device: DeserializeOwned,
    {
        let config: Self = serde_json::from_slice(bytes)?;
        if config.version != 2 {
            return Err(invalid("unsupported runtime configuration"));
        }
        Ok(config)
    }

    pub(super) fn validate_profile(&self) -> io::Result<()> {
        let sockets = &self.sockets;
        if [
            self.startup_budget,
            self.local_io_budget,
            self.shutdown_check_period,
        ]
        .iter()
        .any(Duration::is_zero)
            || (self.control.observation_readers == 0) != sockets.observations.is_empty()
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
        let mut configured = BTreeSet::new();
        for path in [&self.ledger, &sockets.lock]
            .into_iter()
            .chain(endpoints.clone())
        {
            if !path.is_absolute() {
                return Err(invalid("provider directories and files must be absolute"));
            }
            provider_filename(path)?;
            if !configured.insert(path) {
                return Err(invalid("runtime endpoint paths must be distinct"));
            }
        }
        for path in endpoints {
            SocketAddr::from_pathname(path)?;
        }
        if sockets.observations.iter().any(|permit| {
            (!permit.feedback && !permit.receipts && !permit.body_feedback)
                || permit.check_period.is_zero()
        }) {
            return Err(invalid("invalid observation permission"));
        }
        Ok(())
    }

    pub(super) fn validate_host_paths(
        &mut self,
        require_service_directories: bool,
    ) -> io::Result<BTreeSet<PathBuf>> {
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
        let mut paths = BTreeSet::from([sockets.lock.clone(), self.ledger.clone()]);
        for path in endpoints {
            *path = child(path, &runtime)?;
            SocketAddr::from_pathname(&*path)?;
            if !paths.insert(path.clone()) {
                return Err(invalid("runtime endpoint paths must be distinct"));
            }
        }
        Ok(paths)
    }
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

impl<Input, Policy, Setup> Config<Input, FleetModeInput<Policy>, FleetDevice<Setup>> {
    pub(super) fn fleet_policy(
        self,
        mode: &str,
    ) -> io::Result<FleetPolicySelection<Input, Policy, Setup>> {
        if !self.sockets.control.is_absolute() {
            return Err(invalid("control socket must be absolute"));
        }
        self.control.device.stop_confirmation.validate(
            self.control.protection_budget,
            self.control.device.max_sample_span,
        )?;
        let mut modes = self.control.modes;
        let mut matching = modes
            .iter()
            .enumerate()
            .filter(|(_, input)| input.name == mode);
        let (
            Some((
                mode_index,
                FleetModeInput {
                    scope: Scope::Fleet | Scope::Joints { .. },
                    tracking: Some(_),
                    ..
                },
            )),
            None,
        ) = (matching.next(), matching.next())
        else {
            return Err(invalid(
                "profile must select one Fleet tracking mode by name",
            ));
        };
        let selected = modes.remove(mode_index);
        let tracking = selected.tracking.expect("selected tracking mode");
        let peers = modes
            .into_iter()
            .filter_map(|mode| {
                let (Scope::Fleet | Scope::Joints { .. }, Some(tracking)) =
                    (mode.scope, mode.tracking)
                else {
                    return None;
                };
                Some(FleetTrackingPolicy {
                    name: mode.name,
                    period: tracking.period,
                    slots: tracking.slots,
                    policy: tracking.policy,
                })
            })
            .collect();
        Ok(FleetPolicySelection {
            binding: self.control.identity,
            mode_index,
            control_socket: self.sockets.control,
            fleet: self.hardware,
            policy: tracking.policy,
            peers,
            slots: tracking.slots,
            period: tracking.period,
            protection: crate::FleetProtection {
                valid_for: self.control.valid_for,
                reclaim_after: self.control.reclaim_after,
                max_grant: self.control.max_grant,
                protection_budget: self.control.protection_budget,
                max_feedback_age: self.control.device.max_feedback_age,
                max_sample_span: self.control.device.max_sample_span,
                adoption_margin: self.control.device.adoption_margin,
                stopped_velocity_rad_per_s: self.control.device.stopped_velocity_rad_per_s,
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

pub(super) struct FleetConfig<Policy, Setup> {
    control: ControlConfig<Policy>,
    policy_setup: Option<Setup>,
    layout: Vec<String>,
}

impl<Policy, Setup> Control<FleetModeInput<Policy>, FleetDevice<Setup>> {
    pub(super) fn stop_confirmation(&self) -> FleetStopConfirmation {
        self.device.stop_confirmation
    }

    pub(super) fn tracking_policies(&self) -> Vec<FleetTrackingPolicy<&Policy>> {
        self.modes
            .iter()
            .filter_map(|mode| {
                let tracking = mode.tracking.as_ref()?;
                Some(FleetTrackingPolicy {
                    name: mode.name.clone(),
                    period: tracking.period,
                    slots: tracking.slots,
                    policy: &tracking.policy,
                })
            })
            .collect()
    }

    pub(super) fn qualify_fleet(
        self,
        joints: Vec<(String, JointRange)>,
        classify_policy: impl Fn(&Policy) -> (ReferenceKind, bool),
        dispatch: &[SkillDispatch],
        body_observations: bool,
    ) -> io::Result<FleetConfig<Policy, Setup>> {
        let layout: Vec<_> = joints.iter().map(|(name, _)| name.clone()).collect();
        let joints: BTreeMap<_, _> = joints.into_iter().collect();
        if joints.len() != layout.len() {
            return Err(invalid("duplicate joint name in the prepared fleet"));
        }
        let (control, policy_setup) = self.configure(|feedback, modes| {
            let modes = modes
                .into_iter()
                .map(|mode| Mode {
                    name: mode.name,
                    priority: mode.priority,
                    preempts: mode.preempts,
                    scope: ModeScope::Fleet(FleetMode {
                        scope: match mode.scope {
                            Scope::Fleet => FleetScope::Fleet,
                            Scope::Joint => FleetScope::Joint,
                            Scope::Joints { resources } => FleetScope::Joints(resources),
                            Scope::Teaching {
                                period,
                                read_budget,
                            } => FleetScope::Teaching {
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
                DeviceBinding::Fleet(FleetBinding {
                    locomotion_session: feedback.locomotion_session,
                    joints,
                    max_feedback_age: feedback.max_feedback_age,
                    max_sample_span: feedback.max_sample_span,
                    adoption_margin: feedback.adoption_margin,
                    stopped_velocity_rad_per_s: feedback.stopped_velocity_rad_per_s,
                    stop_confirmation: feedback.stop_confirmation,
                }),
                modes,
                feedback.policy_setup,
            )
        })?;
        control.validate(|policy| classify_policy(policy).0, dispatch)?;
        if body_observations && !control.config.modes.iter().any(|mode| {
            matches!(&mode.scope, ModeScope::Fleet(mode)
                if mode.tracking.as_ref().is_some_and(|tracking| {
                    matches!(classify_policy(&tracking.policy).0, ReferenceKind::Walk | ReferenceKind::Transition)
                }))
        }) {
            return Err(invalid("body observation requires a locomotion mode"));
        }
        let consumes_setup = control.config.modes.iter().any(|mode| {
            matches!(&mode.scope, ModeScope::Fleet(mode)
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
        Ok(FleetConfig {
            control,
            policy_setup,
            layout,
        })
    }
}

impl<Policy, Setup> FleetConfig<Policy, Setup> {
    pub(super) fn bind<PreparePolicy>(
        self,
        prepare_policies: impl FnOnce(
            Option<Setup>,
            &[FleetTrackingPolicy<&Policy>],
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
                let ModeScope::Fleet(fleet) = &mode.scope else {
                    return None;
                };
                let tracking = fleet.tracking.as_ref()?;
                Some(FleetTrackingPolicy {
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
            let ModeScope::Fleet(fleet) = mode.scope else {
                unreachable!("qualified Fleet mode")
            };
            let tracking = match fleet.tracking {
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
                scope: ModeScope::Fleet(FleetMode {
                    scope: fleet.scope,
                    tracking,
                    synchronized_feedback: fleet.synchronized_feedback,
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
    ) -> io::Result<ControlConfig<PolicyMode>> {
        for body in self
            .modes
            .iter()
            .filter_map(|mode| mode.scope.body_joints.as_ref())
        {
            qualify_report_age(body.max_report_age)?;
        }
        let (control, ()) = self.configure(|device, modes| {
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
        control.validate(|_| unreachable!("G474 has no tracking policy"), dispatch)?;
        Ok(control)
    }
}

impl<InputMode, Device> Control<InputMode, Device> {
    fn configure<Policy, Extra>(
        self,
        convert: impl FnOnce(Device, Vec<InputMode>) -> (DeviceBinding, Vec<Mode<Policy>>, Extra),
    ) -> io::Result<(ControlConfig<Policy>, Extra)> {
        let mut sources = BTreeMap::new();
        for input in self.sources {
            let role = match input.role {
                Role::Independent => SourceRole::Independent,
                Role::SkillRuntime => SourceRole::SkillRuntime,
            };
            let source = Source {
                identity: input.identity,
                generation: input.generation,
                role,
                modes: input.modes,
            };
            if sources.insert(input.uid, source).is_some() {
                return Err(invalid("multiple sources use the same UID"));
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
