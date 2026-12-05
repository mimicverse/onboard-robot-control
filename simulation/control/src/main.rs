// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod fleet;
mod motion;
mod motion_witness;
mod observer;
mod plant;
mod snapshots;
mod substep_trace;

use onboard_hardware_sdk::joint::{Binding, Joint};
use onboard_robot_control_assembly as locomotion;
use onboard_robot_control_runtime::{
    BodyFeedback, FleetStopConfirmation, FleetTrackingPolicy, JointRange, RuntimeHost,
};
use rustix::thread::CpuSet;
use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    num::NonZeroUsize,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Hardware {
    scene: FrozenAsset,
    scenario: serde_json::Value,
    period: Duration,
    #[serde(skip_serializing)]
    robot_pose: Option<RobotPoseOutput>,
    #[serde(skip_serializing)]
    receipt_capacity: NonZeroUsize,
    joints: Vec<Axis>,
    initial_pose: FrozenAsset,
    #[serde(skip_serializing)]
    motion: Option<motion::Settings>,
    #[serde(skip_serializing)]
    observer_cpus: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    head_axes: Option<FrozenAsset>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FrozenAsset {
    #[serde(skip_serializing)]
    path: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RobotPoseOutput {
    socket_path: PathBuf,
    reader_uid: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Axis {
    id: u8,
    name: String,
    limits_rad: [f64; 2],
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Attitude {
    SameStep,
}

fn locomotion_mode<'a, P: std::borrow::Borrow<locomotion::LocomotionProfile>>(
    tracking: &'a FleetTrackingPolicy<P>,
) -> locomotion::LocomotionMode<'a> {
    locomotion::LocomotionMode {
        name: &tracking.name,
        period: tracking.period,
        slots: tracking.slots,
        profile: tracking.policy.borrow(),
    }
}

impl Hardware {
    fn qualify_stop(&self, stop: FleetStopConfirmation) -> io::Result<()> {
        let path = locomotion::installed_asset(&self.scene.path)?;
        let timestep = plant::frozen_timestep(&path, &self.scene.sha256, self.period)?;
        Self::qualify_stop_timestep(stop, timestep)
    }

    fn qualify_stop_timestep(stop: FleetStopConfirmation, timestep: Duration) -> io::Result<()> {
        if stop.max_sample_gap < timestep {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Fleet stop sample gap is shorter than the frozen MuJoCo timestep",
            ));
        }
        Ok(())
    }

    fn bind_mode_actuation<'a>(
        &mut self,
        policies: impl IntoIterator<Item = (&'a str, &'a locomotion::LocomotionProfile)>,
    ) -> io::Result<()> {
        let policies: BTreeMap<_, _> = policies.into_iter().collect();
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let Some(configured) = self.scenario.get_mut("mode_actuation") else {
            if policies
                .values()
                .any(|policy| policy.receiver_handoff_mode().is_some())
            {
                return Err(invalid("Receiver handoff requires mode actuation"));
            }
            return Ok(());
        };
        let modes = configured
            .as_object_mut()
            .ok_or_else(|| invalid("Invalid mode actuation"))?;
        if modes.is_empty()
            || modes.len() != policies.len()
            || !policies.keys().all(|name| modes.contains_key(*name))
        {
            return Err(invalid(
                "Mode actuation must configure every tracking mode exactly once",
            ));
        }
        for (name, policy) in &policies {
            let configured = modes
                .get_mut(*name)
                .and_then(serde_json::Value::as_object_mut)
                .ok_or_else(|| invalid("Invalid actuation for tracking mode"))?;
            if configured.contains_key("receiver_mode") {
                return Err(invalid(
                    "Mode actuation takes its receiver from the tracking policy",
                ));
            }
            if let Some(receiver) = policy.receiver_handoff_mode() {
                if receiver == *name || !policies.contains_key(receiver) {
                    return Err(invalid(
                        "Receiver handoff requires a distinct tracking mode",
                    ));
                }
                configured.insert("receiver_mode".into(), receiver.into());
            }
        }
        Ok(())
    }

    fn prepare(self) -> io::Result<(Self, Vec<(String, JointRange)>)> {
        let mut names = BTreeSet::new();
        let mut ids = BTreeSet::new();
        if self.joints.is_empty()
            || self.period.is_zero()
            || !self.joints.iter().all(|joint| {
                let [min, max] = joint.limits_rad;
                !joint.name.is_empty()
                    && names.insert(joint.name.clone())
                    && ids.insert(joint.id)
                    && min.is_finite()
                    && max.is_finite()
                    && min < max
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid MuJoCo axis binding or period",
            ));
        }
        if let Some(modes) = self
            .scenario
            .get("mode_actuation")
            .and_then(serde_json::Value::as_object)
        {
            let body = &self.joints[..self.locomotion_axis_count()?];
            for mode in modes.values() {
                if let Some(targets) = mode.get("entry_targets_rad") {
                    let covered = targets.as_object().is_some_and(|targets| {
                        targets.len() == body.len()
                            && body.iter().all(|joint| {
                                let [min, max] = joint.limits_rad;
                                targets
                                    .get(&joint.name)
                                    .and_then(serde_json::Value::as_f64)
                                    .is_some_and(|angle| (min..=max).contains(&angle))
                            })
                    });
                    if !covered {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "MuJoCo entry targets must cover the bounded locomotion scope",
                        ));
                    }
                }
            }
        }
        let ranges = self
            .joints
            .iter()
            .map(|joint| {
                let [min_rad, max_rad] = joint.limits_rad;
                (
                    joint.name.clone(),
                    JointRange {
                        device_id: joint.id,
                        min_rad,
                        max_rad,
                    },
                )
            })
            .collect();
        Ok((self, ranges))
    }

    fn locomotion_axis_count(&self) -> io::Result<usize> {
        self.joints
            .len()
            .checked_sub(if self.head_axes.is_some() { 3 } else { 0 })
            .filter(|&count| count > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Simulation has no locomotion axes",
                )
            })
    }

    fn open_plant(
        &self,
        robot_pose: Option<&RobotPoseOutput>,
        observer_cpus: Option<CpuSet>,
    ) -> io::Result<(plant::Plant, Option<plant::GroundPlane>)> {
        let initial_path = locomotion::installed_asset(&self.initial_pose.path)?;
        let scene_path = locomotion::installed_asset(&self.scene.path)?;
        let head = self
            .head_axes
            .as_ref()
            .map(|asset| -> io::Result<String> {
                use sha2::{Digest, Sha256};
                let data = fs::read(locomotion::installed_asset(&asset.path)?)?;
                if format!("{:x}", Sha256::digest(&data)) != asset.sha256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "The simulation head axes do not match the Profile",
                    ));
                }
                String::from_utf8(data).map_err(io::Error::other)
            })
            .transpose()?;
        let robot_pose = robot_pose
            .map(|output| {
                self.motion
                    .as_ref()
                    .map(|motion| {
                        (
                            output.socket_path.as_path(),
                            output.reader_uid,
                            motion.run_binding.as_str(),
                        )
                    })
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Robot pose requires the run binding",
                        )
                    })
            })
            .transpose()?;
        let plant = plant::Plant::open(
            &scene_path,
            &self.scene.sha256,
            &self.scenario,
            (&initial_path, &self.initial_pose.sha256),
            self.period,
            robot_pose,
            observer_cpus,
            head.as_deref(),
        )?;
        if !plant
            .joints
            .iter()
            .eq(self.joints.iter().map(|joint| &joint.name))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The configured axes do not match the frozen MuJoCo joint order",
            ));
        }
        if plant.joint_limits.len() != self.joints.len()
            || self
                .joints
                .iter()
                .zip(&plant.joint_limits)
                .any(|(axis, &[lo, hi])| {
                    let [min, max] = axis.limits_rad;
                    !(lo <= min && max <= hi)
                })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The configured limits exceed the MuJoCo joint ranges",
            ));
        }
        let ground = self
            .motion
            .as_ref()
            .and_then(|settings| settings.transition_ground_geom.as_deref())
            .map(|name| plant.ground_plane(name))
            .transpose()?;
        Ok((plant, ground))
    }

    fn open(
        self,
        body: BodyFeedback,
        deadline: std::time::Instant,
        observation_period: Duration,
        substep_trace: Option<PathBuf>,
    ) -> io::Result<(fleet::Fleet, Option<motion::Provider>)> {
        let observer_cpus = self
            .observer_cpus
            .as_deref()
            .map(observer::cpu_set)
            .transpose()?;
        let (plant, ground) = self.open_plant(self.robot_pose.as_ref(), observer_cpus)?;
        let locomotion_axis_count = self.locomotion_axis_count()?;
        let binding = Binding {
            joints: self
                .joints
                .into_iter()
                .map(|axis| Joint {
                    id: axis.id,
                    name: axis.name,
                    position_limits_rad: Some(axis.limits_rad),
                    identified: true,
                })
                .collect(),
        };
        let run_binding = self
            .motion
            .as_ref()
            .map(|settings| settings.run_binding.clone());
        let trace = substep_trace
            .map(|path| {
                let identity = run_binding.clone().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "The substep trace requires a motion binding",
                    )
                })?;
                substep_trace::SubstepTrace::new(
                    path,
                    identity,
                    self.scene.sha256.clone(),
                    self.initial_pose.sha256.clone(),
                    binding.joints[..locomotion_axis_count]
                        .iter()
                        .map(|axis| (axis.id, axis.name.clone()))
                        .collect(),
                )
            })
            .transpose()?;
        let source = if let Some(settings) = self.motion {
            let capture = Arc::new(motion::Capture::default());
            let provider = motion::Provider::start(
                settings,
                self.scene.sha256,
                binding.joints[..locomotion_axis_count]
                    .iter()
                    .map(|joint| joint.name.clone())
                    .collect(),
                self.period,
                plant.substeps,
                Arc::clone(&capture),
                observer_cpus,
                ground,
            )?;
            Some((capture, provider))
        } else {
            None
        };
        let (capture, provider) = source.unzip();
        let mut fleet = fleet::Fleet::new(
            plant,
            binding,
            (run_binding, deadline, observation_period),
            body,
            self.receipt_capacity,
            capture,
            observer_cpus,
        )?;
        if let Some(trace) = trace {
            fleet.enable_substep_trace(trace)?;
        }
        Ok((fleet, provider))
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args == ["check-motion-evidence"] {
        return locomotion::motion_qualification::check(
            io::stdin().lock(),
            io::stdout().lock(),
            locomotion::motion_qualification::RuntimeTarget::LinuxX86_64,
        );
    }
    if let [action, config_flag, config, mode_flag, mode] = args.as_slice()
        && let Some(action @ ("check-world" | "check-policy" | "describe-policy")) = action.to_str()
        && config_flag == "--config"
        && mode_flag == "--mode"
    {
        let mode = mode
            .to_str()
            .filter(|mode| !mode.is_empty())
            .ok_or(io::ErrorKind::InvalidInput)?;
        let mut selected = onboard_robot_control_runtime::fleet_policy::<
            Hardware,
            locomotion::LocomotionProfile,
            locomotion::Setup<Attitude>,
        >(&fs::read(config)?, mode)?;
        selected.fleet.bind_mode_actuation(
            std::iter::once((mode, &selected.policy)).chain(
                selected
                    .peers
                    .iter()
                    .map(|peer| (peer.name.as_str(), &peer.policy)),
            ),
        )?;
        let stop = selected.protection.stop_confirmation();
        if action == "check-world" {
            let (fleet, _) = selected.fleet.prepare()?;
            let (plant, _) = fleet.open_plant(None, None)?;
            return Hardware::qualify_stop_timestep(stop, plant.timestep);
        }
        let policy = selected.policy;
        selected.fleet.qualify_stop(stop)?;
        let setup = selected
            .policy_setup
            .ok_or_else(locomotion::missing_setup)?;
        if action == "describe-policy" {
            policy.describe(
                &setup,
                &selected.binding,
                mode,
                &selected.control_socket,
                selected.mode_index,
            );
            return Ok(());
        }
        let receipt_capacity = selected.fleet.receipt_capacity;
        let hardware = serde_json::to_value(&selected.fleet).map_err(io::Error::other)?;
        let locomotion_axis_count = selected.fleet.locomotion_axis_count()?;
        let (_, joints) = selected.fleet.prepare()?;
        let peers = selected
            .peers
            .iter()
            .map(locomotion_mode)
            .collect::<Vec<_>>();
        let policy = locomotion::LocomotionMode {
            name: mode,
            period: selected.period,
            slots: selected.slots,
            profile: &policy,
        };
        return locomotion::report_check(
            &selected.binding,
            mode,
            selected.period,
            selected.slots,
            receipt_capacity,
            policy.check(
                &peers,
                &setup,
                &joints[..locomotion_axis_count],
                &selected.protection,
                hardware,
            )?,
        );
    }
    let body = Cell::new(None);
    let fleet_layout = RefCell::new(Vec::new());
    let mut motion_provider = None;
    let substep_trace = env::var_os("ONBOARD_SIMULATION_SUBSTEP_TRACE").map(PathBuf::from);
    let capture_confirmation = substep_trace
        .is_some()
        .then_some(fleet::Fleet::capture_confirmation as _);
    RuntimeHost::command_line().run_fleet_with_mode_configuration(
        |hardware: &Hardware, reserved| {
            if hardware.motion.as_ref().is_some_and(|settings| {
                !settings.socket_path.is_absolute() || reserved.contains(&settings.socket_path)
            }) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "MuJoCo motion requires a distinct absolute socket path",
                ));
            }
            if let Some(output) = &hardware.robot_pose
                && (!output.socket_path.is_absolute()
                    || reserved.contains(&output.socket_path)
                    || hardware
                        .motion
                        .as_ref()
                        .is_some_and(|motion| motion.socket_path == output.socket_path))
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "MuJoCo robot pose requires a distinct absolute socket path",
                ));
            }
            Ok(())
        },
        |mut hardware: Hardware, stop, policies| {
            hardware.bind_mode_actuation(
                policies
                    .iter()
                    .map(|mode| (mode.name.as_str(), mode.policy)),
            )?;
            hardware.qualify_stop(stop)?;
            let observation_period = policies.iter().fold(hardware.period, |period, mode| {
                period.min(mode.policy.max_observation_age() / 2)
            });
            let locomotion_axis_count = hardware.locomotion_axis_count()?;
            let (fleet, joints) = hardware.prepare()?;
            fleet_layout.replace(joints[..locomotion_axis_count].to_vec());
            Ok(((fleet, observation_period), joints))
        },
        |(hardware, observation_period), deadline| {
            let feedback = body.take().ok_or_else(locomotion::missing_setup)?;
            let (fleet, provider) =
                hardware.open(feedback, deadline, observation_period, substep_trace)?;
            if std::time::Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            motion_provider = provider;
            Ok((fleet, fleet::Fleet::read_for_stop))
        },
        |policy: &locomotion::LocomotionProfile| (policy.reference_kind(), true),
        |setup: Option<locomotion::Setup<Attitude>>, deadline, policies| {
            let inputs = setup.ok_or_else(locomotion::missing_setup)?.prepare(
                deadline,
                |Attitude::SameStep, tolerance| {
                    let feedback = BodyFeedback::new(tolerance)?;
                    body.set(Some(feedback.clone()));
                    Ok(feedback)
                },
            )?;
            let layout = fleet_layout.take();
            let modes = policies.iter().map(locomotion_mode).collect::<Vec<_>>();
            let mut loaded = inputs.load_modes(&modes, &layout, deadline)?;
            Ok(move |name: &str, policy: locomotion::LocomotionProfile| {
                let walk = loaded.remove(name).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Locomotion mode was not loaded",
                    )
                })?;
                policy.prepare(&inputs, walk)
            })
        },
        (
            Some(fleet::Revocation::reset_cancel),
            Some(onboard_robot_control_runtime::FleetDynamics {
                select_mode: fleet::Fleet::select_mode,
                prepare_actuation: fleet::Fleet::prepare_actuation,
                verify_fresh_world: fleet::Fleet::verify_fresh_world,
                observations: fleet::Fleet::observations,
                refresh_standby_body: fleet::Fleet::refresh_standby_body,
                capture_confirmation,
            }),
        ),
    )
}
