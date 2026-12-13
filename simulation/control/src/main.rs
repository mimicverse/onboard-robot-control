// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod body;
mod motion;
mod motion_wire;
mod motion_witness;
mod observer;
mod plant;
mod snapshots;
mod substep_trace;

use onboard_hardware_sdk::joint::{Binding, Joint};
use onboard_robot_control_assembly as locomotion;
use onboard_robot_control_runtime::{
    BodyActuation, BodyAssembly, BodyFeedback, BodyPrepareContext, BodyStopConfirmation,
    BodyStopRead, BodyTrackingPolicy, JointRange, PolicyPreparer, PreparedBody, ReferenceKind,
    RuntimeHost, SimulationHooks,
};
use rustix::thread::CpuSet;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    num::NonZeroUsize,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    reset_poses: BTreeMap<String, ResetPoses>,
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

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum ResetPoses {
    One(FrozenAsset),
    Many(Vec<FrozenAsset>),
}

impl ResetPoses {
    fn assets(&self) -> &[FrozenAsset] {
        match self {
            Self::One(asset) => std::slice::from_ref(asset),
            Self::Many(assets) => assets,
        }
    }

    fn normalize(&mut self) -> io::Result<()> {
        if let Self::Many(assets) = self {
            // Qualification hashes the set of approved digests independently of input order.
            assets.sort_unstable_by(|a, b| a.sha256.cmp(&b.sha256));
            if assets.is_empty()
                || assets
                    .windows(2)
                    .any(|pair| pair[0].sha256 == pair[1].sha256)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Each reset mode requires one or more distinct pose digests",
                ));
            }
            if assets.len() == 1 {
                *self = Self::One(assets.pop().unwrap());
            }
        }
        Ok(())
    }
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
    tracking: &'a BodyTrackingPolicy<P>,
) -> locomotion::LocomotionMode<'a> {
    locomotion::LocomotionMode {
        name: &tracking.name,
        period: tracking.period,
        slots: tracking.slots,
        profile: tracking.policy.borrow(),
    }
}

impl Hardware {
    fn qualify_stop(&self, stop: BodyStopConfirmation) -> io::Result<()> {
        let path = locomotion::installed_asset(&self.scene.path)?;
        let timestep = plant::frozen_timestep(&path, &self.scene.sha256, self.period)?;
        Self::qualify_stop_timestep(stop, timestep)
    }

    fn qualify_stop_timestep(stop: BodyStopConfirmation, timestep: Duration) -> io::Result<()> {
        if stop.max_sample_gap < timestep {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Body stop sample gap is shorter than the frozen MuJoCo timestep",
            ));
        }
        Ok(())
    }

    fn bind_mode_actuation<'a>(
        &mut self,
        all_modes: &[String],
        policies: impl IntoIterator<Item = (&'a str, &'a locomotion::LocomotionProfile)>,
    ) -> io::Result<()> {
        let policies: BTreeMap<_, _> = policies.into_iter().collect();
        let all_mode_set: BTreeSet<&str> = all_modes.iter().map(String::as_str).collect();
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        for (mode, poses) in &mut self.reset_poses {
            if !policies.contains_key(mode.as_str()) {
                return Err(invalid("A reset pose requires a configured tracking mode"));
            }
            poses.normalize()?;
        }
        let default_kp = self
            .scenario
            .get("actuator")
            .and_then(|v| v.get("kp_gain"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && (v.fract() == 0.0) && (0.0..=254.0).contains(v))
            .map(|v| v.round() as i64);
        let default_kd = self
            .scenario
            .get("actuator")
            .and_then(|v| v.get("kd_gain"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && (v.fract() == 0.0) && (0.0..=254.0).contains(v))
            .map(|v| v.round() as i64);
        let default_vin = self
            .scenario
            .get("actuator")
            .and_then(|v| v.get("vin"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let default_delay = self
            .scenario
            .get("actuation_delay_steps")
            .and_then(|v| v.as_i64());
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
            || !modes
                .keys()
                .all(|name| all_mode_set.contains(name.as_str()))
            || !policies.keys().all(|name| modes.contains_key(*name))
        {
            return Err(invalid(
                "Mode actuation must configure every tracking mode and only declared modes",
            ));
        }
        // Materialize an explicit, complete, immutable actuation entry for every declared
        // non-tracking mode (e.g., single_joint) at bind time so runtime mode selection never
        // falls back to implicit state or inherits a prior mode's gains.
        for mode_name in all_modes {
            if modes.contains_key(mode_name) {
                continue;
            }
            let (Some(kp), Some(kd), Some(vin), Some(delay)) =
                (default_kp, default_kd, default_vin, default_delay)
            else {
                return Err(invalid(
                    "Default actuator settings are required to expand non-tracking mode actuation",
                ));
            };
            modes.insert(
                mode_name.clone(),
                serde_json::json!({
                    "kp_gain": kp,
                    "kd_gain": kd,
                    "delay_steps": delay,
                    "vin": vin,
                }),
            );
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

    fn verify_run_binding(&self, binding: &str) -> io::Result<()> {
        if self
            .motion
            .as_ref()
            .is_some_and(|settings| settings.run_binding != binding)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "MuJoCo motion evidence must use the Control run binding",
            ));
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
        robot_pose: Option<(&std::path::Path, u32, &str)>,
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
        let plant = plant::Plant::open(plant::PlantOpenConfig {
            scene: &scene_path,
            digest: &self.scene.sha256,
            scenario: &self.scenario,
            initial_path: &initial_path,
            initial_digest: &self.initial_pose.sha256,
            period: self.period,
            robot_pose,
            observer_cpus,
            head: head.as_deref(),
        })?;
        for (mode, poses) in &self.reset_poses {
            for asset in poses.assets() {
                let path = locomotion::installed_asset(&asset.path)?;
                plant.bind_reset_pose(mode, &path, &asset.sha256)?;
            }
        }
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
        body: Option<BodyFeedback>,
        run_binding: String,
        deadline: std::time::Instant,
        observation_period: Duration,
        feedback_limit_margin_rad: f64,
        substep_trace: Option<PathBuf>,
    ) -> io::Result<(body::Body, Option<motion::Provider>)> {
        let observer_cpus = self
            .observer_cpus
            .as_deref()
            .map(observer::cpu_set)
            .transpose()?;
        let robot_pose = self.robot_pose.as_ref().map(|output| {
            (
                output.socket_path.as_path(),
                output.reader_uid,
                run_binding.as_str(),
            )
        });
        let (plant, ground) = self.open_plant(robot_pose, observer_cpus)?;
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
        let trace = substep_trace
            .map(|path| {
                if self.motion.is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "The substep trace requires motion evidence",
                    ));
                }
                substep_trace::SubstepTrace::new(
                    path,
                    run_binding.clone(),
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
            let provider = motion::Provider::start(motion::ProviderConfig {
                settings,
                scene_sha256: self.scene.sha256,
                joints: binding.joints[..locomotion_axis_count]
                    .iter()
                    .map(|joint| joint.name.clone())
                    .collect(),
                period: self.period,
                substeps: plant.substeps,
                capture: Arc::clone(&capture),
                cpus: observer_cpus,
                ground,
            })?;
            Some((capture, provider))
        } else {
            None
        };
        let (capture, provider) = source.unzip();
        let mut body = body::Body::new(
            plant,
            binding,
            body,
            body::BodyInit {
                run_binding,
                startup_deadline: deadline,
                observation_period,
                feedback_limit_margin_rad,
                receipt_capacity: self.receipt_capacity,
                capture,
                observer_cpus,
            },
        )?;
        if let Some(trace) = trace {
            body.enable_substep_trace(trace)?;
        }
        Ok((body, provider))
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if let [action, config_flag, config, mode_flag, mode] = args.as_slice()
        && let Some(action @ ("check-world" | "check-policy" | "describe-policy")) = action.to_str()
        && config_flag == "--config"
        && mode_flag == "--mode"
    {
        let mode = mode
            .to_str()
            .filter(|mode| !mode.is_empty())
            .ok_or(io::ErrorKind::InvalidInput)?;
        let mut selected = onboard_robot_control_runtime::body_policy::<
            Hardware,
            locomotion::LocomotionProfile,
            locomotion::Setup<Attitude>,
        >(&fs::read(config)?, mode)?;
        selected.body.verify_run_binding(&selected.binding)?;
        selected.body.bind_mode_actuation(
            &selected.modes,
            std::iter::once((mode, &selected.policy)).chain(
                selected
                    .peers
                    .iter()
                    .map(|peer| (peer.name.as_str(), &peer.policy)),
            ),
        )?;
        let stop = selected.protection.stop_confirmation();
        if action == "check-world" {
            let (body, _) = selected.body.prepare()?;
            let (plant, _) = body.open_plant(None, None)?;
            return Hardware::qualify_stop_timestep(stop, plant.timestep);
        }
        let policy = selected.policy;
        selected.body.qualify_stop(stop)?;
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
        let receipt_capacity = selected.body.receipt_capacity;
        let hardware = serde_json::to_value(&selected.body).map_err(io::Error::other)?;
        let locomotion_axis_count = selected.body.locomotion_axis_count()?;
        let (_, joints) = selected.body.prepare()?;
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
    let substep_trace = env::var_os("ONBOARD_SIMULATION_SUBSTEP_TRACE").map(PathBuf::from);
    RuntimeHost::command_line()
        .allow_shared_role_uid()
        .run_body(SimulationAssembly {
            body: None,
            body_layout: Vec::new(),
            entry_policies: BTreeMap::new(),
            _motion_provider: None,
            substep_trace,
        })
}

struct PreparedSimulation {
    hardware: Hardware,
    binding: String,
    observation_period: Duration,
    feedback_limit_margin_rad: f64,
}

struct SimulationAssembly {
    body: Option<BodyFeedback>,
    body_layout: Vec<(String, JointRange)>,
    entry_policies: BTreeMap<String, Arc<locomotion::LocomotionPolicy>>,
    _motion_provider: Option<motion::Provider>,
    substep_trace: Option<PathBuf>,
}

impl BodyAssembly for SimulationAssembly {
    type Input = Hardware;
    type Prepared = PreparedSimulation;
    type Backend = body::Body;
    type Policy = locomotion::LocomotionProfile;
    type Setup = locomotion::Setup<Attitude>;
    type BodySource = onboard_robot_control_runtime::NoBodySource;

    fn validate_endpoints(hardware: &Hardware, reserved: &BTreeSet<PathBuf>) -> io::Result<()> {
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
    }

    fn prepare_body(
        &mut self,
        mut hardware: Hardware,
        context: BodyPrepareContext<'_, Self::Policy>,
    ) -> io::Result<PreparedBody<Self::Prepared>> {
        let BodyPrepareContext::Motion {
            binding,
            stop_confirmation,
            feedback_limit_margin_rad,
            modes,
            policies,
            ..
        } = context
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "MuJoCo simulation requires a motion Body authority",
            ));
        };
        hardware.verify_run_binding(binding)?;
        hardware.bind_mode_actuation(
            &modes,
            policies
                .iter()
                .map(|mode| (mode.name.as_str(), mode.policy)),
        )?;
        hardware.qualify_stop(stop_confirmation)?;
        let observation_period = policies.iter().fold(hardware.period, |period, mode| {
            period.min(mode.policy.max_observation_age() / 2)
        });
        let (body, joints) = hardware.prepare()?;
        if !policies.is_empty() {
            let locomotion_axis_count = body.locomotion_axis_count()?;
            self.body_layout = joints[..locomotion_axis_count].to_vec();
        }
        Ok(PreparedBody {
            hardware: PreparedSimulation {
                hardware: body,
                binding: binding.to_owned(),
                observation_period,
                feedback_limit_margin_rad,
            },
            joints,
        })
    }

    fn open_body(
        &mut self,
        prepared: Self::Prepared,
        deadline: Instant,
    ) -> io::Result<(Self::Backend, BodyStopRead<Self::Backend>)> {
        let (mut body, provider) = prepared.hardware.open(
            self.body.take(),
            prepared.binding,
            deadline,
            prepared.observation_period,
            prepared.feedback_limit_margin_rad,
            self.substep_trace.take(),
        )?;
        if Instant::now() >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        body.entry_policies = std::mem::take(&mut self.entry_policies);
        self._motion_provider = provider;
        Ok((body, body::Body::read_for_stop))
    }

    fn classify_policy(&self, policy: &Self::Policy) -> (ReferenceKind, bool) {
        (policy.reference_kind(), true)
    }

    fn prepare_policies(
        &mut self,
        setup: Option<Self::Setup>,
        deadline: Instant,
        policies: &[BodyTrackingPolicy<&Self::Policy>],
    ) -> io::Result<PolicyPreparer<Self::Policy>> {
        let inputs = setup.ok_or_else(locomotion::missing_setup)?.prepare(
            deadline,
            |Attitude::SameStep, tolerance| {
                let feedback = BodyFeedback::new(tolerance)?;
                self.body = Some(feedback.clone());
                Ok(feedback)
            },
        )?;
        let layout = std::mem::take(&mut self.body_layout);
        let modes = policies.iter().map(locomotion_mode).collect::<Vec<_>>();
        let mut loaded: BTreeMap<_, _> = inputs
            .load_modes(&modes, &layout, deadline)?
            .into_iter()
            .map(|(name, policy)| (name, Arc::new(policy)))
            .collect();
        self.entry_policies = loaded.clone();
        Ok(Box::new(
            move |name: &str, policy: locomotion::LocomotionProfile| {
                let walk = loaded.remove(name).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Locomotion mode was not loaded",
                    )
                })?;
                policy.prepare(&inputs, walk)
            },
        ))
    }

    fn body_actuation(&mut self) -> Option<Box<dyn BodyActuation<Self::Backend>>> {
        Some(Box::new(body::SimulationActuation))
    }

    fn simulation_hooks(&mut self) -> SimulationHooks<Self::Backend> {
        SimulationHooks {
            cancel_reset: Some(body::Revocation::reset_cancel),
            dynamics: Some(Box::new(body::SimulationDynamics {
                capture_confirmation: self.substep_trace.is_some(),
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_qualification_serialization_ignores_observer_cpus() {
        let make_hardware = |observer_cpus| Hardware {
            scene: FrozenAsset {
                path: PathBuf::from("/tmp/scene.xml"),
                sha256: "a".repeat(64),
            },
            scenario: serde_json::json!({ "actuator": "sampled_pd_motor" }),
            period: Duration::from_millis(20),
            robot_pose: None,
            receipt_capacity: NonZeroUsize::new(8).unwrap(),
            joints: vec![Axis {
                id: 1,
                name: "joint-1".into(),
                limits_rad: [-1.0, 1.0],
            }],
            initial_pose: FrozenAsset {
                path: PathBuf::from("/tmp/initial.json"),
                sha256: "b".repeat(64),
            },
            reset_poses: BTreeMap::new(),
            motion: None,
            observer_cpus,
            head_axes: None,
        };
        let without_cpus = serde_json::to_vec(&make_hardware(None)).unwrap();
        let with_cpus = serde_json::to_vec(&make_hardware(Some(vec![0, 1]))).unwrap();
        assert_eq!(without_cpus, with_cpus);
        assert!(
            !std::str::from_utf8(&with_cpus)
                .unwrap()
                .contains("observer_cpus")
        );
    }
}
