// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use onboard_robot_control_locomotion::{
    ACTIONS, Joint, JointGoalRange, Runtime, SettlingLimits, TransitionDirection, TransitionLimits,
    TransitionSource,
};
pub use onboard_robot_control_locomotion::{
    EntryGate, EntryPoseSpec, EntryPosesFile, EntryReport, LocomotionPolicy,
    SelfContainedTransition,
};
use onboard_robot_control_runtime::{
    BodyFeedback, BodyObservationLimits, BodyPolicy, BodyProtection, JointRange,
    LocomotionReference, PolicyEvaluation, ReferenceKind, WalkAcceleration,
};
use onboard_robot_control_sdk::{ControlPolicy, TransitionSchedule};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs, io,
    num::{NonZeroU32, NonZeroUsize},
    ops::RangeInclusive,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Deserialize, Serialize)]
pub struct LocomotionProfile {
    #[serde(skip_serializing)]
    model: PathBuf,
    #[serde(skip_serializing)]
    manifest: PathBuf,
    joints: [JointMapping; ACTIONS],
    inference_threads: NonZeroUsize,
    max_observation_age: Duration,
    max_observation_span: Duration,
    submission_budget: Duration,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    imu_median_filter: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    reject_out_of_bounds_action: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    terminal: Option<TerminalProfile>,
    #[serde(flatten)]
    command: CommandProfile,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EntryGateProfile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    poses: Option<Vec<EntryPoseSpec>>,
    #[serde(default, skip_serializing)]
    poses_file: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    first_pose_only: bool,
    max_joint_error_rad: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    joint_rmse_rad: Option<f64>,
    gravity_error_rad: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    angular_speed_rad_per_s: Option<f64>,
}

impl EntryGateProfile {
    fn resolve(&self) -> io::Result<(EntryGate, Option<String>)> {
        let (poses, poses_file_sha256) = match (&self.poses, &self.poses_file) {
            (Some(poses), None) => (poses.clone(), None),
            (None, Some(path)) => {
                let installed = installed_asset(path)?;
                let bytes = fs::read(&installed)?;
                let digest = format!("{:x}", Sha256::digest(&bytes));
                let file: EntryPosesFile = serde_json::from_slice(&bytes)?;
                file.validate()?;
                (file.poses, Some(digest))
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Entry gate requires exactly one of inline poses or poses_file",
                ));
            }
        };
        Ok((
            EntryGate {
                poses,
                first_pose_only: self.first_pose_only,
                max_joint_error_rad: self.max_joint_error_rad,
                joint_rmse_rad: self.joint_rmse_rad,
                gravity_error_rad: self.gravity_error_rad,
                angular_speed_rad_per_s: self.angular_speed_rad_per_s,
            },
            poses_file_sha256,
        ))
    }
}

#[derive(Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
enum CommandProfile {
    Velocity(#[serde(deserialize_with = "VelocityProfile::qualified")] VelocityProfile),
    TrajectoryTransition {
        transition: TransitionProfile,
    },
    SelfContainedTransition {
        entry: EntryGateProfile,
        transition: SelfContainedTransitionProfile,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct VelocityProfile {
    forward_m_per_s: [f64; 2],
    lateral_m_per_s: [f64; 2],
    yaw_rad_per_s: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    manual_acceleration: Option<WalkAcceleration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min_home_gravity_alignment: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    home_ramp: Option<HomeRampProfile>,
    entry: EntryGateProfile,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SelfContainedTransitionProfile {
    tracking_angular_speed_rad_per_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_projected_gravity: Option<[f64; 3]>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HomeRampProfile {
    duration: Duration,
    bypass_error_rad: f64,
}

impl VelocityProfile {
    fn bounds(&self) -> [RangeInclusive<f64>; 3] {
        [
            self.forward_m_per_s,
            self.lateral_m_per_s,
            self.yaw_rad_per_s,
        ]
        .map(|[minimum, maximum]| minimum..=maximum)
    }

    fn qualified<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let profile = Self::deserialize(deserializer)?;
        if profile
            .manual_acceleration
            .is_some_and(|rate| !rate.qualifies_for(profile.bounds().each_ref()))
        {
            return Err(serde::de::Error::custom(
                "Manual Walk acceleration requires finite positive rates and velocity ranges containing zero",
            ));
        }
        Ok(profile)
    }
}

#[cfg(test)]
#[test]
fn velocity_profile_records_only_qualified_optional_acceleration() {
    let mut profile = serde_json::json!({
        "forward_m_per_s": [0.0, 0.4],
        "lateral_m_per_s": [-0.005, 0.005],
        "yaw_rad_per_s": [-0.25, 0.25],
        "entry": {
            "poses": [{"projected_gravity": [0.0, 0.0, -1.0]}],
            "gravity_error_rad": 0.1,
            "max_joint_error_rad": 0.2,
            "angular_speed_rad_per_s": 0.3,
        },
    });
    let unbounded: CommandProfile = serde_json::from_value(profile.clone()).unwrap();
    assert_eq!(serde_json::to_value(unbounded).unwrap(), profile);

    profile["manual_acceleration"] = serde_json::json!({
        "forward_m_per_s2": 0.1,
        "lateral_m_per_s2": 0.05,
        "yaw_rad_per_s2": 0.25,
    });
    let qualified: CommandProfile = serde_json::from_value(profile.clone()).unwrap();
    assert_eq!(serde_json::to_value(qualified).unwrap(), profile);
    let mut invalid_rate = profile.clone();
    invalid_rate["manual_acceleration"]["lateral_m_per_s2"] = 0.0.into();
    assert!(serde_json::from_value::<CommandProfile>(invalid_rate).is_err());
    profile["forward_m_per_s"] = serde_json::json!([0.2, 0.4]);
    assert!(serde_json::from_value::<CommandProfile>(profile.clone()).is_err());
    profile
        .as_object_mut()
        .unwrap()
        .remove("manual_acceleration");
    assert!(serde_json::from_value::<CommandProfile>(profile.clone()).is_ok());

    for legacy in ["delay_actor_body_one_tick", "delay_joint_velocity_one_tick"] {
        let mut with_legacy = profile.clone();
        with_legacy[legacy] = serde_json::json!(true);
        assert!(serde_json::from_value::<CommandProfile>(with_legacy).is_err());

        let transition = serde_json::json!({
            "transition": {
                "reference": "payload/models/transitions/reference.json",
                "direction": "bipedal_to_quadrupedal",
                "limits": {
                    "min_base_height_m": 0.1,
                    "max_base_height_m": 0.8,
                    "gravity_error_rad": 0.5,
                    "entry_joint_error_rad": 0.2,
                    "tracking_angular_speed_rad_per_s": 5.0,
                },
                legacy: true,
            }
        });
        assert!(serde_json::from_value::<CommandProfile>(transition).is_err());
    }

    // Legacy WalkEntry flat schema (without poses / max_joint_error_rad) must be rejected.
    let mut legacy_entry = profile.clone();
    legacy_entry["entry"] = serde_json::json!({
        "projected_gravity": [0.0, 0.0, -1.0],
        "gravity_error_rad": 0.1,
        "joint_error_rad": 0.2,
        "angular_speed_rad_per_s": 0.3,
    });
    assert!(serde_json::from_value::<CommandProfile>(legacy_entry).is_err());

    // Self-contained zero-command posture transition deserializes cleanly.
    let self_contained = serde_json::json!({
        "entry": {
            "poses_file": "payload/models/recovery/entry_poses.json",
            "max_joint_error_rad": 0.20,
            "joint_rmse_rad": 0.10,
            "gravity_error_rad": 0.175,
        },
        "transition": {
            "tracking_angular_speed_rad_per_s": 8.0,
            "target_projected_gravity": [0.53, 0.0, -0.848],
        },
    });
    assert!(serde_json::from_value::<CommandProfile>(self_contained).is_ok());

    // Legacy bipedal_joint_error_rad in ReceiverHandoff must be rejected.
    let legacy_handoff = serde_json::json!({
        "kind": "receiver_handoff",
        "receiver_mode": "walk",
        "duration": {"secs": 0, "nanos": 400000000},
        "settling": {
            "stable_for": {"secs": 0, "nanos": 200000000},
            "readiness_timeout": {"secs": 1, "nanos": 0},
            "max_sample_gap": {"secs": 0, "nanos": 100000000},
            "stable_sample_gap": {"secs": 0, "nanos": 40000000},
            "gravity_error_rad": 0.1,
            "angular_speed_rad_per_s": 0.5,
        },
        "bipedal_joint_error_rad": 0.35,
    });
    assert!(serde_json::from_value::<TerminalProfile>(legacy_handoff).is_err());
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TransitionProfile {
    #[serde(skip_serializing)]
    reference: PathBuf,
    direction: TransitionDirection,
    limits: TransitionLimits,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct JointMapping {
    model_joint: String,
    body_joint: String,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum TerminalProfile {
    FixedPose {
        receiver_mode: String,
        duration: Duration,
        compensation: f64,
    },
    EndpointHold {
        settling: SettlingLimits,
    },
    ReceiverHandoff {
        receiver_mode: String,
        duration: Duration,
        settling: SettlingLimits,
        handoff_joint_error_rad: f64,
    },
}

pub struct LocomotionMode<'a> {
    pub name: &'a str,
    pub period: Duration,
    pub slots: NonZeroU32,
    pub profile: &'a LocomotionProfile,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setup<Attitude> {
    runtime: PathBuf,
    attitude: Attitude,
    gravity_norm_tolerance: f64,
}

pub struct RunInputs {
    runtime: Runtime,
    body: BodyFeedback,
}

impl RunInputs {
    pub fn load_modes(
        &self,
        modes: &[LocomotionMode<'_>],
        joints: &[(String, JointRange)],
        deadline: Instant,
    ) -> io::Result<BTreeMap<String, LocomotionPolicy>> {
        let mut loaded = BTreeMap::new();
        for mode in modes {
            if Instant::now() >= deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let (mut policy, _) = mode.profile.load(&self.runtime, joints, mode.period)?;
            mode.bind_motion_phases(&mut policy)?;
            if loaded.insert(mode.name.to_owned(), policy).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Duplicate locomotion mode",
                ));
            }
        }
        for mode in modes {
            if let Some(receiver) = mode.receiver(modes)? {
                let mut policy = loaded.remove(mode.name).expect("loaded locomotion mode");
                mode.bind_receiver(&mut policy, &loaded[receiver.name])?;
                loaded.insert(mode.name.to_owned(), policy);
            }
        }
        Ok(loaded)
    }
}

pub struct CheckedPolicy<'a> {
    model_sha256: String,
    motion_protection_sha256: String,
    runtime_sha256: String,
    transition_schedule: Option<TransitionSchedule>,
    assets: CheckedAssets<'a>,
}

#[derive(Serialize)]
struct CheckedAssets<'a> {
    model: &'a Path,
    manifest: &'a Path,
    runtime: &'a Path,
    #[serde(skip_serializing_if = "Option::is_none")]
    transition: Option<CheckedTransition<'a>>,
}

#[derive(Serialize)]
struct CheckedTransition<'a> {
    reference: &'a Path,
    direction: &'static str,
}

impl<Attitude> Setup<Attitude> {
    fn open_runtime(&self) -> io::Result<Runtime> {
        Runtime::open(&installed_asset(&self.runtime)?)
    }

    pub fn prepare(
        self,
        deadline: Instant,
        connect: impl FnOnce(Attitude, f64) -> io::Result<BodyFeedback>,
    ) -> io::Result<RunInputs> {
        let runtime = self.open_runtime()?;
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Locomotion setup exceeded startup budget",
            ));
        }
        let body = connect(self.attitude, self.gravity_norm_tolerance)?;
        Ok(RunInputs { runtime, body })
    }
}

pub fn missing_setup() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "Locomotion requires control.device.policy_setup",
    )
}

impl LocomotionProfile {
    pub fn max_observation_age(&self) -> Duration {
        self.max_observation_age
    }

    /// The receiving policy whose actuator settings must be supported at runtime.
    pub fn receiver_handoff_mode(&self) -> Option<&str> {
        match &self.terminal {
            Some(TerminalProfile::ReceiverHandoff { receiver_mode, .. }) => Some(receiver_mode),
            _ => None,
        }
    }

    /// Observation limits and time reserved for submission in a locomotion slot.
    pub fn tracking_budgets(&self) -> (Duration, Duration, Duration) {
        (
            self.max_observation_age,
            self.max_observation_span,
            self.submission_budget,
        )
    }

    pub fn reference_kind(&self) -> ReferenceKind {
        match self.command {
            CommandProfile::Velocity(_) => ReferenceKind::Walk,
            CommandProfile::TrajectoryTransition { .. }
            | CommandProfile::SelfContainedTransition { .. } => ReferenceKind::Transition,
        }
    }

    pub fn describe<Attitude>(
        &self,
        setup: &Setup<Attitude>,
        binding: &str,
        mode: &str,
        socket: &Path,
        mode_index: usize,
    ) {
        let field =
            |key| serde_json::json!(["control", "modes", mode_index, "tracking", "policy", key]);
        println!(
            "{}",
            serde_json::json!({
                "binding": binding, "mode": mode, "runtime": setup.runtime,
                "control_socket": socket,
                "model": {"path": self.model, "field": field("model")},
                "manifest": {"path": self.manifest, "field": field("manifest")},
            }),
        );
    }

    fn load(
        &self,
        runtime: &Runtime,
        joints: &[(String, JointRange)],
        period: Duration,
    ) -> io::Result<(LocomotionPolicy, Option<String>)> {
        let model = installed_asset(&self.model)?;
        let manifest = installed_asset(&self.manifest)?;
        let mapping = self.joints.each_ref().map(|joint| Joint {
            model_joint: &joint.model_joint,
            body_joint: &joint.body_joint,
        });
        let joints: &[(String, JointRange); ACTIONS] = joints.try_into().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Locomotion requires exactly {ACTIONS} prepared body joints"),
            )
        })?;
        let ranges = joints.each_ref().map(|(name, range)| JointGoalRange {
            body_joint: name,
            limits_rad: [range.min_rad, range.max_rad],
        });
        let (policy, entry_poses_sha256) = match &self.command {
            CommandProfile::Velocity(profile) => {
                let (entry, poses_sha) = profile.entry.resolve()?;
                let policy =
                    runtime.load(&model, &manifest, entry, &mapping, self.inference_threads)?;
                (policy, poses_sha)
            }
            CommandProfile::TrajectoryTransition { transition } => {
                let policy = runtime.load_transition(
                    &model,
                    &manifest,
                    TransitionSource {
                        reference: &installed_asset(&transition.reference)?,
                        direction: transition.direction,
                        limits: transition.limits,
                    },
                    &mapping,
                    self.inference_threads,
                )?;
                (policy, None)
            }
            CommandProfile::SelfContainedTransition { entry, transition } => {
                let (entry_gate, poses_sha) = entry.resolve()?;
                let policy = runtime.load_self_contained_transition(
                    &model,
                    &manifest,
                    SelfContainedTransition {
                        period,
                        tracking_angular_speed_rad_per_s: transition
                            .tracking_angular_speed_rad_per_s,
                        target_projected_gravity: transition.target_projected_gravity,
                    },
                    entry_gate,
                    &mapping,
                    self.inference_threads,
                )?;
                (policy, poses_sha)
            }
        };
        let policy = policy
            .with_imu_median_filter(self.imu_median_filter)
            .with_reject_out_of_bounds_action(self.reject_out_of_bounds_action)
            .with_goal_ranges(&ranges)?;
        Ok((policy, entry_poses_sha256))
    }

    pub fn prepare(
        self,
        inputs: &RunInputs,
        policy: impl Into<Arc<LocomotionPolicy>>,
    ) -> io::Result<BodyPolicy> {
        let evaluator = policy.into();
        let snapshot_words = evaluator.snapshot_words();
        let state = Arc::clone(&evaluator);
        let (reference, acceleration) = match self.command {
            CommandProfile::Velocity(profile) => {
                let [forward_m_per_s, lateral_m_per_s, yaw_rad_per_s] = profile.bounds();
                (
                    LocomotionReference::Walk {
                        forward_m_per_s,
                        lateral_m_per_s,
                        yaw_rad_per_s,
                    },
                    profile.manual_acceleration,
                )
            }
            CommandProfile::TrajectoryTransition { .. }
            | CommandProfile::SelfContainedTransition { .. } => {
                (LocomotionReference::Transition, None)
            }
        };
        let policy = BodyPolicy::locomotion(
            PolicyEvaluation {
                evaluator,
                new_state: Some(Box::new(move || state.new_state())),
                snapshot_words,
                action_words: ACTIONS,
            },
            reference,
            &inputs.body,
            BodyObservationLimits {
                max_age: self.max_observation_age,
                max_span: self.max_observation_span,
            },
            self.submission_budget,
        );
        match acceleration {
            Some(acceleration) => policy.with_manual_walk_acceleration(acceleration),
            None => Ok(policy),
        }
    }
}

impl<'a> LocomotionMode<'a> {
    fn bind_motion_phases(&self, policy: &mut LocomotionPolicy) -> io::Result<()> {
        if let CommandProfile::Velocity(velocity) = &self.profile.command {
            let alignment = velocity.min_home_gravity_alignment.unwrap_or(0.5);
            policy.bind_velocity_orientation(alignment)?;
            if let Some(ramp) = &velocity.home_ramp {
                policy.bind_home_ramp(self.period, ramp.duration, ramp.bypass_error_rad)?;
            }
        }
        if matches!(
            self.profile.command,
            CommandProfile::SelfContainedTransition { .. }
        ) && !matches!(
            self.profile.terminal,
            Some(TerminalProfile::EndpointHold { .. })
        ) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Self-contained posture transitions require terminal.kind = endpoint_hold",
            ));
        }
        if let Some(TerminalProfile::EndpointHold { settling }) = &self.profile.terminal {
            policy.bind_endpoint_hold(*settling)?;
        }
        if matches!(
            self.profile.command,
            CommandProfile::TrajectoryTransition { .. }
                | CommandProfile::SelfContainedTransition { .. }
        ) {
            let Some(schedule) = policy.transition_schedule() else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Posture transition policy has no qualified schedule",
                ));
            };
            if schedule.period != self.period || schedule.slots > self.slots {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Posture transition schedule exceeds or differs from the mode tracking grid",
                ));
            }
        }
        Ok(())
    }

    fn receiver<'m>(&self, modes: &'m [Self]) -> io::Result<Option<&'m Self>> {
        let name = match &self.profile.terminal {
            Some(
                TerminalProfile::FixedPose { receiver_mode, .. }
                | TerminalProfile::ReceiverHandoff { receiver_mode, .. },
            ) => receiver_mode,
            _ => return Ok(None),
        };
        let mut matches = modes.iter().filter(|mode| mode.name == name.as_str());
        let receiver = matches.next().filter(|mode| mode.name != self.name);
        match (receiver, matches.next()) {
            (Some(receiver), None) => Ok(Some(receiver)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Terminal locomotion requires a distinct, uniquely named receiving mode",
            )),
        }
    }

    fn bind_receiver(
        &self,
        policy: &mut LocomotionPolicy,
        receiver: &LocomotionPolicy,
    ) -> io::Result<()> {
        match &self.profile.terminal {
            Some(TerminalProfile::FixedPose {
                duration,
                compensation,
                ..
            }) => policy.bind_terminal(receiver, self.period, self.slots, *duration, *compensation),
            Some(TerminalProfile::ReceiverHandoff {
                duration,
                settling,
                handoff_joint_error_rad,
                ..
            }) => policy.bind_receiver_handoff(
                receiver,
                *duration,
                *settling,
                *handoff_joint_error_rad,
            ),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The terminal rule does not accept a receiving policy",
            )),
        }
    }

    pub fn check<Attitude>(
        &'a self,
        peers: &[LocomotionMode<'_>],
        setup: &'a Setup<Attitude>,
        joints: &[(String, JointRange)],
        protection: &BodyProtection,
        hardware: serde_json::Value,
    ) -> io::Result<CheckedPolicy<'a>> {
        let runtime = installed_asset(&setup.runtime)?;
        let runtime_sha256 = file_digest(&runtime)?;
        let runtime = Runtime::open(&runtime)?;
        let profile = self.profile;
        let (mut walk, entry_poses_sha256) = profile.load(&runtime, joints, self.period)?;
        self.bind_motion_phases(&mut walk)?;
        let names = joints
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        let model_sha256 = walk
            .model_sha256()
            .map(str::to_owned)
            .ok_or_else(|| io::Error::other("the loaded locomotion policy has no model digest"))?;
        // The serialized settings omit local paths and the available receipt capacity.
        // The approval compares asset identities and checks receipt sufficiency separately.
        let mut settings = serde_json::json!({
            "control": protection,
            "hardware": hardware,
            "policy": profile,
            "delay_actor_body_one_tick": walk.delay_actor_body_one_tick(),
            "delay_joint_velocity_one_tick": walk.delay_joint_velocity_one_tick(),
            "gravity_norm_tolerance": setup.gravity_norm_tolerance,
            "onnx_runtime_sha256": runtime_sha256,
        });
        if let Some(poses_sha) = entry_poses_sha256 {
            settings["entry_poses_sha256"] = serde_json::json!(poses_sha);
        }
        if let Some(receiver) = self.receiver(peers)? {
            let (mut receiving, receiver_poses_sha) =
                receiver.profile.load(&runtime, joints, receiver.period)?;
            receiver.bind_motion_phases(&mut receiving)?;
            self.bind_receiver(&mut walk, &receiving)?;
            let reference_sha256 = match &receiver.profile.command {
                CommandProfile::TrajectoryTransition { transition } => {
                    Some(file_digest(&installed_asset(&transition.reference)?)?)
                }
                CommandProfile::Velocity(_) | CommandProfile::SelfContainedTransition { .. } => {
                    None
                }
            };
            let mut receiver_settings = serde_json::json!({
                "profile": receiver.profile,
                "delay_actor_body_one_tick": receiving.delay_actor_body_one_tick(),
                "delay_joint_velocity_one_tick": receiving.delay_joint_velocity_one_tick(),
                "model_sha256": receiving.model_sha256()
                    .ok_or_else(|| io::Error::other("The receiving policy has no model digest"))?,
                "manifest_sha256": file_digest(&installed_asset(&receiver.profile.manifest)?)?,
                "reference_sha256": reference_sha256,
            });
            if let Some(poses_sha) = receiver_poses_sha {
                receiver_settings["entry_poses_sha256"] = serde_json::json!(poses_sha);
            }
            settings["terminal_receiver"] = receiver_settings;
        }
        walk.validate_layout(&names, walk.snapshot_words(), ACTIONS)?;
        let bytes = serde_json::to_vec(&settings).map_err(io::Error::other)?;
        Ok(CheckedPolicy {
            model_sha256,
            motion_protection_sha256: format!("{:x}", Sha256::digest(bytes)),
            runtime_sha256,
            transition_schedule: walk.transition_schedule(),
            assets: CheckedAssets {
                model: &profile.model,
                manifest: &profile.manifest,
                runtime: &setup.runtime,
                transition: match &profile.command {
                    CommandProfile::TrajectoryTransition { transition } => {
                        Some(CheckedTransition {
                            reference: &transition.reference,
                            direction: match transition.direction {
                                TransitionDirection::BipedalToQuadrupedal => {
                                    "bipedal_to_quadrupedal"
                                }
                                TransitionDirection::QuadrupedalToBipedal => {
                                    "quadrupedal_to_bipedal"
                                }
                            },
                        })
                    }
                    CommandProfile::Velocity(_)
                    | CommandProfile::SelfContainedTransition { .. } => None,
                },
            },
        })
    }
}

fn file_digest(path: &Path) -> io::Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

pub fn report_check(
    binding: &str,
    mode: &str,
    period: Duration,
    slots: NonZeroU32,
    receipt_capacity: NonZeroUsize,
    policy: CheckedPolicy<'_>,
) -> io::Result<()> {
    let grid = |period: Duration, slots| {
        let period_ns = u64::try_from(period.as_nanos()).map_err(io::Error::other)?;
        Ok::<_, io::Error>(serde_json::json!({"period_ns": period_ns, "slots": slots}))
    };
    let mut report = serde_json::json!({
        "binding": binding, "mode": mode, "model_sha256": policy.model_sha256,
        "motion_protection_sha256": policy.motion_protection_sha256,
        "runtime_sha256": policy.runtime_sha256,
        "assets": policy.assets,
        "tracking_grid": grid(period, slots)?,
        "receipt_capacity": receipt_capacity,
    });
    if let Some(schedule) = policy.transition_schedule {
        report["transition_grid"] = grid(schedule.period, schedule.slots)?;
    }
    println!("{report}");
    Ok(())
}

pub fn installed_asset(path: &Path) -> io::Result<PathBuf> {
    let rejected = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Policy input must be an installed payload file: {}",
                path.display()
            ),
        )
    };
    let member = path.strip_prefix("payload").map_err(|_| rejected())?;
    if member.as_os_str().is_empty()
        || !member
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(rejected());
    }
    // The managed launch has checked the payload's exact member set and digests.
    let root = env::current_dir()?.join("payload").canonicalize()?;
    let expected = root.join(member);
    if expected.canonicalize()? != expected || !expected.is_file() {
        return Err(rejected());
    }
    Ok(expected)
}
