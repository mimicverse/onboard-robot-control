// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

#[path = "../body_fixture.rs"]
mod body_fixture;
#[path = "../fleet.rs"]
mod fleet;

use onboard_board_control::hd1910::{Fleet, FleetConfig};
use onboard_robot_control_locomotion::{
    ACTIONS, Joint, JointGoalRange, OBSERVATIONS, Runtime, TransitionDirection, TransitionLimits,
    TransitionSource, WalkEntry,
};
use onboard_robot_control_runtime::{
    BodyFeedback, BodyObservationLimits, FleetPolicy, JointPositionCondition, JointRange,
    LocomotionReference, MissingCandidate, PolicyEvaluation, PrefixEvidence, RuntimeHost,
    RuntimeShutdown,
};
use onboard_robot_control_sdk::{
    ControlPolicy, FragmentOutput, PolicyReference, PolicySnapshot, PrefixRequirement,
};
use serde::Deserialize;
use std::{
    cell::RefCell,
    collections::BTreeSet,
    io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct FixtureFleet {
    buses: Vec<Bus>,
    receipt_capacity: NonZeroUsize,
    prepare_delay: Option<Duration>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct FixturePolicySetup {
    #[serde(skip_serializing_if = "Option::is_none")]
    identity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    walk: Option<FixtureWalkSetup>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct FixtureWalkSetup {
    runtime: PathBuf,
    sample_directory: PathBuf,
    gravity_norm_tolerance: f64,
}

#[derive(Deserialize)]
struct Bus {
    endpoint: PathBuf,
    read_groups: [Group; 1],
    qualification: Option<FixtureBusQualification>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureBusQualification {
    baud: u32,
    reply_bound: Duration,
    adoption_bound: Duration,
}

#[derive(Deserialize)]
struct Group {
    motors: Vec<Axis>,
}

#[derive(Deserialize)]
struct Axis {
    id: u8,
    joint: String,
    control_limits_rad: [f64; 2],
    calibrated_limits_rad: Option<[f64; 2]>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FixturePolicy {
    Walk(Box<WalkProfile>),
    JointReference(JointReference),
    BodyReadiness(BodyReadiness),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyReadiness {
    body_source_directory: PathBuf,
}

impl ControlPolicy for BodyReadiness {
    fn evaluate(&self, _: PolicySnapshot<'_>, _: &mut FragmentOutput<'_>) -> io::Result<()> {
        Err(io::Error::other(
            "readiness fixture does not evaluate motion",
        ))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointReference {
    #[serde(default)]
    uses_setup: bool,
    layout: Vec<String>,
    prefix_joint: String,
    submission_budget: Duration,
}

impl FixturePolicy {
    fn prepare(
        self,
        walk_setup: Option<&(Runtime, BodyFeedback)>,
        fleet_joints: &[(String, JointRange)],
    ) -> io::Result<FleetPolicy> {
        match self {
            Self::Walk(walk) => {
                let (runtime, body) =
                    walk_setup.ok_or_else(|| io::Error::other("missing fixture Walk setup"))?;
                walk.prepare(runtime, body, fleet_joints)
            }
            Self::JointReference(policy) => {
                let joints = [(
                    policy.prefix_joint.clone(),
                    JointPositionCondition {
                        range_rad: [-0.125, 0.125],
                        max_motion_rad_per_s: 0.0,
                    },
                )]
                .into_iter()
                .collect();
                let submission_budget = policy.submission_budget;
                Ok(FleetPolicy::positions(
                    PolicyEvaluation {
                        evaluator: Arc::new(policy),
                        new_state: None,
                        snapshot_words: 0,
                        action_words: 0,
                    },
                    NonZeroUsize::MIN,
                    NonZeroUsize::MIN,
                    PrefixEvidence::JointPositions {
                        valid_for: Duration::from_secs(1),
                        joints,
                    },
                    MissingCandidate::HoldObserved,
                    submission_budget,
                ))
            }
            Self::BodyReadiness(policy) => {
                let body = BodyFeedback::new(0.001)?;
                let publisher = body.clone();
                body_fixture::start(&policy.body_source_directory, move |sample| {
                    publisher.publish(sample)
                })?;
                Ok(FleetPolicy::locomotion(
                    PolicyEvaluation {
                        evaluator: Arc::new(policy),
                        new_state: None,
                        snapshot_words: 0,
                        action_words: 1,
                    },
                    LocomotionReference::Walk {
                        forward_m_per_s: -0.4..=0.4,
                        lateral_m_per_s: -0.2..=0.2,
                        yaw_rad_per_s: -0.3..=0.3,
                    },
                    &body,
                    BodyObservationLimits {
                        max_age: Duration::from_millis(540),
                        max_span: Duration::from_millis(200),
                    },
                    Duration::from_millis(220),
                ))
            }
        }
    }
}

impl ControlPolicy for JointReference {
    fn validate_layout(&self, joints: &[&str], _: usize, _: usize) -> io::Result<()> {
        if joints
            .iter()
            .copied()
            .eq(self.layout.iter().map(String::as_str))
        {
            Ok(())
        } else {
            Err(io::Error::other("fixture policy joint order differs"))
        }
    }

    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let observation = snapshot.observation;
        let PolicyReference::Positions(reference) = observation.reference else {
            unreachable!();
        };
        let step = output.step(0).unwrap();
        let feedback = observation.feedback;
        assert_eq!(feedback.joint_count(), self.layout.len());
        assert!(feedback.sample(self.layout.len()).is_none());
        assert_eq!(step.positions_rad.len(), self.layout.len());
        for (index, joint) in self.layout.iter().enumerate() {
            assert_eq!(feedback.sample(index).unwrap().joint, joint);
            step.positions_rad[index] = reference.iter().find(|p| &p.joint == joint).unwrap().rad;
        }
        if step.positions_rad.iter().any(|position| *position != 0.0) {
            step.control.prefix = Some(PrefixRequirement::ObservedState);
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WalkProfile {
    model: PathBuf,
    manifest: PathBuf,
    joints: [JointMapping; ACTIONS],
    inference_threads: NonZeroUsize,
    forward_m_per_s: [f64; 2],
    lateral_m_per_s: [f64; 2],
    yaw_rad_per_s: [f64; 2],
    max_observation_age: Duration,
    max_observation_span: Duration,
    submission_budget: Duration,
    transition: Option<TransitionProfile>,
    entry: Option<WalkEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TransitionProfile {
    reference: PathBuf,
    direction: TransitionDirection,
    limits: TransitionLimits,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointMapping {
    model_joint: String,
    fleet_joint: String,
}

impl WalkProfile {
    fn prepare(
        self,
        engine: &Runtime,
        body: &BodyFeedback,
        fleet_joints: &[(String, JointRange)],
    ) -> io::Result<FleetPolicy> {
        let mapping = self.joints.each_ref().map(|joint| Joint {
            model_joint: &joint.model_joint,
            fleet_joint: &joint.fleet_joint,
        });
        let (walk, input) = if let Some(transition) = self.transition {
            if self.entry.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "transition has its own entry window",
                ));
            }
            let walk = engine.load_transition(
                &self.model,
                &self.manifest,
                TransitionSource {
                    reference: &transition.reference,
                    direction: transition.direction,
                    limits: transition.limits,
                },
                &mapping,
                self.inference_threads,
            )?;
            (walk, LocomotionReference::Transition)
        } else {
            let fleet: &[(String, JointRange); ACTIONS] = fleet_joints
                .try_into()
                .map_err(|_| io::Error::other("fixture Walk requires the full calibrated fleet"))?;
            let ranges = fleet.each_ref().map(|(name, range)| JointGoalRange {
                fleet_joint: name,
                limits_rad: [range.min_rad, range.max_rad],
            });
            let walk = engine
                .load(
                    &self.model,
                    &self.manifest,
                    self.entry.ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Walk requires an entry posture window",
                        )
                    })?,
                    &mapping,
                    self.inference_threads,
                )?
                .with_goal_ranges(&ranges)?;
            let [forward_min, forward_max] = self.forward_m_per_s;
            let [lateral_min, lateral_max] = self.lateral_m_per_s;
            let [yaw_min, yaw_max] = self.yaw_rad_per_s;
            (
                walk,
                LocomotionReference::Walk {
                    forward_m_per_s: forward_min..=forward_max,
                    lateral_m_per_s: lateral_min..=lateral_max,
                    yaw_rad_per_s: yaw_min..=yaw_max,
                },
            )
        };
        let walk = Arc::new(walk);
        let state = Arc::clone(&walk);
        Ok(FleetPolicy::locomotion(
            PolicyEvaluation {
                evaluator: walk,
                new_state: Some(Box::new(move || state.new_state())),
                snapshot_words: OBSERVATIONS,
                action_words: ACTIONS,
            },
            input,
            body,
            BodyObservationLimits {
                max_age: self.max_observation_age,
                max_span: self.max_observation_span,
            },
            self.submission_budget,
        ))
    }
}

impl FixtureFleet {
    fn validate_endpoints(&self, reserved: &BTreeSet<PathBuf>) -> io::Result<()> {
        let mut endpoints = BTreeSet::new();
        if self.buses.iter().any(|bus| {
            !bus.endpoint.is_absolute()
                || reserved.contains(&bus.endpoint)
                || !endpoints.insert(&bus.endpoint)
        }) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "device endpoints must be distinct absolute paths",
            ));
        }
        Ok(())
    }

    fn prepare(self) -> io::Result<(FleetConfig, Vec<(String, JointRange)>)> {
        if let Some(delay) = self.prepare_delay {
            std::thread::sleep(delay);
        }
        let mut buses = Vec::with_capacity(self.buses.len());
        let mut ranges = Vec::new();
        for bus in self.buses {
            let [group] = bus.read_groups;
            let joints: Vec<_> = group
                .motors
                .iter()
                .map(|axis| (axis.id, axis.joint.clone()))
                .collect();
            let mut config = fleet::fixture_bus_config(bus.endpoint, &joints);
            if let Some(qualification) = bus.qualification {
                config.baud = qualification.baud;
                config.read_groups[0].reply_bound = qualification.reply_bound;
                config.write_profile.as_mut().unwrap().adoption_bound =
                    qualification.adoption_bound;
                for (motor, axis) in config.read_groups[0].motors.iter_mut().zip(&group.motors) {
                    if let Some([min_rad, max_rad]) = axis.calibrated_limits_rad {
                        let calibration = motor.calibration.as_mut().unwrap();
                        calibration.min_rad = min_rad;
                        calibration.max_rad = max_rad;
                    }
                }
            }
            buses.push(config);
            ranges.extend(group.motors.into_iter().map(|axis| {
                let [min_rad, max_rad] = axis.control_limits_rad;
                (
                    axis.joint,
                    JointRange {
                        device_id: axis.id,
                        min_rad,
                        max_rad,
                    },
                )
            }));
        }
        let fleet = FleetConfig::new(buses, Duration::from_millis(5), self.receipt_capacity)?;
        Ok((fleet, ranges))
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let [action, flag, profile, mode] = args.as_slice()
        && action == "describe-policy"
        && flag == "--config"
    {
        let selected = onboard_robot_control_runtime::fleet_policy::<
            FixtureFleet,
            FixturePolicy,
            FixturePolicySetup,
        >(
            &std::fs::read(profile)?,
            mode.to_str().ok_or(io::ErrorKind::InvalidInput)?,
        )?;
        println!(
            "{}",
            serde_json::json!({
                "binding": selected.binding,
                "mode_index": selected.mode_index,
                "control_socket": selected.control_socket,
                "slots": selected.slots,
                "period": selected.period,
                "protection": selected.protection,
                "policy_setup": selected.policy_setup,
            })
        );
        return Ok(());
    }
    let fleet_joints = RefCell::new(Vec::new());
    let shutdown = RuntimeShutdown::default();
    let host = if let [action, flag, profile] = args.as_slice()
        && action == "serve-embedded"
        && flag == "--config"
    {
        RuntimeHost::embedded(Path::new(profile), &shutdown)
    } else {
        RuntimeHost::command_line()
    };
    host.run_fleet(
        FixtureFleet::validate_endpoints,
        |profile: FixtureFleet, _stop_confirmation| {
            let (fleet, joints) = profile.prepare()?;
            fleet_joints.replace(joints.clone());
            Ok((fleet, joints))
        },
        |fleet, end| {
            eprintln!(
                "fixture opener remaining ms={}",
                end.saturating_duration_since(Instant::now()).as_millis()
            );
            Ok((
                Fleet::open(fleet, end)?,
                onboard_robot_control_runtime::read_host_stop::<Fleet>,
            ))
        },
        |policy| {
            use onboard_robot_control_runtime::ReferenceKind;
            match policy {
                FixturePolicy::Walk(input) => (
                    if input.transition.is_some() {
                        ReferenceKind::Transition
                    } else {
                        ReferenceKind::Walk
                    },
                    true,
                ),
                FixturePolicy::JointReference(input) => {
                    (ReferenceKind::Positions, input.uses_setup)
                }
                FixturePolicy::BodyReadiness(_) => (ReferenceKind::Walk, false),
            }
        },
        |setup: Option<FixturePolicySetup>, _, _| {
            eprintln!("fixture policy factory");
            let (identity, walk) = setup.map_or((None, None), |setup| (setup.identity, setup.walk));
            if let Some(identity) = &identity {
                eprintln!("fixture policy setup {identity}");
            }
            let walk = walk
                .map(|setup| -> io::Result<_> {
                    let runtime = Runtime::open(&setup.runtime)?;
                    let body = BodyFeedback::new(setup.gravity_norm_tolerance)?;
                    let publisher = body.clone();
                    body_fixture::start(&setup.sample_directory, move |observation| {
                        publisher.publish(observation)
                    })?;
                    Ok((runtime, body))
                })
                .transpose()?;
            let joints = fleet_joints.take();
            Ok(move |_mode: &str, policy: FixturePolicy| {
                if let Some(identity) = &identity {
                    eprintln!("fixture prepared policy {identity}");
                }
                policy.prepare(walk.as_ref(), &joints)
            })
        },
    )
}
