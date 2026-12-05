// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod body_fixture;
mod fleet;
mod fragments;
mod skill;
mod walk;
use onboard_board_control::hd1910::{Fleet, FleetConfig};
use onboard_robot_control_core::{
    Core, DeviceBinding, FleetBinding, FleetMode, FleetScope, JointPositionCondition, JointRange,
    MissingCandidate, Mode, ModeScope, ObservationPermit, PlaybackJoint, PolicyMode,
    PrefixEvidence, ReferenceInput, RunBinding, RunConfig, Source, SourceRole, TrackingMode,
};
use onboard_robot_control_teaching::Teaching;
use std::{
    env, fs, io,
    os::unix::{fs::MetadataExt, net::UnixListener},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

fn main() -> io::Result<()> {
    let [action, endpoint, work, joint, mode, id, limit, gain]: [String; 8] = env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .expect("endpoint work joint mode id limit");
    let id: u8 = id.parse().unwrap();
    let limit: f64 = limit.parse().unwrap();
    let gain: f64 = gain.parse().unwrap();
    assert!(gain.is_finite() && (0.0..=1.0).contains(&gain));
    let work = PathBuf::from(work);
    let fragment_replay = mode == "fragment-replay";
    let teaching = matches!(mode.as_str(), "teaching" | "teaching-guard");
    let joints: Vec<_> = joint
        .split(',')
        .enumerate()
        .map(|(index, name)| (id + index as u8, name.to_owned()))
        .collect();
    let slots = if fragment_replay || teaching { 7 } else { 4 };
    let fleet_config = FleetConfig::new(
        vec![fleet::fixture_bus_config(endpoint.into(), &joints)],
        Duration::from_millis(5),
        (slots as usize + usize::from(fragment_replay || teaching || mode == "walk"))
            .try_into()
            .unwrap(),
    )?;
    let uid = fs::metadata("/proc/self")?.uid();
    let requirement = match mode.as_str() {
        "tracking" => Some(test_client::Requirement::Any),
        "tracking-dependent" | "tracking-physical" | "tracking-physical-expiry" => {
            Some(test_client::Requirement::Previous)
        }
        "tracking-observed" | "tracking-observed-unbound" => {
            Some(test_client::Requirement::Observed)
        }
        "tracking-missing-predecessor" => Some(test_client::Requirement::Missing),
        _ => None,
    };
    let policy = if fragment_replay {
        Some(fragments::policy(&work))
    } else if mode == "walk" {
        Some(walk::policy(&work)?)
    } else if teaching {
        Some(PolicyMode {
            input: ReferenceInput::Playback(
                [(
                    joint.clone(),
                    PlaybackJoint {
                        max_velocity_rad_per_s: 0.125,
                        max_tracking_error_rad: 0.09,
                    },
                )]
                .into(),
            ),
            evaluator: if mode == "teaching-guard" {
                Arc::new(test_client::PlaybackOverstep)
            } else {
                Arc::new(Teaching)
            },
            new_state: None,
            snapshot_words: 0,
            action_words: 0,
            horizon: 1.try_into().unwrap(),
            workers: 1.try_into().unwrap(),
            submission_budget: Duration::from_millis(220),
            prefix_evidence: PrefixEvidence::Adoption,
            missing: MissingCandidate::Protect,
        })
    } else {
        requirement.map(|requirement| PolicyMode {
            input: ReferenceInput::Positions,
            evaluator: Arc::new(test_client::Tracking { gain, requirement }),
            new_state: None,
            snapshot_words: 0,
            action_words: 0,
            horizon: 1.try_into().unwrap(),
            workers: 1.try_into().unwrap(),
            submission_budget: Duration::from_millis(220),
            prefix_evidence: match mode.as_str() {
                "tracking-physical" | "tracking-physical-expiry" | "tracking-observed" => {
                    PrefixEvidence::JointPositions {
                        valid_for: Duration::from_millis(if mode == "tracking-physical-expiry" {
                            300
                        } else {
                            500
                        }),
                        joints: [(
                            joint.clone(),
                            JointPositionCondition {
                                range_rad: [0.11, 0.14],
                                max_motion_rad_per_s: 0.02,
                            },
                        )]
                        .into(),
                    }
                }
                _ => PrefixEvidence::Adoption,
            },
            missing: MissingCandidate::Protect,
        })
    };
    let mut modes = vec![Mode {
        name: mode.clone(),
        priority: 0,
        preempts: [].into(),
        scope: ModeScope::Fleet(FleetMode {
            scope: FleetScope::Fleet,
            tracking: policy.map(|policy| {
                Box::new(TrackingMode {
                    policy,
                    slots: slots.try_into().unwrap(),
                    period: Duration::from_millis(500),
                    startup_timeout: Duration::from_millis(1500),
                    cycle_budget: Duration::from_millis(450),
                })
            }),
            synchronized_feedback: false,
        }),
    }];
    if mode == "routine" {
        modes.extend([
            Mode {
                name: "takeover".into(),
                priority: 1,
                preempts: [mode.clone()].into(),
                scope: ModeScope::Fleet(FleetMode {
                    scope: FleetScope::Fleet,
                    tracking: None,
                    synchronized_feedback: false,
                }),
            },
            Mode {
                name: "unrelated".into(),
                priority: 2,
                preempts: [].into(),
                scope: ModeScope::Fleet(FleetMode {
                    scope: FleetScope::Fleet,
                    tracking: None,
                    synchronized_feedback: false,
                }),
            },
        ]);
    }
    let observe = action.starts_with("serve-observations");
    let skill_wait = action == "serve-skill";
    let config = RunBinding {
        config: RunConfig {
            identity: if matches!(
                action.as_str(),
                "serve-rebound" | "skill-rebind-new" | "skill-rebind-unsealed"
            ) {
                "fixture-replacement"
            } else {
                "fixture-binding"
            }
            .into(),
            device: DeviceBinding::Fleet(FleetBinding {
                locomotion_session: false,
                joints: joints
                    .into_iter()
                    .map(|(id, joint)| {
                        (
                            joint,
                            JointRange {
                                device_id: id,
                                min_rad: -limit,
                                max_rad: limit,
                            },
                        )
                    })
                    .collect(),
                max_feedback_age: if fragment_replay {
                    Duration::from_secs(4)
                } else {
                    Duration::from_millis(500)
                },
                max_sample_span: Duration::from_millis(200),
                adoption_margin: Duration::from_millis(5),
                stopped_velocity_rad_per_s: 0.0,
                stop_confirmation: onboard_robot_control_core::FleetStopConfirmation {
                    minimum_duration: Duration::from_millis(1),
                    max_sample_gap: Duration::from_millis(400),
                    cancel_settlement_max_wait: None,
                },
            }),
            sources: [(
                uid,
                Source {
                    identity: "fixture-operator".into(),
                    generation: 1,
                    role: if skill_wait || action == "skill" || action.starts_with("skill-rebind-")
                    {
                        SourceRole::SkillRuntime
                    } else {
                        SourceRole::Independent
                    },
                    modes: modes.iter().map(|mode| mode.name.clone()).collect(),
                },
            )]
            .into(),
            modes,
            observation_readers: if observe { 2 } else { 0 },
            max_grant: Duration::from_secs(20),
            protection_budget: Duration::from_secs(1),
        },
        valid_for: Duration::from_secs(60),
        reclaim_after: Duration::from_secs(60),
    };
    let observation_uid = if action == "serve-observations-denied" {
        uid ^ 1
    } else {
        uid
    };
    let binding = config.config.identity.clone();
    let core = Core::open_with(config, &work.join("control.sqlite"), || {
        Ok((
            Fleet::open(fleet_config, Instant::now() + Duration::from_secs(5))?,
            onboard_robot_control_core::read_host_stop::<Fleet>,
        ))
    })?;
    if action == "skill" {
        return skill::exercise(&core, &joint, &mode);
    }
    if action.starts_with("skill-rebind-") {
        return skill::rebind(&core, &work, &action, &joint, &mode);
    }
    if observe {
        for (name, feedback) in [("observations.sock", true), ("receipts.sock", false)] {
            let listener = UnixListener::bind(work.join(name))?;
            let core = core.clone();
            let binding = binding.clone();
            std::thread::spawn(move || {
                for socket in listener.incoming() {
                    let peer = socket?;
                    let core = core.clone();
                    let permit = ObservationPermit {
                        uid: observation_uid,
                        binding: binding.clone(),
                        feedback,
                        receipts: true,
                        body_feedback: false,
                        active: Mutex::new(true),
                        capacity: 8.try_into().unwrap(),
                        check_period: Duration::from_millis(10),
                    };
                    std::thread::spawn(move || core.serve_observations(peer, &permit));
                }
                Ok::<(), io::Error>(())
            });
        }
    }
    let socket = work.join("control.sock");
    let listener = UnixListener::bind(&socket)?;
    if observe || skill_wait || matches!(action.as_str(), "serve" | "serve-rebound") {
        for request in listener.incoming() {
            let peer = request?;
            let session = core.clone();
            std::thread::spawn(move || {
                if skill_wait {
                    session.serve_execution(peer, Duration::from_secs(2))
                } else {
                    session.serve(peer, None)
                }
            });
        }
        return Ok(());
    }
    assert_eq!(action, "exercise");
    std::thread::scope(|scope| {
        let service = scope.spawn(|| core.serve(listener.accept()?.0, None));
        let client = test_client::exercise(&socket, &joint, &mode, limit);
        let server = service.join().unwrap();
        client.and(server)
    })
}
