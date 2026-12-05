// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_robot_control_core::{MissingCandidate, PolicyMode, PrefixEvidence, ReferenceInput};
use onboard_robot_control_sdk::{
    ControlPolicy, FragmentOutput, PolicyObservation, PolicySnapshot, PolicyState,
    PrefixRequirement,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

pub fn policy(work: &Path) -> PolicyMode {
    let logs = work.to_owned();
    let rejection = fs::read_to_string(work.join("slot-rejection")).ok();
    let reject_state = rejection.as_deref() == Some("state");
    let missing = if rejection.is_some() {
        MissingCandidate::Protect
    } else {
        MissingCandidate::HoldObserved
    };
    PolicyMode {
        input: ReferenceInput::Positions,
        evaluator: Arc::new(Replay {
            path: work.to_owned(),
            nonfinite_action: work.join("nonfinite-action").exists(),
            rejection,
        }),
        new_state: Some(Box::new(move || {
            Box::new(Observe {
                path: logs.clone(),
                last: None,
                reject_state,
            })
        })),
        snapshot_words: 1,
        action_words: 2,
        horizon: 4.try_into().unwrap(),
        workers: 2.try_into().unwrap(),
        submission_budget: Duration::from_millis(220),
        prefix_evidence: PrefixEvidence::Adoption,
        missing,
    }
}

struct Observe {
    path: PathBuf,
    last: Option<u64>,
    reject_state: bool,
}

impl PolicyState for Observe {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        state: &mut [f64],
    ) -> io::Result<onboard_robot_control_sdk::MotionStage> {
        if self.reject_state {
            return Err(io::Error::other("fixture-only state error"));
        }
        assert!(self.last.is_none_or(|last| last < observation.sequence));
        if observation.sequence > 0 {
            assert_eq!(
                observation.adopted.last().unwrap().sequence,
                observation.sequence - 1
            );
        }
        self.last = Some(observation.sequence);
        state[0] = observation.sequence as f64;
        fs::write(
            self.path.join(format!("advance-{}", observation.sequence)),
            format!("{:?}", observation.previous_action.unwrap_or_default()),
        )?;
        Ok(onboard_robot_control_sdk::MotionStage::Actor)
    }
}

struct Replay {
    path: PathBuf,
    nonfinite_action: bool,
    rejection: Option<String>,
}

impl ControlPolicy for Replay {
    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let seq = snapshot.observation.sequence;
        assert_eq!(snapshot.state, &[seq as f64]);
        assert_eq!(
            fs::read_to_string(self.path.join(format!("advance-{seq}")))?,
            format!(
                "{:?}",
                snapshot.observation.previous_action.unwrap_or_default()
            ),
        );
        let case = self.rejection.as_deref();
        let angles: &[f64] = match (case, seq) {
            (Some("range"), 0) => &[0.75],
            (Some("action"), 0) => &[0.08],
            (Some("older-range"), 0) => &[0.08, 0.75],
            (Some("older-prefix"), 0) => &[0.08, 0.11],
            (Some("late"), 0) => {
                while Instant::now() < snapshot.observation.cutoff {
                    std::thread::sleep(Duration::from_millis(1));
                }
                fs::write(self.path.join("late-error"), b"")?;
                return Err(io::Error::other("fixture-only late error"));
            }
            (Some("evaluation" | "older-prefix"), _) => {
                return Err(io::Error::other("fixture-only evaluation error"));
            }
            (None, 0) => &[0.08, 0.11, 0.14, 0.17],
            (None, 1) => &[0.23, 0.29, 0.35],
            (None, 5) => &[0.0],
            _ => return Ok(()),
        };
        if case.is_none() && seq < 2 {
            let release = self.path.join(format!("allow-{seq}"));
            fs::write(self.path.join(format!("started-{seq}")), b"")?;
            while !release.exists() {
                if Instant::now() >= snapshot.observation.deadline {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        for (i, &angle) in angles.iter().enumerate() {
            let step = output.step(i).unwrap();
            step.positions_rad[0] = angle;
            let raw = if case == Some("action") || seq == 5 && self.nonfinite_action {
                f64::NAN
            } else {
                seq as f64
            };
            step.raw_action.copy_from_slice(&[raw, i as f64]);
            step.control.prefix = Some(if case == Some("older-prefix") && i == 1 {
                PrefixRequirement::ObservedState
            } else {
                PrefixRequirement::Any
            });
        }
        fs::write(self.path.join(format!("done-{seq}")), b"")
    }
}
