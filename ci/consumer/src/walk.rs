// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_robot_control_core::{
    MissingCandidate, PolicyMode, PrefixEvidence, ReferenceInput, WalkInput,
};
use onboard_robot_control_sdk::{
    ControlPolicy, FragmentOutput, PolicyReference, PolicySnapshot, PrefixRequirement,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

pub fn policy(work: &Path) -> io::Result<PolicyMode> {
    let body = Arc::new(onboard_robot_control_core::BodyFeedback::new(0.001)?);
    let publisher = Arc::clone(&body);
    crate::body_fixture::start(work, move |observation| publisher.publish(observation))?;
    Ok(PolicyMode {
        input: ReferenceInput::Walk(WalkInput {
            forward_m_per_s: -0.40..=0.40,
            lateral_m_per_s: -0.20..=0.20,
            yaw_rad_per_s: -0.30..=0.30,
            manual_acceleration: None,
            body,
            max_observation_age: Duration::from_millis(540),
            max_observation_span: Duration::from_millis(200),
        }),
        evaluator: Arc::new(Probe(work.to_owned())),
        new_state: None,
        snapshot_words: 0,
        action_words: 1,
        horizon: 1.try_into().unwrap(),
        workers: 1.try_into().unwrap(),
        submission_budget: Duration::from_millis(220),
        prefix_evidence: PrefixEvidence::Adoption,
        missing: MissingCandidate::Protect,
    })
}

struct Probe(PathBuf);

impl ControlPolicy for Probe {
    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let observation = snapshot.observation;
        let (PolicyReference::Walk(velocity) | PolicyReference::WalkPlan { velocity, .. }) =
            observation.reference
        else {
            return Err(io::ErrorKind::InvalidInput.into());
        };
        let body = observation.body.ok_or(io::ErrorKind::InvalidData)?;
        assert!(
            body.first_observed <= body.last_observed && body.last_observed < observation.deadline
        );
        let waiting = self.0.join("hold-policy");
        if waiting.exists() {
            fs::write(self.0.join("walk-policy-entered"), b"")?;
            while waiting.exists() && Instant::now() < observation.cutoff {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let step = output.step(0).unwrap();
        let target = velocity.forward_m_per_s * 0.5
            + velocity.lateral_m_per_s * 0.25
            + velocity.yaw_rad_per_s * 0.25
            + body.angular_velocity_rad_per_s[2] * 0.25
            + body.projected_gravity[1] * 0.05
            + observation
                .previous_action
                .map_or(0.0, |previous| previous[0] * 0.5);
        step.positions_rad[0] = target;
        step.raw_action[0] = target;
        step.control.prefix = Some(PrefixRequirement::Any);
        Ok(())
    }
}
