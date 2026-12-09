// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_robot_control_sdk::*;
use std::{
    io,
    path::Path,
    time::{Duration, Instant},
};

pub struct Tracking {
    pub gain: f64,
    pub requirement: Requirement,
}

pub struct PlaybackOverstep;

impl ControlPolicy for PlaybackOverstep {
    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let PolicyReference::Playback { waypoints, elapsed } = snapshot.observation.reference
        else {
            return Err(io::ErrorKind::InvalidInput.into());
        };
        let step = output.step(0).unwrap();
        let offset = if elapsed.is_zero() { 0.0 } else { 0.08 };
        for (target, point) in step.positions_rad.iter_mut().zip(&waypoints[0].positions) {
            *target = point.position_rad + offset;
        }
        step.control.prefix = Some(PrefixRequirement::Any);
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub enum Requirement {
    Any,
    Previous,
    Observed,
    Missing,
}

impl ControlPolicy for Tracking {
    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        let observation = snapshot.observation;
        let PolicyReference::Positions(reference) = observation.reference else {
            panic!("expected joint reference");
        };
        let step = output.step(0).unwrap();
        assert!(step.raw_action.is_empty() && observation.previous_action.is_none());
        assert_eq!(observation.feedback.joint_count(), reference.len());
        for (i, out) in step.positions_rad.iter_mut().enumerate() {
            let sample = observation.feedback.sample(i).unwrap();
            *out = reference
                .iter()
                .find(|p| p.joint == sample.joint)
                .unwrap()
                .position_rad
                * self.gain;
        }
        let prior = observation.adopted.last().map(|slot| slot.transaction);
        step.control.prefix = Some(match self.requirement {
            Requirement::Any => PrefixRequirement::Any,
            Requirement::Previous => {
                prior.map_or(PrefixRequirement::Any, PrefixRequirement::PreviousAdoption)
            }
            Requirement::Observed if observation.sequence != 0 => PrefixRequirement::ObservedState,
            Requirement::Missing if observation.sequence != 0 => {
                let mut required = prior.unwrap();
                required.request += 1;
                PrefixRequirement::PreviousAdoption(required)
            }
            Requirement::Observed | Requirement::Missing => PrefixRequirement::Any,
        });
        Ok(())
    }
}

pub fn exercise(socket: &Path, joint: &str, mode: &str, limit: f64) -> io::Result<()> {
    let until = |secs| BootTime::after(Duration::from_secs(secs));
    let mut client = Client::connect(socket)?;
    let release = |number, target| Request::Release { number, target };
    let early = release(1, ReleaseTarget::Application(10));
    assert_eq!(client.call(&early)?, Outcome::NotFound);
    let request = Request::Acquire {
        number: 10,
        binding: "fixture-binding".into(),
        mode: mode.into(),
        resources: vec![joint.into()],
        until: until(15)?,
    };
    let granted = client.call(&request)?;
    let Outcome::Granted {
        grant,
        device_generation,
        ..
    } = granted
    else {
        panic!("expected grant: {granted:?}")
    };
    assert_eq!(client.call(&request)?, granted);
    assert_eq!(client.call(&early)?, Outcome::NotFound);
    let mut submit = |number, command| -> io::Result<(Request, Outcome)> {
        let req = Request::Submit {
            number,
            grant,
            command,
            until: until(4)?,
        };
        let result = client.call(&req)?;
        Ok((req, result))
    };
    let (hold, held) = submit(1, Command::HoldAndEnable)?;
    assert!(
        matches!(&held,Outcome::Submitted{transaction,axes} if transaction.generation==device_generation && axes.len()==1 && axes[0].adoption==Adoption::Adopted),
        "{held:?}"
    );
    let position = |rad| JointPosition {
        joint: joint.into(),
        position_rad: rad,
    };
    let command = |seq, rad| {
        if mode == "tracking" {
            Command::Reference {
                sequence: seq,
                slots: 2.try_into().unwrap(),
                positions: vec![position(rad)],
            }
        } else {
            Command::Positions(vec![position(rad)])
        }
    };
    assert!(matches!(
        submit(2, command(1, limit.next_up()))?.1,
        Outcome::Denied(_)
    ));
    let (move_req, moved) = submit(3, command(1, limit))?;
    let (first, satisfied) = if mode == "tracking" {
        let Outcome::Scheduled {
            slots: 2, first, ..
        } = moved
        else {
            panic!("tracking did not start: {moved:?}")
        };
        let mut read_slot = |offset| {
            let timeout = Instant::now() + Duration::from_secs(3);
            while Instant::now() < timeout {
                let out = client.call(&Request::Query(Operation {
                    kind: OperationKind::Slot(offset),
                    number: 3,
                }))?;
                if !matches!(out, Outcome::Pending) {
                    return Ok(out);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(io::Error::other("slot did not settle"))
        };
        let one = read_slot(0)?;
        let two = read_slot(1)?;
        assert!(
            matches!(&two,Outcome::Submitted{transaction,..} if transaction.generation==first.generation && transaction.request==first.request+1)
        );
        (one, two)
    } else {
        (moved.clone(), submit(4, command(2, limit))?.1)
    };
    assert!(
        matches!(&first,Outcome::Submitted{axes,..} if axes.len()==1 && axes[0].adoption==Adoption::Adopted),
        "{first:?}"
    );
    assert!(
        matches!(&satisfied,Outcome::Submitted{axes,..} if axes.len()==1 && axes[0].adoption==Adoption::AlreadySatisfied && axes[0].transmission==Transmission::NotSent),
        "{satisfied:?}"
    );
    assert_eq!(client.call(&hold)?, held);
    assert_eq!(client.call(&move_req)?, moved);
    assert_eq!(
        client.call(&Request::Query(Operation {
            kind: OperationKind::Submit,
            number: 3
        }))?,
        moved
    );
    assert_eq!(
        client.call(&Request::Submit {
            number: 3,
            grant,
            command: Command::HoldAndEnable,
            until: until(4)?
        })?,
        Outcome::Conflict
    );
    let release = release(2, ReleaseTarget::Grant(grant));
    let closed = client.call(&release)?;
    assert!(
        matches!(
            closed,
            Outcome::Closed {
                handed_back: true,
                ..
            }
        ),
        "{closed:?}"
    );
    assert_eq!(client.call(&release)?, closed);
    assert_eq!(
        client.call(&Request::Query(Operation {
            kind: OperationKind::Acquire,
            number: 10
        }))?,
        closed
    );
    assert!(matches!(
        client.call(&Request::Submit {
            number: 5,
            grant,
            command: command(3, limit),
            until: until(4)?
        })?,
        Outcome::Denied(_)
    ));
    Ok(())
}
