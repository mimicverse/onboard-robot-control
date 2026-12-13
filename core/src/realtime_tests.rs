// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;
use crate::{BodyFeedback, WalkInput};
use onboard_hardware_sdk::joint;
use std::time::Duration;
use std::{sync::mpsc, thread};

const GENERATION: u64 = 3;

#[test]
fn original_withdrawal_aborts_only_the_reserved_successor() {
    let authority = authority();
    let mut gate = authority.lock().unwrap();
    let predecessor = gate.phase.owner().unwrap().grant;
    let successor = predecessor + 1;
    gate.powered_handoff = Some(PoweredHandoffReservation::new(predecessor, successor));
    assert!(gate.withdraw_unclaimed(successor + 1));
    assert!(!gate.withdraw_unclaimed(predecessor));
    assert!(gate.powered_handoff_active(predecessor, successor));
    assert!(gate.withdraw_unclaimed(successor));
    assert!(!gate.powered_handoff_active(predecessor, successor));
    assert!(gate.powered_handoff.is_some());
    assert_eq!(gate.phase.owner().unwrap().grant, predecessor);
}

#[test]
fn expiration_cancel_wakes_grant_observer() {
    for before in [true, false] {
        let timer = Arc::new(Expiration::new(false, None).unwrap());
        if before {
            timer.cancel();
        }
        let (send, result) = mpsc::channel();
        let wait = Arc::clone(&timer);
        let worker = thread::spawn(move || {
            send.send(wait.wait(Instant::now() + Duration::from_secs(5), None, |_| None))
                .unwrap();
        });
        if !before {
            timer.cancel();
        }
        assert_eq!(result.recv_timeout(Duration::from_secs(1)), Ok(None));
        worker.join().unwrap();
    }
}

#[test]
fn manual_cutoff_renewal_and_expiry_cannot_both_claim_the_same_deadline() {
    let current = monotonic_ns() + 1_000_000_000;
    let renewed = current + 1_000_000_000;
    let timer = Expiration::new(false, Some(current)).unwrap();
    assert!(timer.refresh_manual_cutoff(current, renewed));
    assert!(!timer.claim_manual_cutoff(current));
    assert_eq!(timer.authority_until(), Some(renewed));

    let timer = Expiration::new(false, Some(current)).unwrap();
    assert!(timer.claim_manual_cutoff(current));
    assert!(!timer.refresh_manual_cutoff(current, renewed));
    assert_eq!(timer.authority_until(), None);
}

fn authority() -> Mutex<GateState> {
    let mut gate = GateState::new(false);
    gate.phase = Gate::Open(Owner {
        powered_from: None,
        grant: 1,
        source: "test".into(),
        principal: None,
        device: Some(GENERATION),
        fence: None,
        opening_failure: None,
        admitted: true,
        until: Some(BootTime::after(Duration::from_secs(3)).unwrap()),
        mode: 0,
        scope: JointScope::BODY,
        connection: None,
        scheduler: None,
        expiration: None,
        teaching_window: None,
        stop_check: Arc::default(),
        recovery_stop: None,
    });
    Mutex::new(gate)
}

#[test]
fn failed_stop_is_joinable_after_commit_while_the_claim_is_still_held() {
    let authority = authority();
    let gate = authority.lock().unwrap();
    let owner = gate.phase.owner().unwrap();
    let failed_stop = Outcome::Closed {
        grant: owner.grant,
        device_generation: owner.device,
        handed_back: false,
        world_reset_verified: false,
        evidence: "body still moving after torque-off".into(),
    };
    let claim = StopCheck::claim(&owner.stop_check).unwrap();
    assert!(!owner.can_join_failed_stop(&failed_stop, false));
    assert!(owner.can_join_failed_stop(&failed_stop, true));
    assert!(!owner.can_join_failed_stop(&Outcome::Pending, true));
    drop(claim);
    assert!(owner.can_join_failed_stop(&failed_stop, false));
}

#[test]
fn gate_busy_uses_the_send_deadline_and_remains_distinct_from_closed() {
    let authority = authority();
    let held = authority.lock().unwrap();
    let (ready, entered) = mpsc::channel();
    let (result, returned) = mpsc::channel();
    thread::scope(|scope| {
        let authority = &authority;
        scope.spawn(move || {
            ready.send(()).unwrap();
            let outcome = dispatch_gate(
                authority,
                1,
                GENERATION,
                Instant::now() + Duration::from_secs(1),
            );
            result.send(outcome.is_ok()).unwrap();
        });
        entered.recv().unwrap();
        assert_eq!(
            returned.recv_timeout(Duration::from_millis(20)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        drop(held);
        assert!(returned.recv_timeout(Duration::from_secs(1)).unwrap());
    });
    let mut held = authority.lock().unwrap();
    let timed_out = dispatch_gate(
        &authority,
        1,
        GENERATION,
        Instant::now() + Duration::from_millis(5),
    );
    assert_eq!(timed_out.err().unwrap().kind(), io::ErrorKind::TimedOut);
    held.admitting = false;
    drop(held);
    assert_eq!(
        dispatch_gate(
            &authority,
            1,
            GENERATION,
            Instant::now() + Duration::from_secs(1),
        )
        .err()
        .unwrap()
        .kind(),
        io::ErrorKind::PermissionDenied
    );
}

#[test]
fn body_qualification_is_held_until_the_admission_guard_drops() {
    let walk = WalkInput {
        forward_m_per_s: 0.0..=1.0,
        lateral_m_per_s: 0.0..=1.0,
        yaw_rad_per_s: 0.0..=1.0,
        manual_acceleration: None,
        body: Arc::new(BodyFeedback::new(0.001).unwrap()),
        max_observation_age: Duration::from_secs(2),
        max_observation_span: Duration::from_secs(1),
    };
    let sample = || {
        let now = Instant::now();
        walk.body
            .publish(Some(api::BodyObservation {
                angular_velocity_rad_per_s: [0.0; 3],
                projected_gravity: [0.0, 0.0, -1.0],
                orientation_wxyz: None,
                first_observed: now,
                last_observed: now,
            }))
            .unwrap();
        joint::Batch {
            binding: Arc::new(joint::Binding { joints: Vec::new() }),
            started_at: now,
            finished_at: now,
            samples: Vec::new(),
            synchronized: false,
        }
    };
    let end = Instant::now() + Duration::from_secs(1);
    let frame = walk
        .body
        .observe(
            &sample(),
            end,
            walk.max_observation_age,
            walk.max_observation_span,
        )
        .unwrap();
    walk.body.publish(None).unwrap();
    assert_eq!(
        frame.lock_available().err().unwrap().to_string(),
        "body observation withdrawn before dispatch"
    );

    let renewed = walk
        .body
        .observe(
            &sample(),
            end,
            walk.max_observation_age,
            walk.max_observation_span,
        )
        .unwrap();
    let guard = renewed.lock_available().unwrap();
    assert_eq!(
        renewed.lock_available().err().unwrap().kind(),
        io::ErrorKind::WouldBlock
    );
    let (ready, entered) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    thread::scope(|scope| {
        let body = &walk.body;
        scope.spawn(move || {
            ready.send(()).unwrap();
            body.publish(None).unwrap();
            done.send(()).unwrap();
        });
        entered.recv().unwrap();
        assert_eq!(
            finished.recv_timeout(Duration::from_millis(20)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        drop(guard);
        finished.recv_timeout(Duration::from_secs(1)).unwrap();
    });
    assert!(renewed.lock_available().is_err());
}
