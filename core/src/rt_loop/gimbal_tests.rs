// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

fn still_running_device(
    now_ns: u64,
    still_since_ns: u64,
    pos: [f32; MAX_GIMBAL_AXES],
    cmd: [f32; MAX_GIMBAL_AXES],
) -> DeviceState {
    let mut d = DeviceState::fail_closed();
    d.imu.valid = true;
    d.imu.sample_start_ns = now_ns;
    d.imu.sample_end_ns = now_ns;
    d.imu.still_since_ns = still_since_ns;
    d.gimbal.sample_ns = now_ns;
    // Yaw (bit 0) + Roll (bit 2) measured; Pitch (bit 1) may be open-loop command-only.
    d.gimbal.valid_mask = YAW_ROLL_VALID_MASK;
    d.gimbal.run_state = GimbalRunState::Running;
    d.gimbal.position_rad = pos;
    d.gimbal.commanded_rad = cmd;
    d
}

#[test]
fn drift_monitor_enforces_clear_conditions_convergence_cooldown_and_recovery_cap() {
    let mut mon = GimbalDriftMonitor::default();
    let t0 = 10_000_000_000u64;
    let op = GimbalOperation::Moving {
        target_rad: [0.0; MAX_GIMBAL_AXES],
        lease_generation: 1,
    };

    // 1. Stillness shorter than MIN_STILL_BEFORE_ORIGIN_NS never latches.
    let d_short = still_running_device(t0 + 500_000_000, t0, [0.10, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_short, t0 + 500_000_000, op, false, true));
    assert!(mon.drift_origin.is_none());

    // 2. After 1 s stillness, Yaw drift > threshold latches origin; strict clear conditions reset immediately.
    let t_latch = t0 + MIN_STILL_BEFORE_ORIGIN_NS;
    let d_yaw = still_running_device(t_latch, t0, [0.08, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_yaw, t_latch, op, false, true));
    assert_eq!(mon.drift_origin.unwrap().started_ns, t_latch);

    // Body moved (still_since_ns == 0) clears immediately.
    let mut d_clear = d_yaw;
    d_clear.imu.still_since_ns = 0;
    assert!(!mon.evaluate_rt(&d_clear, t_latch + 500_000_000, op, false, true));
    assert!(mon.drift_origin.is_none());

    // Continuity break (still_since_ns > origin.started_ns) clears immediately even with >= 1 s new stillness.
    assert!(!mon.evaluate_rt(&d_yaw, t_latch, op, false, true));
    assert!(mon.drift_origin.is_some());
    let t_broke = t_latch + 1_500_000_000;
    let d_broke = still_running_device(t_broke, t_latch + 1, [0.08, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_broke, t_broke, op, false, true));
    assert!(mon.drift_origin.is_none());

    // Missing Yaw/Roll valid_mask, fault, stale feedback, non-steady op, target change, and return to band all clear.
    type ClearCase = fn(&mut DeviceState, &mut GimbalOperation, &mut bool, &mut bool, u64);
    let clear_cases: [ClearCase; 8] = [
        |d, _, _, _, _| {
            d.gimbal.valid_mask = 0x01; // Roll missing
        },
        |d, _, _, _, _| {
            d.gimbal.valid_mask = 0x04; // Yaw missing
        },
        |d, _, _, _, _| {
            d.gimbal.fault_code = 7;
        },
        |d, _, _, _, _| {
            d.gimbal.run_state = GimbalRunState::Homing;
        },
        |_, _, stale, _, _| {
            *stale = true;
        },
        |_, o, _, _, started_at_ns| {
            *o = GimbalOperation::OneShotAwaitingAck {
                kind: GimbalOneShotKind::Home,
                sent_slot: 1,
                started_at_ns,
                lease_generation: 1,
            };
        },
        |_, _, _, allow, _| {
            *allow = false;
        },
        |d, _, _, _, _| {
            d.gimbal.position_rad = [0.01, 0.0, 0.01]; // returned to band
        },
    ];
    for mutate in clear_cases {
        assert!(!mon.evaluate_rt(&d_yaw, t_latch, op, false, true));
        assert!(mon.drift_origin.is_some());
        let mut d = d_yaw;
        let mut o = op;
        let mut stale = false;
        let mut allow = true;
        mutate(&mut d, &mut o, &mut stale, &mut allow, t_latch);
        assert!(!mon.evaluate_rt(&d, t_latch + 20_000_000, o, stale, allow));
        assert!(mon.drift_origin.is_none());
    }

    // Target change (> 0.005 rad) clears origin immediately.
    assert!(!mon.evaluate_rt(&d_yaw, t_latch, op, false, true));
    assert!(mon.drift_origin.is_some());
    let shifted = GimbalOperation::Moving {
        target_rad: [0.01, 0.0, 0.0],
        lease_generation: 1,
    };
    assert!(!mon.evaluate_rt(&d_yaw, t_latch + 20_000_000, shifted, false, true));
    assert!(mon.drift_origin.is_none());
    // Restore target to 0.0.
    assert!(!mon.evaluate_rt(&d_yaw, t_latch + 40_000_000, op, false, true));

    // 3. Active converging slew re-anchors instead of false-triggering.
    let t_slew = t_latch + 100_000_000;
    let d_slew0 = still_running_device(t_slew, t0, [0.50, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_slew0, t_slew, op, false, true));
    let d_slew1 = still_running_device(t_slew + 1_500_000_000, t0, [0.30, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_slew1, t_slew + 1_500_000_000, op, false, true));
    assert_eq!(mon.drift_origin.unwrap().started_ns, t_slew + 1_500_000_000);
    let d_slew2 = still_running_device(t_slew + 2_500_000_000, t0, [0.10, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_slew2, t_slew + 2_500_000_000, op, false, true));
    mon.clear_origin_rt();

    // 4. Sustained Roll drift triggers recovery #1 -> enforces 15 s cooldown -> Yaw drift triggers #2 -> caps < 3.
    let t_r1 = t_slew + 3_000_000_000;
    let d_roll = still_running_device(t_r1, t0, [0.0, 0.0, -0.09], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_roll, t_r1, op, false, true));
    assert!(!mon.evaluate_rt(&d_roll, t_r1 + DRIFT_SUSTAIN_NS - 1, op, false, true));
    assert!(mon.evaluate_rt(&d_roll, t_r1 + DRIFT_SUSTAIN_NS, op, false, true));
    assert_eq!(mon.consecutive_recoveries, 1);
    assert!(mon.drift_origin.is_none());

    // Inside cooldown: suppressed and does NOT reset consecutive_recoveries even if momentary 0 err.
    let t_cd = t_r1 + DRIFT_SUSTAIN_NS + 5_000_000_000;
    let d_zero = still_running_device(t_cd, t0, [0.0, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_zero, t_cd, op, false, true));
    assert_eq!(mon.consecutive_recoveries, 1);

    // After cooldown: sustained Yaw drift triggers recovery #2.
    let t_r2 = t_r1 + DRIFT_SUSTAIN_NS + RECOVERY_COOLDOWN_NS;
    let d_yaw2 = still_running_device(t_r2, t0, [0.09, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_yaw2, t_r2, op, false, true));
    assert!(mon.evaluate_rt(&d_yaw2, t_r2 + DRIFT_SUSTAIN_NS, op, false, true));
    assert_eq!(mon.consecutive_recoveries, MAX_CONSECUTIVE_RECOVERIES);

    // After 2nd cooldown: 3rd consecutive recovery is strictly blocked (< 3 prevents gimbal initialization lockout).
    let t_r3 = t_r2 + DRIFT_SUSTAIN_NS + RECOVERY_COOLDOWN_NS;
    let d_yaw3 = still_running_device(t_r3, t0, [0.12, 0.0, 0.0], [0.0; 3]);
    assert!(!mon.evaluate_rt(&d_yaw3, t_r3, op, false, true));
    assert!(!mon.evaluate_rt(&d_yaw3, t_r3 + DRIFT_SUSTAIN_NS, op, false, true));
    assert_eq!(mon.consecutive_recoveries, MAX_CONSECUTIVE_RECOVERIES);

    // Settling within deadband post-cooldown resets consecutive_recoveries back to 0.
    let d_settled = still_running_device(
        t_r3 + DRIFT_SUSTAIN_NS + 20_000_000,
        t0,
        [0.01, 0.0, -0.01],
        [0.0; 3],
    );
    assert!(!mon.evaluate_rt(
        &d_settled,
        t_r3 + DRIFT_SUSTAIN_NS + 20_000_000,
        op,
        false,
        true
    ));
    assert_eq!(mon.consecutive_recoveries, 0);

    // 5. Slow continuous slew (< 0.005 rad/tick) clears origin via cumulative target displacement.
    let mut t_slow = t_r3 + DRIFT_SUSTAIN_NS + 1_000_000_000;
    for step in 0..150u64 {
        t_slow += 20_000_000;
        let tgt = (step as f32) * 0.002;
        let op_slow = GimbalOperation::Moving {
            target_rad: [tgt, 0.0, 0.0],
            lease_generation: 1,
        };
        let d_lag = still_running_device(t_slow, t0, [tgt - 0.08, 0.0, 0.0], [tgt, 0.0, 0.0]);
        assert!(!mon.evaluate_rt(&d_lag, t_slow, op_slow, false, true));
    }
}
