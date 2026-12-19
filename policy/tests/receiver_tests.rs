// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `SettlingLimits` qualification bounds.

use onboard_robot_control_policy::SettlingLimits;
use std::time::Duration;

#[test]
fn settling_limits_qualify_enforces_joint_error_rmse_velocity_and_gravity_bounds() {
    let period = Duration::from_millis(20);
    let valid = SettlingLimits {
        stable_for: Duration::from_millis(200),
        readiness_timeout: Duration::from_secs(3),
        max_sample_gap: Duration::from_millis(100),
        stable_sample_gap: Duration::from_millis(40),
        gravity_error_rad: 0.2,
        angular_speed_rad_per_s: 0.5,
        max_joint_error_rad: Some(0.15),
        joint_rmse_rad: Some(0.08),
        max_joint_speed_rad_per_s: Some(0.3),
        hold_gravity_error_rad: Some(0.35),
    };
    valid.qualify(period, Some(Duration::from_secs(1))).unwrap();

    for bad in [
        SettlingLimits {
            max_joint_error_rad: Some(0.0),
            ..valid
        },
        SettlingLimits {
            joint_rmse_rad: Some(-0.1),
            ..valid
        },
        SettlingLimits {
            max_joint_speed_rad_per_s: Some(f64::NAN),
            ..valid
        },
        SettlingLimits {
            hold_gravity_error_rad: Some(0.1), // tighter than gravity_error_rad
            ..valid
        },
        SettlingLimits {
            stable_for: Duration::from_secs(2), // exceeds tail = 1s
            ..valid
        },
    ] {
        assert!(bad.qualify(period, Some(Duration::from_secs(1))).is_err());
    }
}
