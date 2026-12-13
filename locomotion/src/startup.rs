// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Startup policy admission (Raised-Arm, Supine, Prone-to-Quadruped) and hardware stall guard.

use crate::ACTIONS;
use serde::{Deserialize, Serialize};
use std::{io, time::Duration};

/// Maximum single-joint deviation from a qualified prone/startup reference pose (rad).
pub const STARTUP_ENTRY_MAX_RAD: f64 = 0.20;
/// Maximum joint RMSE from a qualified prone/startup reference pose (rad).
pub const STARTUP_ENTRY_RMS_RAD: f64 = 0.10;
/// Maximum gravity vector orientation error from a qualified reference pose (deg).
pub const STARTUP_ENTRY_GRAVITY_DEG: f64 = 10.0;

const STALL_TARGET_ERROR_RAD: f64 = 0.02;
const STALL_TILT_DEG: f64 = 20.0;
const STALL_TRACKING_ERROR_RAD: f64 = 0.35;
const STALL_QUIET_SPEED: f64 = 0.10;
const STALL_MAX_TICK_GAP: Duration = Duration::from_millis(40);
const STALL_CONFIRM_DURATION: Duration = Duration::from_secs(1);

/// Supported recovery/startup policy families.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StartupPolicyKind {
    RaisedArm,
    Supine,
    ProneToQuadruped,
}

/// One qualified physical reset reference pose for startup admission.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StartupReferenceRow {
    pub seed: u64,
    pub start_positions_rad: [f64; ACTIONS],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_joint_targets_rad: Option<[f64; ACTIONS]>,
    /// Expected body-frame projected unit gravity vector `[gx, gy, gz]`.
    pub reference_gravity: [f64; 3],
}

/// Admission configuration for a startup or prone-to-quadruped takeover policy.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StartupProfile {
    pub kind: StartupPolicyKind,
    /// When true (release-ramp policies), only row 0 is admissible on real hardware.
    #[serde(default)]
    pub release_prone: bool,
    pub start_rows: Vec<StartupReferenceRow>,
}

/// Diagnostic verdict produced by [`evaluate_startup_entry`].
#[derive(Clone, Debug, PartialEq)]
pub struct StartupEntryReport {
    pub nearest_reference: usize,
    pub reference_seed: u64,
    pub max_joint_error_rad: f64,
    pub joint_rmse_rad: f64,
    pub orientation_error_deg: f64,
    pub target_error_rad: f64,
    pub worst_joint_index: usize,
    pub worst_target_index: usize,
    pub blocked_by: Vec<&'static str>,
}

impl StartupEntryReport {
    pub fn entry_ready(&self) -> bool {
        self.blocked_by.is_empty()
    }
}

fn normalize_gravity(g: [f64; 3]) -> io::Result<[f64; 3]> {
    let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "startup gravity vector must be finite and non-zero",
        ));
    }
    Ok([g[0] / norm, g[1] / norm, g[2] / norm])
}

fn require_finite_slice(values: &[f64], label: &str) -> io::Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("startup {label} must contain only finite values"),
        ))
    }
}

/// Evaluate whether the current measured pose, held targets, and projected gravity satisfy
/// the SAME qualified startup reference row without wrapping single-turn joint angles.
pub fn evaluate_startup_entry(
    profile: &StartupProfile,
    measured_positions: &[f64; ACTIONS],
    held_targets: Option<&[f64; ACTIONS]>,
    projected_gravity: [f64; 3],
    goal_limits: &[[f64; 2]; ACTIONS],
) -> io::Result<StartupEntryReport> {
    if profile.start_rows.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "startup profile requires at least one qualified start row",
        ));
    }
    require_finite_slice(measured_positions, "measured_positions")?;
    if let Some(targets) = held_targets {
        require_finite_slice(targets, "held_targets")?;
    }
    for [lo, hi] in goal_limits {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "startup goal_limits must be finite with min <= max",
            ));
        }
    }
    let gravity = normalize_gravity(projected_gravity)?;
    let held = held_targets.unwrap_or(measured_positions);

    let row_count = if profile.release_prone {
        1
    } else {
        profile.start_rows.len()
    };

    let mut best: Option<(f64, StartupEntryReport)> = None;
    for row_index in 0..row_count {
        let row = &profile.start_rows[row_index];
        require_finite_slice(&row.start_positions_rad, "reference start_positions_rad")?;
        if let Some(ref_targets) = &row.reset_joint_targets_rad {
            require_finite_slice(ref_targets, "reference reset_joint_targets_rad")?;
        }
        let ref_g = normalize_gravity(row.reference_gravity)?;
        let ref_targets = row
            .reset_joint_targets_rad
            .as_ref()
            .unwrap_or(&row.start_positions_rad);
        let mut max_err = 0.0f64;
        let mut worst_joint = 0usize;
        let mut sq_sum = 0.0f64;
        let mut max_target_err = 0.0f64;
        let mut worst_target = 0usize;
        for i in 0..ACTIONS {
            let e = (row.start_positions_rad[i] - measured_positions[i]).abs();
            if e > max_err {
                max_err = e;
                worst_joint = i;
            }
            sq_sum += e * e;
            let te = (ref_targets[i] - held[i]).abs();
            if te > max_target_err {
                max_target_err = te;
                worst_target = i;
            }
        }
        let rmse = (sq_sum / ACTIONS as f64).sqrt();
        let dot = (ref_g[0] * gravity[0] + ref_g[1] * gravity[1] + ref_g[2] * gravity[2])
            .clamp(-1.0, 1.0);
        let tilt_deg = dot.acos().to_degrees();

        let score = (max_err / STARTUP_ENTRY_MAX_RAD)
            .max(rmse / STARTUP_ENTRY_RMS_RAD)
            .max(max_target_err / STARTUP_ENTRY_MAX_RAD)
            .max(tilt_deg / STARTUP_ENTRY_GRAVITY_DEG);

        let mut blocked_by = Vec::new();
        if max_err > STARTUP_ENTRY_MAX_RAD {
            blocked_by.push("joint_pose");
        }
        if rmse > STARTUP_ENTRY_RMS_RAD {
            blocked_by.push("joint_rmse");
        }
        if max_target_err > STARTUP_ENTRY_MAX_RAD {
            blocked_by.push("target_history");
        }
        if tilt_deg > STARTUP_ENTRY_GRAVITY_DEG {
            blocked_by.push("orientation");
        }
        let limit_violated = (0..ACTIONS).any(|i| {
            let lo = measured_positions[i].min(held[i]);
            let hi = measured_positions[i].max(held[i]);
            lo < goal_limits[i][0] || hi > goal_limits[i][1]
        });
        if limit_violated {
            blocked_by.push("policy_position_limit");
        }
        let report = StartupEntryReport {
            nearest_reference: row_index,
            reference_seed: row.seed,
            max_joint_error_rad: max_err,
            joint_rmse_rad: rmse,
            orientation_error_deg: tilt_deg,
            target_error_rad: max_target_err,
            worst_joint_index: worst_joint,
            worst_target_index: worst_target,
            blocked_by,
        };
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score < *best_score)
        {
            best = Some((score, report));
        }
    }

    best.map(|(_, report)| report)
        .ok_or_else(|| io::Error::other("startup entry evaluation produced no candidate"))
}

/// Hardware stall detector for prone/supine/raised-arm startup execution.
/// Trips if the actor commands its steady final target while the robot remains
/// tilted (> 20 deg) or tracking-stalled (> 0.35 rad) and stationary for >= 1.0 s.
#[derive(Clone, Debug, Default)]
pub struct StartupStallGuard {
    stalled_elapsed: Duration,
}

impl StartupStallGuard {
    pub fn reset(&mut self) {
        self.stalled_elapsed = Duration::ZERO;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        dt: Duration,
        ramp_up_active: bool,
        reached_neutral: bool,
        held_targets: &[f64; ACTIONS],
        action_offset: &[f64; ACTIONS],
        measured_positions: &[f64; ACTIONS],
        measured_velocities: &[f64; ACTIONS],
        gyro_rad_per_s: [f64; 3],
        tilt_deg: f64,
    ) -> io::Result<Duration> {
        require_finite_slice(held_targets, "held_targets")?;
        require_finite_slice(action_offset, "action_offset")?;
        require_finite_slice(measured_positions, "measured_positions")?;
        require_finite_slice(measured_velocities, "measured_velocities")?;
        require_finite_slice(&gyro_rad_per_s, "gyro_rad_per_s")?;
        if !tilt_deg.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "startup tilt_deg must be finite",
            ));
        }
        let target_error = held_targets
            .iter()
            .zip(action_offset)
            .map(|(h, o)| (h - o).abs())
            .fold(0.0f64, f64::max);
        let max_tracking = held_targets
            .iter()
            .zip(measured_positions)
            .map(|(h, q)| (h - q).abs())
            .fold(0.0f64, f64::max);
        let gyro_norm =
            (gyro_rad_per_s[0].powi(2) + gyro_rad_per_s[1].powi(2) + gyro_rad_per_s[2].powi(2))
                .sqrt();
        let max_vel = measured_velocities
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        let quiet = gyro_norm < STALL_QUIET_SPEED && max_vel < STALL_QUIET_SPEED;
        let stalled = !ramp_up_active
            && !reached_neutral
            && target_error < STALL_TARGET_ERROR_RAD
            && (tilt_deg > STALL_TILT_DEG || max_tracking > STALL_TRACKING_ERROR_RAD)
            && quiet;

        if !stalled || dt > STALL_MAX_TICK_GAP {
            self.stalled_elapsed = Duration::ZERO;
            return Ok(Duration::ZERO);
        }
        self.stalled_elapsed = self.stalled_elapsed.saturating_add(dt);
        if self.stalled_elapsed >= STALL_CONFIRM_DURATION {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "startup stalled at final target for {:.2}s (tilt={tilt_deg:.1}deg, max_tracking={max_tracking:.3}rad)",
                    self.stalled_elapsed.as_secs_f64()
                ),
            ));
        }
        Ok(self.stalled_elapsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(seed: u64, pos: f64, grav: [f64; 3]) -> StartupReferenceRow {
        StartupReferenceRow {
            seed,
            start_positions_rad: [pos; ACTIONS],
            reset_joint_targets_rad: None,
            reference_gravity: grav,
        }
    }

    #[test]
    fn startup_entry_selects_matching_row_and_blocks_mismatched_gravity_or_pose() {
        let profile = StartupProfile {
            kind: StartupPolicyKind::ProneToQuadruped,
            release_prone: false,
            start_rows: vec![row(1, 0.0, [1.0, 0.0, 0.0]), row(2, 0.5, [0.0, 0.0, -1.0])],
        };
        let limits = [[-2.0, 2.0]; ACTIONS];
        let ok =
            evaluate_startup_entry(&profile, &[0.48; ACTIONS], None, [0.0, 0.0, -1.0], &limits)
                .unwrap();
        assert!(ok.entry_ready(), "{ok:?}");
        assert_eq!(ok.nearest_reference, 1);

        // Pose matches row 1 (0.5) while gravity matches row 0 (+X): must block!
        let split =
            evaluate_startup_entry(&profile, &[0.5; ACTIONS], None, [1.0, 0.0, 0.0], &limits)
                .unwrap();
        assert!(!split.entry_ready());
        assert!(
            split.blocked_by.contains(&"orientation") || split.blocked_by.contains(&"joint_pose")
        );

        // Non-finite inputs and inverted limits must fail closed (never appear entry_ready).
        let mut nan_pos = [0.5; ACTIONS];
        nan_pos[0] = f64::NAN;
        assert_eq!(
            evaluate_startup_entry(&profile, &nan_pos, None, [0.0, 0.0, -1.0], &limits)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let mut bad_limits = limits;
        bad_limits[0] = [1.0, -1.0];
        assert_eq!(
            evaluate_startup_entry(
                &profile,
                &[0.5; ACTIONS],
                None,
                [0.0, 0.0, -1.0],
                &bad_limits
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn startup_stall_guard_rejects_non_finite_telemetry() {
        let mut guard = StartupStallGuard::default();
        let zero = [0.0; ACTIONS];
        assert_eq!(
            guard
                .observe(
                    Duration::from_millis(20),
                    false,
                    false,
                    &zero,
                    &zero,
                    &zero,
                    &zero,
                    [0.0; 3],
                    f64::NAN,
                )
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let mut nan_vel = zero;
        nan_vel[3] = f64::INFINITY;
        assert_eq!(
            guard
                .observe(
                    Duration::from_millis(20),
                    false,
                    false,
                    &zero,
                    &zero,
                    &zero,
                    &nan_vel,
                    [0.0; 3],
                    0.0,
                )
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn startup_stall_guard_trips_after_one_second_and_resets_on_gap() {
        let mut guard = StartupStallGuard::default();
        let target = [0.0; ACTIONS];
        let measured = [0.4; ACTIONS];
        let vel = [0.0; ACTIONS];
        for _ in 0..49 {
            let elapsed = guard
                .observe(
                    Duration::from_millis(20),
                    false,
                    false,
                    &target,
                    &target,
                    &measured,
                    &vel,
                    [0.0; 3],
                    25.0,
                )
                .unwrap();
            assert!(elapsed < Duration::from_secs(1));
        }
        let err = guard
            .observe(
                Duration::from_millis(20),
                false,
                false,
                &target,
                &target,
                &measured,
                &vel,
                [0.0; 3],
                25.0,
            )
            .unwrap_err();
        assert!(err.to_string().contains("startup stalled"));

        // Scheduling gap (> 40 ms) resets stall timer cleanly.
        assert_eq!(
            guard
                .observe(
                    Duration::from_millis(60),
                    false,
                    false,
                    &target,
                    &target,
                    &measured,
                    &vel,
                    [0.0; 3],
                    25.0,
                )
                .unwrap(),
            Duration::ZERO
        );
    }
}
