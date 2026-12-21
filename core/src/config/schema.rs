// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Re-exports canonical `robot-core.json` configuration schema types from
//! `onboard-robot-control-sdk::config` alongside core-internal path and digest guards.

use onboard_hardware_sdk::{
    hal_rt::MAX_BODY_JOINTS,
    hex::{format_hex_32, parse_hex_32},
    transport::is_forbidden_unix_socket_path,
};
pub use onboard_robot_control_sdk::config::{
    CONTROL_PERIOD_NS, CheckConfigReport, CoreConfig, DEFAULT_ADOPT_BUDGET_NS,
    DEFAULT_INFERENCE_BUDGET_NS, DefaultActuationConfig, KernelTimingConfig, PolicyConfigEntry,
    SafetyReflexConfig, TargetDomain, ValidatedPolicySummary, VerifiedDigests,
    compute_approval_digest_v1, pack_body_limits_f32, resolve_os_user_uid,
    resolve_os_user_uid_from_passwd_str, resolve_peer_uid, topology_body_mask,
    validate_joint_names,
};
use std::{
    io,
    path::{Component, Path, PathBuf},
};

pub(crate) fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub(crate) fn reject_forbidden_path(path: &Path, label: &str) -> io::Result<()> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() {
        return Err(invalid_data(format!("{label} must not be empty")));
    }
    if is_forbidden_unix_socket_path(&raw) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("robot-core forbids /dev/* hardware path in {label}"),
        ));
    }
    if raw.ends_with(".sqlite") || raw.ends_with(".sqlite3") || raw.ends_with(".db") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("robot-core forbids SQLite storage in {label}"),
        ));
    }
    Ok(())
}

/// Resolves a manifest-referenced path strictly relative to `base_dir` (never process CWD),
/// rejecting `/dev/*`, SQLite, and any `..` parent directory traversal.
pub(crate) fn resolve_manifest_relative_path(
    base_dir: Option<&Path>,
    raw: &Path,
    label: &str,
) -> io::Result<PathBuf> {
    reject_forbidden_path(raw, label)?;
    if raw.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{label} forbids '..' parent directory traversal"),
        ));
    }
    if raw.is_absolute() {
        Ok(raw.to_path_buf())
    } else if let Some(dir) = base_dir {
        Ok(dir.join(raw))
    } else {
        Ok(raw.to_path_buf())
    }
}

pub(crate) fn parse_labeled_digest(hex: &str, label: &str) -> io::Result<[u8; 32]> {
    parse_hex_32(hex)
        .map_err(|_| invalid_data(format!("{label} must be 64 lowercase hex characters")))
}

/// Verifies that a raw `[u8; 32]` SHA-256 digest equals the configured `[u8; 32]` digest,
/// formatting lowercase hex only on mismatch.
pub(crate) fn verify_configured_raw_digest(
    actual: &[u8; 32],
    expected: &[u8; 32],
    subject: &str,
    configured_field: &str,
) -> io::Result<()> {
    if actual != expected {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "{subject} SHA-256 ({}) differs from configured {configured_field} ({})",
                format_hex_32(actual),
                format_hex_32(expected),
            ),
        ));
    }
    Ok(())
}

/// Parses a verified 64-char lowercase hex SHA-256 digest into `[u8; 32]` and verifies it against
/// the configured `[u8; 32]` digest.
pub(crate) fn verify_configured_hex_digest(
    actual_hex: &str,
    expected: &[u8; 32],
    subject: &str,
    configured_field: &str,
) -> io::Result<()> {
    let actual = parse_hex_32(actual_hex)
        .map_err(|_| invalid_data(format!("{subject} SHA-256 is not valid lowercase hex")))?;
    verify_configured_raw_digest(&actual, expected, subject, configured_field)
}

/// Validates that every active joint target in `mask` lies within verified physical limits
/// `[lo, hi]` with zero heap allocations.
pub(crate) fn check_joint_targets_within_limits(
    mask: u32,
    targets: &[f32; MAX_BODY_JOINTS],
    body_limits: &[[f32; 2]; MAX_BODY_JOINTS],
) -> Result<(), &'static str> {
    for i in 0..MAX_BODY_JOINTS {
        if ((mask >> i) & 1) == 0 {
            continue;
        }
        let [lo, hi] = body_limits[i];
        let v = targets[i];
        if !lo.is_finite() || !hi.is_finite() || lo >= hi || !v.is_finite() || v < lo || v > hi {
            return Err("joint target exceeds verified physical joint limits");
        }
    }
    Ok(())
}
