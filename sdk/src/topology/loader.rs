// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Single-pass parser, SHA-256 verifier, and interval intersector for canonical
//! `topology.json` + optional `limits.json`.

use super::model::{
    DEFAULT_CONTROL_HZ, ResolvedBodyJoint, ResolvedElectricalLimits, ResolvedGimbalAxis,
    ResolvedGimbalConfig, ResolvedPlatformTopology, TopologyLoadOptions,
};
use crate::protocol::{intersect_finite_intervals, validate_finite_interval};
use onboard_hardware_sdk::{
    hal_rt::{GimbalAxis, MAX_BODY_JOINTS, MAX_GIMBAL_AXES, deg_limit_to_inward_rad_f32},
    hex::format_hex_32,
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, io, path::Path};

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn digest_raw_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn verify_expected_digest(
    actual: &[u8; 32],
    expected: &[u8; 32],
    subject: &str,
    field: &str,
) -> io::Result<()> {
    if actual != expected {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "{subject} SHA-256 ({}) differs from configured {field} ({})",
                format_hex_32(actual),
                format_hex_32(expected),
            ),
        ));
    }
    Ok(())
}

fn parse_optional_joint_limits(
    map: &Map<String, Value>,
    name: &str,
    label: &str,
) -> io::Result<Option<[f64; 2]>> {
    let has_rad = map.contains_key("min_rad") || map.contains_key("max_rad");
    let has_deg = map.contains_key("min_deg") || map.contains_key("max_deg");
    if has_rad && has_deg {
        return Err(invalid_data(format!(
            "{label} joint {name} must not declare both *_rad and *_deg limits"
        )));
    }
    if has_deg {
        return match (map.get("min_deg"), map.get("max_deg")) {
            (Some(lo_val), Some(hi_val)) => {
                let lo = lo_val.as_f64().ok_or_else(|| {
                    invalid_data(format!("{label} joint {name} min_deg must be numeric"))
                })?;
                let hi = hi_val.as_f64().ok_or_else(|| {
                    invalid_data(format!("{label} joint {name} max_deg must be numeric"))
                })?;
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return Err(invalid_data(format!(
                        "{label} joint {name} degree limits [{lo}, {hi}] must be finite with min_deg < max_deg"
                    )));
                }
                let rad = [
                    f64::from(deg_limit_to_inward_rad_f32(lo, false)),
                    f64::from(deg_limit_to_inward_rad_f32(hi, true)),
                ];
                let valid = validate_finite_interval(rad).ok_or_else(|| {
                    invalid_data(format!(
                        "{label} joint {name} degree limits [{lo}, {hi}] inward radian interval is empty"
                    ))
                })?;
                Ok(Some(valid))
            }
            _ => Err(invalid_data(format!(
                "{label} joint {name} must declare both min_deg and max_deg or neither"
            ))),
        };
    }
    match (map.get("min_rad"), map.get("max_rad")) {
        (Some(lo_val), Some(hi_val)) => {
            let lo = lo_val.as_f64().ok_or_else(|| {
                invalid_data(format!("{label} joint {name} min_rad must be numeric"))
            })?;
            let hi = hi_val.as_f64().ok_or_else(|| {
                invalid_data(format!("{label} joint {name} max_rad must be numeric"))
            })?;
            let valid = validate_finite_interval([lo, hi]).ok_or_else(|| {
                invalid_data(format!(
                    "{label} joint {name} limits [{lo}, {hi}] must be finite with min_rad < max_rad"
                ))
            })?;
            Ok(Some(valid))
        }
        (None, None) => Ok(None),
        _ => Err(invalid_data(format!(
            "{label} joint {name} must declare both min_rad and max_rad or neither"
        ))),
    }
}

fn parse_limit_pair_array(val: &Value, label: &str, to_radians: bool) -> io::Result<[f64; 2]> {
    let arr = val
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| invalid_data(format!("{label} must be a 2-element numeric array")))?;
    let lo_raw = arr[0]
        .as_f64()
        .ok_or_else(|| invalid_data(format!("{label}[0] must be numeric")))?;
    let hi_raw = arr[1]
        .as_f64()
        .ok_or_else(|| invalid_data(format!("{label}[1] must be numeric")))?;
    let [lo, hi] = validate_finite_interval([lo_raw, hi_raw]).ok_or_else(|| {
        invalid_data(format!(
            "{label} [{lo_raw}, {hi_raw}] must be finite with min < max"
        ))
    })?;
    if to_radians {
        let rad = [
            f64::from(deg_limit_to_inward_rad_f32(lo, false)),
            f64::from(deg_limit_to_inward_rad_f32(hi, true)),
        ];
        validate_finite_interval(rad).ok_or_else(|| {
            invalid_data(format!(
                "{label} [{lo_raw}, {hi_raw}] inward radian interval is empty"
            ))
        })
    } else {
        Ok([lo, hi])
    }
}

fn parse_resolved_gimbal_limits(
    obj: &Map<String, Value>,
) -> io::Result<[Option<[f64; 2]>; MAX_GIMBAL_AXES]> {
    let mut out: [Option<[f64; 2]>; MAX_GIMBAL_AXES] = Default::default();
    let Some(gimbal_val) = obj.get("gimbal") else {
        return Ok(out);
    };
    let gimbal = gimbal_val
        .as_object()
        .ok_or_else(|| invalid_data("resolved_limits_path 'gimbal' field must be a JSON object"))?;
    for axis in GimbalAxis::ALL {
        let slot = axis.slot();
        let name = axis.as_str();
        let deg_key = format!("{name}_deg");
        let rad_key = format!("{name}_rad");
        match (gimbal.get(&deg_key), gimbal.get(&rad_key)) {
            (Some(_), Some(_)) => {
                return Err(invalid_data(format!(
                    "resolved_limits_path gimbal declares both {deg_key} and {rad_key}"
                )));
            }
            (Some(v), None) => {
                out[slot] = Some(parse_limit_pair_array(
                    v,
                    &format!("resolved_limits_path.gimbal.{deg_key}"),
                    true,
                )?);
            }
            (None, Some(v)) => {
                out[slot] = Some(parse_limit_pair_array(
                    v,
                    &format!("resolved_limits_path.gimbal.{rad_key}"),
                    false,
                )?);
            }
            (None, None) => {}
        }
    }
    Ok(out)
}

/// Parses and validates canonical `topology.json` raw bytes in a single pass.
pub fn parse_topology_bytes(
    bytes: &[u8],
    expected_topology_sha256: Option<&[u8; 32]>,
) -> io::Result<ResolvedPlatformTopology> {
    let topology_sha256 = digest_raw_bytes(bytes);
    if let Some(expected) = expected_topology_sha256 {
        verify_expected_digest(
            &topology_sha256,
            expected,
            "topology_path",
            "topology_sha256",
        )?;
    }

    let doc: Value = serde_json::from_slice(bytes)
        .map_err(|e| invalid_data(format!("invalid topology_path JSON: {e}")))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| invalid_data("topology_path JSON root must be an object"))?;

    let control_hz = match obj.get("control_hz") {
        Some(val) => val
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&hz| hz > 0)
            .ok_or_else(|| invalid_data("topology_path control_hz must be a positive integer"))?,
        None => DEFAULT_CONTROL_HZ,
    };

    let arr = obj.get("joints").and_then(Value::as_array).ok_or_else(|| {
        invalid_data("topology_path JSON must declare a canonical 'joints' array")
    })?;

    let mut seen_names = BTreeSet::new();
    let mut body_joints: Vec<ResolvedBodyJoint> = Vec::new();
    let mut gimbal_axes: [Option<ResolvedGimbalAxis>; MAX_GIMBAL_AXES] = Default::default();
    let mut gimbal_count: usize = 0;
    let mut body_has_any_limits = false;
    let mut body_has_all_limits = true;

    for (array_pos, entry) in arr.iter().enumerate() {
        let map = entry
            .as_object()
            .ok_or_else(|| invalid_data("topology_path joints entries must be JSON objects"))?;
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data("topology_path joints entry missing string name"))?;
        if name.trim().is_empty() || !seen_names.insert(name) {
            return Err(invalid_data(
                "topology_path joints names must be non-empty and unique",
            ));
        }
        let domain = map
            .get("domain")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data("topology_path joints entry missing string domain"))?;
        if domain != "body" && domain != "gimbal" {
            return Err(invalid_data(format!(
                "topology_path joints entry {name} has invalid domain '{domain}' (expected 'body' or 'gimbal')"
            )));
        }
        let raw_idx = map
            .get("assembly_index")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid_data("topology_path joints entry missing u64 assembly_index"))?;
        let idx = usize::try_from(raw_idx)
            .map_err(|_| invalid_data("topology_path assembly_index overflow"))?;
        if idx != array_pos {
            return Err(invalid_data(format!(
                "topology_path joint {name} assembly_index ({idx}) disagrees with array position ({array_pos})"
            )));
        }
        let limits_rad = parse_optional_joint_limits(map, name, "topology_path")?;
        if domain == "body" {
            if gimbal_count > 0 || body_joints.len() != array_pos {
                return Err(invalid_data(
                    "topology_path body joints must form a contiguous prefix starting at index 0",
                ));
            }
            if body_joints.len() >= MAX_BODY_JOINTS {
                return Err(invalid_data(
                    "topology_path joints must declare 1..=23 body joints",
                ));
            }
            if limits_rad.is_some() {
                body_has_any_limits = true;
            } else {
                body_has_all_limits = false;
            }
            body_joints.push(ResolvedBodyJoint {
                assembly_index: idx,
                name: name.to_owned(),
                limits_rad,
            });
        } else {
            if gimbal_count >= MAX_GIMBAL_AXES {
                return Err(invalid_data(
                    "topology_path joints exceeds MAX_GIMBAL_AXES gimbal entries",
                ));
            }
            let raw_role = map.get("role").and_then(Value::as_str).ok_or_else(|| {
                invalid_data(format!(
                    "topology_path gimbal joint {name} requires explicit string role"
                ))
            })?;
            let axis = GimbalAxis::from_role(raw_role).ok_or_else(|| {
                invalid_data(format!(
                    "topology_path gimbal joint has unknown role '{raw_role}' (expected yaw/pitch/roll or gimbal_yaw/gimbal_pitch/gimbal_roll)"
                ))
            })?;
            let slot = axis.slot();
            if gimbal_axes[slot].is_some() {
                return Err(invalid_data(format!(
                    "topology_path gimbal slot {slot} declared more than once"
                )));
            }
            gimbal_axes[slot] = Some(ResolvedGimbalAxis {
                name: name.to_owned(),
                role: axis.as_str().to_owned(),
                limits_rad,
            });
            gimbal_count += 1;
        }
    }

    if body_joints.is_empty() || body_joints.len() > MAX_BODY_JOINTS {
        return Err(invalid_data(
            "topology_path joints must declare 1..=23 body joints",
        ));
    }
    if body_has_any_limits && !body_has_all_limits {
        return Err(invalid_data(
            "topology_path body joints must either all declare min_rad/max_rad or omit them",
        ));
    }
    if let Some(declared_count) = obj.get("body_joints_count") {
        let count = declared_count
            .as_u64()
            .ok_or_else(|| invalid_data("topology_path body_joints_count must be an integer"))?;
        if count != body_joints.len() as u64 {
            return Err(invalid_data(format!(
                "topology_path body_joints_count ({count}) disagrees with parsed body joints ({})",
                body_joints.len()
            )));
        }
    }

    Ok(ResolvedPlatformTopology {
        body_joints,
        gimbal: ResolvedGimbalConfig { axes: gimbal_axes },
        control_hz,
        topology_sha256,
        limits_sha256: None,
        electrical_limits: None,
    })
}

/// Parses canonical `limits.json` raw bytes in a single pass, verifies optional SHA-256, and
/// intersects body & gimbal physical limits onto `topology` fail-closed.
pub fn apply_limits_bytes(
    topology: &mut ResolvedPlatformTopology,
    bytes: &[u8],
    expected_limits_sha256: Option<&[u8; 32]>,
) -> io::Result<()> {
    let limits_sha256 = digest_raw_bytes(bytes);
    if let Some(expected) = expected_limits_sha256 {
        verify_expected_digest(
            &limits_sha256,
            expected,
            "resolved_limits_path",
            "resolved_limits_sha256",
        )?;
    }

    let doc: Value = serde_json::from_slice(bytes)
        .map_err(|e| invalid_data(format!("invalid resolved_limits_path JSON: {e}")))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| invalid_data("resolved_limits_path JSON root must be an object"))?;

    let arr = obj
        .get("body_joints")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            invalid_data(
                "resolved_limits_path JSON must declare 'body_joints' with per-joint min_rad/max_rad",
            )
        })?;
    if arr.len() != topology.body_joints.len() {
        return Err(invalid_data(format!(
            "resolved_limits_path body_joints count ({}) differs from topology body joints ({})",
            arr.len(),
            topology.body_joints.len()
        )));
    }

    let mut next_body_limits = Vec::with_capacity(arr.len());
    for (idx, (entry, topo_joint)) in arr.iter().zip(&topology.body_joints).enumerate() {
        let map = entry.as_object().ok_or_else(|| {
            invalid_data("resolved_limits_path body_joints entries must be JSON objects")
        })?;
        if let Some(raw_idx) = map.get("assembly_index") {
            let parsed = raw_idx
                .as_u64()
                .ok_or_else(|| invalid_data("resolved_limits_path assembly_index must be u64"))?;
            if parsed != idx as u64 {
                return Err(invalid_data(format!(
                    "resolved_limits_path body_joints[{idx}] assembly_index ({parsed}) disagrees with array index"
                )));
            }
        }
        let name = map
            .get("joint")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_data("resolved_limits_path body_joints entry missing joint"))?;
        if name != topo_joint.name {
            return Err(invalid_data(format!(
                "resolved_limits_path body_joints[{idx}] ({name}) differs from topology body joint ({})",
                topo_joint.name
            )));
        }
        let from_limits = parse_optional_joint_limits(map, name, "resolved_limits_path")?
            .ok_or_else(|| {
                invalid_data(format!(
                    "resolved_limits_path body_joints[{idx}] ({name}) missing min_rad/max_rad"
                ))
            })?;
        let merged = match topo_joint.limits_rad {
            Some(from_topo) => intersect_finite_intervals(from_topo, from_limits).ok_or_else(|| {
                invalid_data(format!(
                    "intersected topology_path and resolved_limits_path limits for {name} are empty"
                ))
            })?,
            None => from_limits,
        };
        next_body_limits.push(merged);
    }

    let gimbal_from_limits = parse_resolved_gimbal_limits(obj)?;
    let mut next_gimbal_limits: [Option<[f64; 2]>; MAX_GIMBAL_AXES] = Default::default();
    for slot in 0..MAX_GIMBAL_AXES {
        let from_topo = topology.gimbal.axes[slot]
            .as_ref()
            .and_then(|a| a.limits_rad);
        next_gimbal_limits[slot] = match (from_topo, gimbal_from_limits[slot]) {
            (None, None) => None,
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (Some(a), Some(b)) => {
                let label = topology.gimbal.axes[slot]
                    .as_ref()
                    .map_or("gimbal_axis", |g| g.name.as_str());
                let intersected = intersect_finite_intervals(a, b).ok_or_else(|| {
                    invalid_data(format!(
                        "intersected topology_path and resolved_limits_path gimbal limits for {label} are empty"
                    ))
                })?;
                Some(intersected)
            }
        };
    }

    let electrical_limits = obj
        .get("electrical_protection")
        .and_then(Value::as_object)
        .map(|ep| {
            let pos_f64 = |k: &str| {
                ep.get(k)
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0)
            };
            let max_temp = ep
                .get("max_temperature_c")
                .and_then(Value::as_i64)
                .and_then(|v| i16::try_from(v).ok())
                .filter(|&v| v > 0);
            ResolvedElectricalLimits {
                min_supply_voltage_v: pos_f64("min_supply_voltage_v"),
                hard_min_supply_voltage_v: pos_f64("hard_min_supply_voltage_v"),
                max_supply_voltage_v: pos_f64("max_supply_voltage_v"),
                max_temperature_c: max_temp,
                max_phase_current_a: pos_f64("max_phase_current_a"),
                max_fleet_current_a: pos_f64("max_fleet_current_a"),
            }
        });

    // Commit atomically after all validations succeed.
    for (joint, lim) in topology.body_joints.iter_mut().zip(next_body_limits) {
        joint.limits_rad = Some(lim);
    }
    for (axis_opt, lim_opt) in topology.gimbal.axes.iter_mut().zip(next_gimbal_limits) {
        if let Some(axis) = axis_opt.as_mut() {
            axis.limits_rad = lim_opt;
        }
    }
    topology.limits_sha256 = Some(limits_sha256);
    topology.electrical_limits = electrical_limits;
    Ok(())
}

/// Loads and validates canonical `topology.json` from disk in a single read pass.
pub fn load_topology_file(
    topology_path: &Path,
    expected_topology_sha256: Option<&[u8; 32]>,
) -> io::Result<ResolvedPlatformTopology> {
    let bytes = fs::read(topology_path)?;
    parse_topology_bytes(&bytes, expected_topology_sha256)
}

/// Loads, verifies, and intersects canonical `topology.json` and optional `limits.json`
/// in a single read pass per file, enforcing all configured digest, joint-order, and limit
/// completeness invariants fail-closed.
pub fn load_verified_topology_and_limits(
    topology_path: &Path,
    limits_path: Option<&Path>,
    options: TopologyLoadOptions<'_>,
) -> io::Result<ResolvedPlatformTopology> {
    let mut resolved = load_topology_file(topology_path, options.expected_topology_sha256)?;
    if let Some(expected_names) = options.expected_body_joints {
        let actual_matches = resolved.body_joints.len() == expected_names.len()
            && resolved
                .body_joints
                .iter()
                .zip(expected_names)
                .all(|(j, exp)| j.name == *exp);
        if !actual_matches {
            return Err(invalid_data(
                "joint_names does not match authoritative topology_path body joint order",
            ));
        }
    }
    if let Some(lp) = limits_path {
        let bytes = fs::read(lp)?;
        apply_limits_bytes(&mut resolved, &bytes, options.expected_limits_sha256)?;
    }
    if options.require_body_limits && resolved.body_joints.iter().any(|j| j.limits_rad.is_none()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "authoritative body joint limits are required from resolved_limits_path or topology_path",
        ));
    }
    if options.require_gimbal_limits {
        for (slot, axis_opt) in resolved.gimbal.axes.iter().enumerate() {
            if let Some(axis) = axis_opt
                && axis.limits_rad.is_none()
            {
                return Err(invalid_data(format!(
                    "gimbal joint {} (slot {slot}) missing authoritative physical limits from resolved_limits_path or topology_path",
                    axis.name
                )));
            }
        }
    }
    Ok(resolved)
}
