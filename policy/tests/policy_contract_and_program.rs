// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `onboard-robot-control-policy` contracts, B08 reference-bank aliasing,
//! self-contained command semantics alignment, and entry pose file validation.

use onboard_robot_control_policy::{
    ActionHistoryReset, EntryPoseSpec, EntryPosesFile, HistoryLayout, ObservationTerm,
    PolicyIoContract, SelfContainedProgram, TensorSpec, validate_reference_bank_json,
    validate_self_contained_command_semantics,
};
use std::{io, time::Duration};

#[test]
fn reference_bank_accepts_target_home_and_quadrupedal_home_alias_and_rejects_dual_or_unknown() {
    let make_json = |home_key: Option<&str>, extra_key: Option<&str>| {
        let mut obj = serde_json::json!({
            "schema_version": 2,
            "reference_kind": "posture_endpoints",
            "physics_timestep_s": 0.002,
            "execution_timing": {
                "settle_s": 0.2,
                "duration_s": 1.7,
                "tail_s": 3.0,
                "completion_deadline_s": 3.0
            },
            "teacher_validation": {
                "accepted": true,
                "execution_timing": {
                    "settle_s": 0.2,
                    "duration_s": 1.7,
                    "tail_s": 3.0,
                    "completion_deadline_s": 3.0
                }
            },
            "reset_validation": { "ready": true },
            "poses": [
                {
                    "phase": 0.0,
                    "pitch_rad": 0.0,
                    "target_height_m": 0.24,
                    "joint_positions": { "j0": 0.1 },
                    "reset_joint_targets": { "j0": 0.1 }
                },
                {
                    "phase": 1.0,
                    "pitch_rad": 0.56,
                    "target_height_m": 0.19,
                    "joint_positions": { "j0": 0.2 },
                    "reset_joint_targets": { "j0": 0.2 }
                }
            ],
            "body_reference": [
                { "phase": 0.0, "pitch_rad": 0.0, "target_height_m": 0.24 },
                { "phase": 1.0, "pitch_rad": 0.56, "target_height_m": 0.19 }
            ]
        });
        let map = obj.as_object_mut().unwrap();
        if let Some(key) = home_key {
            map.insert(
                key.into(),
                serde_json::json!({
                    "joint_positions": { "j0": 0.1 },
                    "hold_joint_targets": { "j0": 0.1 }
                }),
            );
        }
        if let Some(key) = extra_key {
            map.insert(key.into(), serde_json::json!(123));
        }
        serde_json::to_string(&obj).unwrap()
    };

    validate_reference_bank_json(&make_json(Some("target_home"), None))
        .expect("canonical target_home must pass");
    validate_reference_bank_json(&make_json(Some("quadrupedal_home"), None))
        .expect("read-only B08 quadrupedal_home alias must pass");
    assert!(
        validate_reference_bank_json(&make_json(Some("quadrupedal_home"), Some("unknown")))
            .is_err()
    );
    assert!(validate_reference_bank_json(&make_json(None, None)).is_err());

    let dual_key = r#"{
        "schema_version": 2,
        "reference_kind": "posture_endpoints",
        "physics_timestep_s": 0.002,
        "execution_timing": { "settle_s": 0.2, "duration_s": 1.0, "tail_s": 0.2, "completion_deadline_s": 2.0 },
        "teacher_validation": {
            "accepted": true,
            "execution_timing": { "settle_s": 0.2, "duration_s": 1.0, "tail_s": 0.2, "completion_deadline_s": 2.0 }
        },
        "reset_validation": {},
        "poses": [
            { "phase": 0.0, "pitch_rad": 0.0, "target_height_m": 0.3, "joint_positions": {}, "reset_joint_targets": {} },
            { "phase": 1.0, "pitch_rad": 0.0, "target_height_m": 0.5, "joint_positions": {}, "reset_joint_targets": {} }
        ],
        "body_reference": [],
        "target_home": { "joint_positions": { "j0": 0.1 }, "hold_joint_targets": { "j0": 0.1 } },
        "quadrupedal_home": { "joint_positions": { "j0": 0.2 }, "hold_joint_targets": { "j0": 0.2 } }
    }"#;
    let err = validate_reference_bank_json(dual_key).unwrap_err();
    assert!(
        err.to_string().contains("duplicate field"),
        "co-occurring target_home and quadrupedal_home must reject as duplicate field: {err}"
    );
}

#[test]
fn self_contained_command_semantics_alignment_and_serde_defaults_fail_closed() {
    let contract_with = |semantics: &str| PolicyIoContract {
        contract_version: 2,
        model_version: "test".into(),
        sha256: "a".repeat(64),
        input: TensorSpec {
            name: "obs".into(),
            dtype: "float32".into(),
            shape: [1, 10],
        },
        output: TensorSpec {
            name: "actions".into(),
            dtype: "float32".into(),
            shape: [1, 1],
        },
        observation_terms: vec![
            ObservationTerm::BaseAngularVelocity { delay_ticks: 0 },
            ObservationTerm::ProjectedGravity { delay_ticks: 0 },
            ObservationTerm::JointPositions { delay_ticks: 0 },
            ObservationTerm::JointVelocities { delay_ticks: 0 },
            ObservationTerm::PreviousActions,
            ObservationTerm::Command {
                width: 1,
                channel_ids: Vec::new(),
            },
        ],
        history_layout: HistoryLayout::SingleStep,
        command_semantics: semantics.into(),
        position_joints: vec!["j0".into()],
        velocity_joints: vec!["j0".into()],
        action_joints: vec!["j0".into()],
        action_history_reset: ActionHistoryReset::ZeroAction,
    };
    let source_with = |ramp: Option<Duration>| SelfContainedProgram {
        period: Duration::from_millis(20),
        tracking_angular_speed_rad_per_s: 2.5,
        target_projected_gravity: Some([0.0, 0.0, -1.0]),
        phase_ramp_duration: ramp,
    };

    validate_self_contained_command_semantics(&contract_with("zero_command"), &source_with(None))
        .expect("zero_command without phase_ramp_duration must pass");
    validate_self_contained_command_semantics(
        &contract_with("normalized_phase"),
        &source_with(Some(Duration::from_secs(2))),
    )
    .expect("normalized_phase with phase_ramp_duration must pass");

    for (semantics, ramp) in [
        ("normalized_phase", None),
        ("zero_command", Some(Duration::from_secs(2))),
        ("vx,vy,wz", None),
        ("vx,vy,wz", Some(Duration::from_secs(2))),
    ] {
        let err = validate_self_contained_command_semantics(
            &contract_with(semantics),
            &source_with(ramp),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    let without_ramp: SelfContainedProgram = serde_json::from_value(serde_json::json!({
        "period": { "secs": 0, "nanos": 20_000_000 },
        "tracking_angular_speed_rad_per_s": 2.5
    }))
    .expect("omitted phase_ramp_duration defaults to None");
    assert_eq!(without_ramp.phase_ramp_duration, None);
    let serialized = serde_json::to_value(without_ramp).unwrap();
    assert!(serialized.get("phase_ramp_duration").is_none());
}

#[test]
fn entry_poses_file_validation_checks_schema_and_non_empty() {
    let valid = EntryPosesFile {
        schema_version: 1,
        poses: vec![EntryPoseSpec {
            seed: Some(0),
            projected_gravity: [0.0, 0.0, -1.0],
            joint_positions_rad: None,
            reset_joint_targets_rad: None,
        }],
    };
    valid.validate().unwrap();
    assert!(
        EntryPosesFile {
            schema_version: 2,
            poses: valid.poses.clone(),
        }
        .validate()
        .is_err()
    );
    assert!(
        EntryPosesFile {
            schema_version: 1,
            poses: Vec::new(),
        }
        .validate()
        .is_err()
    );
}

#[test]
fn round2_ssot_self_contained_validator_reflex_layout_and_interval_intersection() {
    use onboard_robot_control_policy::{
        ActionHistoryReset, CONTRACT_VERSION, HistoryLayout, ObservationTerm, PolicyIoContract,
        ReflexFrameLayout, SelfContainedProgram, SettlingLimits, TensorSpec,
        intersect_finite_intervals, validate_finite_interval, validate_self_contained_program,
    };
    use std::time::Duration;

    // R2-04: Pure-data self-contained validator rejects non-multiple ramp & settling durations.
    let contract = PolicyIoContract {
        contract_version: CONTRACT_VERSION,
        model_version: "supine".into(),
        sha256: "b".repeat(64),
        input: TensorSpec {
            name: "obs".into(),
            dtype: "float32".into(),
            shape: [1, 4],
        },
        output: TensorSpec {
            name: "act".into(),
            dtype: "float32".into(),
            shape: [1, 1],
        },
        observation_terms: vec![
            ObservationTerm::ProjectedGravity { delay_ticks: 0 },
            ObservationTerm::JointPositions { delay_ticks: 0 },
        ],
        history_layout: HistoryLayout::SingleStep,
        command_semantics: "normalized_phase".into(),
        position_joints: vec!["j0".into()],
        velocity_joints: vec!["j0".into()],
        action_joints: vec!["j0".into()],
        action_history_reset: ActionHistoryReset::ZeroAction,
    };
    let good_settling = SettlingLimits {
        stable_for: Duration::from_millis(200),
        readiness_timeout: Duration::from_millis(1000),
        max_sample_gap: Duration::from_millis(100),
        stable_sample_gap: Duration::from_millis(40),
        gravity_error_rad: 0.25,
        angular_speed_rad_per_s: 0.6,
        max_joint_error_rad: None,
        joint_rmse_rad: None,
        max_joint_speed_rad_per_s: None,
        hold_gravity_error_rad: None,
    };
    let bad_ramp = SelfContainedProgram {
        period: Duration::from_millis(20),
        tracking_angular_speed_rad_per_s: 5.0,
        target_projected_gravity: None,
        phase_ramp_duration: Some(Duration::from_millis(21)),
    };
    assert!(validate_self_contained_program(&contract, bad_ramp, good_settling).is_err());

    let bad_omega = SelfContainedProgram {
        period: Duration::from_millis(20),
        tracking_angular_speed_rad_per_s: 1e200, // finite, but omega^2 overflows to inf!
        target_projected_gravity: None,
        phase_ramp_duration: Some(Duration::from_millis(400)),
    };
    assert!(validate_self_contained_program(&contract, bad_omega, good_settling).is_err());

    let good_prog = SelfContainedProgram {
        period: Duration::from_millis(20),
        tracking_angular_speed_rad_per_s: 5.0,
        target_projected_gravity: None,
        phase_ramp_duration: Some(Duration::from_millis(400)),
    };
    let mut bad_settling = good_settling;
    bad_settling.stable_for = Duration::from_millis(210); // not multiple of 20ms
    assert!(validate_self_contained_program(&contract, good_prog, bad_settling).is_err());

    let validated = validate_self_contained_program(&contract, good_prog, good_settling).unwrap();
    assert_eq!(validated.schedule.slots.get(), (400 + 1000) / 20);

    // R2-07: Single SSOT ReflexFrameLayout offsets.
    let fl_base = ReflexFrameLayout::new(6, false).unwrap();
    assert_eq!(fl_base.signal_count, 24);
    assert_eq!(fl_base.frame_dim, 72);
    assert_eq!(fl_base.remaining_slot_offset, None);
    assert_eq!(fl_base.q_signal(2), 8);
    assert_eq!(fl_base.dq_signal(2), 14);
    assert_eq!(fl_base.adopted_target_signal(2), 20);
    assert_eq!(fl_base.valid_index(20), 44);
    assert_eq!(fl_base.age_index(20), 68);
    let fl_rem = ReflexFrameLayout::from_contract_dims(6, 73).unwrap();
    assert_eq!(fl_rem.remaining_slot_offset, Some(72));
    assert!(ReflexFrameLayout::from_contract_dims(6, 74).is_err());

    // R2-08: Strict finite interval intersection rejects degenerate [1, 1] and f32-collapsed intervals.
    assert_eq!(intersect_finite_intervals([0.0, 1.0], [1.0, 2.0]), None);
    assert_eq!(validate_finite_interval([1.0, 1.0]), None);
    assert_eq!(validate_finite_interval([1.0, 1.0 + 1e-12]), None);
    assert_eq!(
        intersect_finite_intervals([-1.0, 0.5], [-0.25, 1.0]),
        Some([-0.25, 0.5])
    );
}

#[test]
fn r3_04_r3_09_reference_command_layout_parity_and_reset_validation_endpoint_checks() {
    use onboard_robot_control_policy::{
        NICE_FALLBACK_PRIORITY, ReferenceCommandField, parse_reference_command_layout,
        validate_reference_bank_reset_validation,
    };

    const {
        assert!(NICE_FALLBACK_PRIORITY < 0);
    }

    // R3-04: Strict reference command_semantics parsing & Command width parity.
    let canonical =
        parse_reference_command_layout("phase,target_pitch_rad,target_height_m", 3).unwrap();
    assert_eq!(
        canonical.as_slice(),
        &[
            ReferenceCommandField::Phase,
            ReferenceCommandField::TargetPitchRad,
            ReferenceCommandField::TargetHeightM,
        ]
    );
    let reordered = parse_reference_command_layout("target_pitch_rad,phase", 2).unwrap();
    assert_eq!(
        reordered.as_slice(),
        &[
            ReferenceCommandField::TargetPitchRad,
            ReferenceCommandField::Phase,
        ]
    );
    // Reject mismatched width (no silent truncation or zero-padding), duplicate, or unknown fields.
    for (semantics, width) in [
        ("phase,target_pitch_rad,target_height_m", 2),
        ("phase,target_pitch_rad,target_height_m", 4),
        ("phase,target_pitch_rad,target_height_m", 0),
        ("phase,phase", 2),
        ("phase,unknown_field,target_height_m", 3),
        ("", 0),
    ] {
        assert_eq!(
            parse_reference_command_layout(semantics, width)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData,
            "must reject semantics={semantics:?} width={width}"
        );
    }

    // R3-09: reset_validation must match declared endpoint pose names, endpoint_0/endpoint_1,
    // or motion_contract endpoints — never arbitrary 2-key maps like {"foo": true, "bar": true}!
    let make_ref = |pose_names: [Option<&str>; 2], rv: serde_json::Value| {
        let mut p0 = serde_json::json!({
            "phase": 0.0,
            "pitch_rad": 0.0,
            "target_height_m": 0.24,
            "joint_positions": { "j0": 0.1 },
            "reset_joint_targets": { "j0": 0.1 }
        });
        let mut p1 = serde_json::json!({
            "phase": 1.0,
            "pitch_rad": 0.56,
            "target_height_m": 0.19,
            "joint_positions": { "j0": 0.2 },
            "reset_joint_targets": { "j0": 0.2 }
        });
        if let Some(n0) = pose_names[0] {
            p0.as_object_mut().unwrap().insert("name".into(), n0.into());
        }
        if let Some(n1) = pose_names[1] {
            p1.as_object_mut().unwrap().insert("name".into(), n1.into());
        }
        serde_json::to_string(&serde_json::json!({
            "schema_version": 2,
            "reference_kind": "posture_endpoints",
            "physics_timestep_s": 0.005,
            "execution_timing": { "settle_s": 0.2, "duration_s": 1.7, "tail_s": 3.0, "completion_deadline_s": 3.0 },
            "teacher_validation": {
                "accepted": true,
                "execution_timing": { "settle_s": 0.2, "duration_s": 1.7, "tail_s": 3.0, "completion_deadline_s": 3.0 }
            },
            "reset_validation": rv,
            "poses": [p0, p1],
            "body_reference": [
                { "phase": 0.0, "pitch_rad": 0.0, "target_height_m": 0.24 },
                { "phase": 1.0, "pitch_rad": 0.56, "target_height_m": 0.19 }
            ],
            "target_home": {
                "joint_positions": { "j0": 0.1 },
                "hold_joint_targets": { "j0": 0.1 }
            }
        }))
        .unwrap()
    };

    // Valid contract-derived endpoints (matches real transition-reference.json).
    validate_reference_bank_reset_validation(
        &make_ref(
            [None, None],
            serde_json::json!({ "pose_a_ready": true, "pose_b_ready": true }),
        ),
        "pose_a_to_pose_b_v1",
    )
    .unwrap();
    // Valid canonical endpoint_0/endpoint_1 keys.
    validate_reference_bank_reset_validation(
        &make_ref(
            [None, None],
            serde_json::json!({ "endpoint_0": true, "endpoint_1": true }),
        ),
        "custom_contract_v1",
    )
    .unwrap();
    // Valid explicit pose names.
    validate_reference_bank_reset_validation(
        &make_ref(
            [Some("stand"), Some("crouch")],
            serde_json::json!({ "stand_ready": true, "crouch_ready": true }),
        ),
        "custom_contract_v1",
    )
    .unwrap();

    // Arbitrary unrelated keys MUST fail closed!
    assert_eq!(
        validate_reference_bank_reset_validation(
            &make_ref(
                [None, None],
                serde_json::json!({ "arbitrary_a": true, "arbitrary_b": true }),
            ),
            "pose_a_to_pose_b_v1",
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );
    // Mismatched explicit pose names or false flag MUST fail closed!
    assert_eq!(
        validate_reference_bank_reset_validation(
            &make_ref(
                [Some("stand"), Some("crouch")],
                serde_json::json!({ "stand_ready": true, "other_ready": true }),
            ),
            "stand_to_crouch_v1",
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        validate_reference_bank_reset_validation(
            &make_ref(
                [None, None],
                serde_json::json!({ "pose_a_ready": true, "pose_b_ready": false }),
            ),
            "pose_a_to_pose_b_v1",
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::InvalidData
    );
}
