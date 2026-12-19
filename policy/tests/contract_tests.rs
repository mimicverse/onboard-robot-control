// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Unit tests for `PolicyIoContract` layout resolution, raw-byte digest invariance, and ONNX checks.

use onboard_robot_control_policy::{
    ActionHistoryReset, HistoryLayout, ObservationTerm, PolicyIoContract, SafetyReflexIoContract,
    TensorSpec, ValidatedPolicyContract, contract::OnnxInspection,
};
use std::num::NonZeroUsize;

fn sample_contract(
    axes: usize,
    cmd_width: usize,
    body_delay: u8,
    vel_delay: u8,
) -> PolicyIoContract {
    let joints: Vec<String> = (0..axes).map(|i| format!("j{i}")).collect();
    let obs_width = 3 + 3 + axes * 3 + cmd_width;
    PolicyIoContract {
        contract_version: 2,
        model_version: "skill-v1".into(),
        sha256: "a".repeat(64),
        input: TensorSpec {
            name: "obs".into(),
            dtype: "float32".into(),
            shape: [1, obs_width],
        },
        output: TensorSpec {
            name: "actions".into(),
            dtype: "float32".into(),
            shape: [1, axes],
        },
        observation_terms: vec![
            ObservationTerm::BaseAngularVelocity {
                delay_ticks: body_delay,
            },
            ObservationTerm::ProjectedGravity {
                delay_ticks: body_delay,
            },
            ObservationTerm::JointPositions { delay_ticks: 0 },
            ObservationTerm::JointVelocities {
                delay_ticks: vel_delay,
            },
            ObservationTerm::PreviousActions,
            ObservationTerm::Command {
                width: cmd_width,
                channel_ids: (0..cmd_width).map(|i| format!("ch_{i}")).collect(),
            },
        ],
        history_layout: HistoryLayout::SingleStep,
        command_semantics: "ch_0,ch_1".into(),
        position_joints: joints.clone(),
        velocity_joints: joints.clone(),
        action_joints: joints,
        action_history_reset: ActionHistoryReset::ZeroAction,
    }
}

#[test]
fn dynamic_axis_contract_validates_and_checks_single_ssot_delays() {
    let contract = sample_contract(12, 2, 1, 0);
    let layout = contract.resolve_layout().unwrap();
    assert_eq!(layout.axis_count, 12);
    assert_eq!(layout.step_width, 44);
    assert_eq!(layout.total_width, 44);
    assert_eq!(layout.command_width, 2);

    let inspect = |body_delay, vel_delay| OnnxInspection {
        input: &contract.input,
        output: &contract.output,
        obs_names: "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command",
        pos_joints: &contract.position_joints,
        vel_joints: &contract.velocity_joints,
        act_joints: &contract.action_joints,
        declared_body_delay: body_delay,
        declared_vel_delay: vel_delay,
    };
    assert!(
        contract
            .verify_against_onnx(&inspect(Some(true), Some(false)))
            .is_ok()
    );
    assert!(
        contract
            .verify_against_onnx(&inspect(Some(false), Some(false)))
            .is_err()
    );

    let raw = serde_json::to_vec(&contract).unwrap();
    let (validated, digest) = ValidatedPolicyContract::from_raw_json(&raw).unwrap();
    assert_eq!(validated.contract(), &contract);
    assert_eq!(validated.layout().total_width, layout.total_width);
    assert_eq!(validated.layout().step_width, layout.step_width);
    assert_eq!(validated.layout().axis_count, layout.axis_count);
    assert_eq!(validated.layout().command_width, layout.command_width);
    assert_eq!(digest, PolicyIoContract::digest_raw_hex(&raw));
}

#[test]
fn raw_digest_changes_when_any_observation_term_delay_changes() {
    let b0 = serde_json::to_vec(&sample_contract(6, 1, 0, 0)).unwrap();
    let b1 = serde_json::to_vec(&sample_contract(6, 1, 0, 1)).unwrap();
    assert_ne!(
        PolicyIoContract::digest_raw_hex(&b0),
        PolicyIoContract::digest_raw_hex(&b1)
    );
}

#[test]
fn history_layout_multiplies_total_observation_width() {
    let mut c = sample_contract(4, 2, 0, 0);
    let step_w = 6 + 12 + 2;
    c.history_layout = HistoryLayout::StepMajor {
        steps: NonZeroUsize::new(3).unwrap(),
    };
    assert!(c.resolve_layout().is_err());
    c.input.shape = [1, step_w * 3];
    let layout = c.resolve_layout().unwrap();
    assert_eq!(layout.step_width, step_w);
    assert_eq!(layout.total_width, step_w * 3);
    assert_eq!(layout.history_steps, 3);
}

#[test]
fn command_observation_term_rejects_zero_width() {
    let mut c = sample_contract(4, 1, 0, 0);
    c.observation_terms.pop();
    c.observation_terms.push(ObservationTerm::Command {
        width: 0,
        channel_ids: Vec::new(),
    });
    c.input.shape = [1, 6 + 12];
    assert!(
        c.resolve_layout().is_err(),
        "Command observation term with width 0 must be rejected"
    );
}

#[test]
fn safety_reflex_io_contract_v2_enforces_strict_schema_shapes_and_joint_order() {
    let joints = vec!["b0", "b1", "g_yaw"];
    let frame_dim = 3 * (6 + 3 * joints.len()) + 1;
    let valid = serde_json::json!({
        "contract_version": 2,
        "model_version": "fall_protection",
        "sha256": "b".repeat(64),
        "protocol": "robot.fall_protection.v1",
        "input": {"name": "obs_history", "dtype": "float32", "shape": [1, 16, frame_dim]},
        "output": {"name": "joint_target_rad", "dtype": "float32", "shape": [1, joints.len()]},
        "history_layout": {"kind": "step_major", "steps": 16},
        "command_semantics": "safety_reflex",
        "position_joints": joints,
        "velocity_joints": joints,
        "action_joints": joints,
        "action_history_reset": "entry_position",
    });
    let raw = serde_json::to_vec(&valid).unwrap();
    let (parsed, digest) = SafetyReflexIoContract::from_raw_json(&raw).unwrap();
    assert_eq!(parsed.axis_count(), 3);
    assert_eq!(parsed.history_steps(), 16);
    assert_eq!(parsed.frame_dim(), frame_dim);
    assert_eq!(digest, PolicyIoContract::digest_raw_hex(&raw));

    // Extra unknown field MUST be rejected (deny_unknown_fields).
    let mut extra = valid.clone();
    extra["unexpected"] = serde_json::json!(true);
    assert!(SafetyReflexIoContract::from_raw_json(&serde_json::to_vec(&extra).unwrap()).is_err());

    // Wrong history_layout kind MUST be rejected.
    let mut bad_layout = valid.clone();
    bad_layout["history_layout"] = serde_json::json!({"kind": "term_major", "steps": 16});
    assert!(
        SafetyReflexIoContract::from_raw_json(&serde_json::to_vec(&bad_layout).unwrap()).is_err()
    );

    // Permuted position_joints relative to action_joints MUST be rejected.
    let mut bad_order = valid.clone();
    bad_order["position_joints"] = serde_json::json!(["b1", "b0", "g_yaw"]);
    assert!(
        SafetyReflexIoContract::from_raw_json(&serde_json::to_vec(&bad_order).unwrap()).is_err()
    );

    // Mismatched input frame_dim MUST be rejected.
    let mut bad_dim = valid;
    bad_dim["input"]["shape"] = serde_json::json!([1, 16, frame_dim + 4]);
    assert!(SafetyReflexIoContract::from_raw_json(&serde_json::to_vec(&bad_dim).unwrap()).is_err());
}
