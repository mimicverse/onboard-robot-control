// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Bidirectional 23-joint BSP HAL assembly order vs ONNX model action order permutation parity test.
//!
//! Proves that when HAL assembly order is `[left_arm, right_arm, left_leg, right_leg, waist]`
//! while the ONNX model orders joints `[right_arm, left_arm, waist, right_leg, left_leg]`:
//! 1. Observation gather reads each physical joint from its HAL assembly slot into the model's
//!    `position_joints` / `velocity_joints` slot.
//! 2. Action scatter writes each model output back into the joint's HAL assembly slot.
//! 3. Bit-for-bit identical physical outputs per joint name match the unpermuted baseline.
//! 4. Feedback with mismatched `sample.joint` fails closed.

use onboard_robot_control_policy::{
    Joint, Runtime, SkillPolicy,
    test_fixtures::{
        BIPEDAL_WALK_SPEC, BSP_HAL_ORDER, SD_ACTION_ORDER, build_frozen_contract,
        resolve_test_ort_lib, resolve_test_policies_dir, single_pose_entry_gate,
        walk_channel_specs,
    },
};
use onboard_robot_control_sdk::{
    BodyObservation, JointFeedback, PolicyObservation, PolicyReference, Sample, SkillChannelValue,
    SkillInput,
};
use std::collections::BTreeMap;

/// Independent expected permutation oracle mapping each BSP HAL assembly index (`0..23`)
/// to its corresponding ONNX model action index (`[right_arm, left_arm, waist, right_leg, left_leg]`).
/// Kept strictly local to this test so tested binding code and expected oracle never share a generator.
const EXPECTED_BSP_TO_SD_INDEX: [usize; 23] = [
    6, 7, 8, 9, 10, 11, // left_arm -> SD[6..12]
    0, 1, 2, 3, 4, 5, // right_arm -> SD[0..6]
    18, 19, 20, 21, 22, // left_leg -> SD[18..23]
    13, 14, 15, 16, 17, // right_leg -> SD[13..18]
    12, // waist -> SD[12]
];

struct OrderedFeedback<'a> {
    names: &'a [&'a str; 23],
    positions: [f64; 23],
    velocities: [f64; 23],
    ts_ns: u64,
}

impl JointFeedback for OrderedFeedback<'_> {
    fn joint_count(&self) -> usize {
        23
    }

    fn sample(&self, index: usize) -> Option<Sample<'_>> {
        let joint = *self.names.get(index)?;
        Some(Sample {
            joint,
            position_rad: self.positions[index],
            velocity_rad_per_s: Some(self.velocities[index]),
            first_observed_ns: self.ts_ns,
            last_observed_ns: self.ts_ns,
        })
    }
}

#[test]
fn bidirectional_23_joint_bsp_vs_sd_permutation_matches_bit_for_bit_and_rejects_mismatch() {
    // Always verify the independent expected permutation oracle against the joint name tables,
    // even when live ORT shared library artifacts are absent.
    for (bsp_idx, &expected_sd_idx) in EXPECTED_BSP_TO_SD_INDEX.iter().enumerate() {
        assert_eq!(
            BSP_HAL_ORDER[bsp_idx], SD_ACTION_ORDER[expected_sd_idx],
            "independent permutation oracle mismatch at bsp_idx={bsp_idx}"
        );
    }

    let Some(policies_dir) = resolve_test_policies_dir() else {
        return;
    };
    let model_path = policies_dir.join(BIPEDAL_WALK_SPEC.file);
    let ort_lib = resolve_test_ort_lib();
    let (Some(ort_path), true) = (ort_lib, model_path.is_file()) else {
        return;
    };
    if !ort_path.is_file() {
        return;
    }

    let contract = build_frozen_contract(&model_path, &BIPEDAL_WALK_SPEC).expect("build contract");
    let verified = SkillPolicy::verify_onnx_file(&model_path, &contract).expect("verify ONNX");
    let channels = walk_channel_specs((-600, 600), 600, "m/s");
    let gate = single_pose_entry_gate([0.0, 0.0, -1.0], 2.5);

    let rt = Runtime::open(&ort_path).expect("open ORT");
    let sd_joints: Vec<Joint<'_>> = SD_ACTION_ORDER
        .iter()
        .map(|&name| Joint {
            model_joint: name,
            body_joint: name,
        })
        .collect();
    let bsp_joints: Vec<Joint<'_>> = BSP_HAL_ORDER
        .iter()
        .map(|&name| Joint {
            model_joint: name,
            body_joint: name,
        })
        .collect();

    let pol_sd = rt
        .load_channel_policy_verified(&verified, &contract, gate.clone(), &channels, &sd_joints)
        .expect("load policy in SD order");
    let pol_bsp = rt
        .load_channel_policy_verified(&verified, &contract, gate, &channels, &bsp_joints)
        .expect("load policy in BSP HAL assembly order");

    // Assign a distinct non-zero physical position and velocity to every joint name.
    let mut pos_by_name = BTreeMap::new();
    let mut vel_by_name = BTreeMap::new();
    for (i, &name) in BSP_HAL_ORDER.iter().enumerate() {
        pos_by_name.insert(name, -0.23 + 0.021 * (i as f64));
        vel_by_name.insert(name, -0.15 + 0.013 * (i as f64));
    }

    let mut sd_pos_in = [0.0; 23];
    let mut sd_vel_in = [0.0; 23];
    for (i, &name) in SD_ACTION_ORDER.iter().enumerate() {
        sd_pos_in[i] = pos_by_name[name];
        sd_vel_in[i] = vel_by_name[name];
    }
    let mut bsp_pos_in = [0.0; 23];
    let mut bsp_vel_in = [0.0; 23];
    for (i, &name) in BSP_HAL_ORDER.iter().enumerate() {
        bsp_pos_in[i] = pos_by_name[name];
        bsp_vel_in[i] = vel_by_name[name];
    }

    let input = SkillInput {
        channels: vec![
            SkillChannelValue {
                channel_id: "vx".into(),
                value_ticks: 200,
            },
            SkillChannelValue {
                channel_id: "vy".into(),
                value_ticks: -50,
            },
            SkillChannelValue {
                channel_id: "wz".into(),
                value_ticks: 100,
            },
        ],
    };
    let body = BodyObservation {
        angular_velocity_rad_per_s: [0.03, -0.02, 0.05],
        projected_gravity: [0.02, -0.01, -0.999_75],
        orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
        first_observed_ns: 1_000_000,
        last_observed_ns: 1_000_000,
    };

    let mut state_sd = pol_sd.new_state();
    let mut state_bsp = pol_bsp.new_state();
    let mut snap_sd = vec![0.0; pol_sd.snapshot_words()];
    let mut snap_bsp = vec![0.0; pol_bsp.snapshot_words()];
    let mut out_pos_sd = [0.0; 23];
    let mut out_raw_sd = [0.0; 23];
    let mut out_pos_bsp = [0.0; 23];
    let mut out_raw_bsp = [0.0; 23];

    for step in 0..3u64 {
        let ts = 1_000_000 + step * 20_000_000;
        let fb_sd = OrderedFeedback {
            names: &SD_ACTION_ORDER,
            positions: sd_pos_in,
            velocities: sd_vel_in,
            ts_ns: ts,
        };
        let fb_bsp = OrderedFeedback {
            names: &BSP_HAL_ORDER,
            positions: bsp_pos_in,
            velocities: bsp_vel_in,
            ts_ns: ts,
        };
        let prev_sd = (step > 0).then_some(out_raw_sd.as_slice());
        let prev_bsp = (step > 0).then_some(out_raw_bsp.as_slice());

        let _stage_sd = state_sd
            .advance(
                PolicyObservation {
                    sequence: step,
                    reference: PolicyReference::SkillInput(&input),
                    feedback: &fb_sd,
                    body: Some(body),
                    previous_action: prev_sd,
                    previous_targets_rad: &out_pos_sd,
                    cutoff_ns: 0,
                    deadline_ns: 0,
                },
                &mut snap_sd,
            )
            .expect("SD advance");
        let _stage_bsp = state_bsp
            .advance(
                PolicyObservation {
                    sequence: step,
                    reference: PolicyReference::SkillInput(&input),
                    feedback: &fb_bsp,
                    body: Some(body),
                    previous_action: prev_bsp,
                    previous_targets_rad: &out_pos_bsp,
                    cutoff_ns: 0,
                    deadline_ns: 0,
                },
                &mut snap_bsp,
            )
            .expect("BSP advance");

        // Gathered model observation tensors must be bit-for-bit identical.
        assert_eq!(snap_bsp, snap_sd, "step {step} observation gather mismatch");

        pol_sd
            .evaluate_direct(&snap_sd, 0, &mut out_pos_sd, &mut out_raw_sd)
            .expect("SD eval");
        pol_bsp
            .evaluate_direct(&snap_bsp, 0, &mut out_pos_bsp, &mut out_raw_bsp)
            .expect("BSP eval");

        // Raw model outputs (model action order) must be identical.
        assert_eq!(out_raw_bsp, out_raw_sd, "step {step} raw action mismatch");
        // Scattered HAL joint targets must match the independent permutation oracle bit-for-bit.
        for (bsp_idx, &sd_idx) in EXPECTED_BSP_TO_SD_INDEX.iter().enumerate() {
            let name = BSP_HAL_ORDER[bsp_idx];
            assert_eq!(
                out_pos_bsp[bsp_idx], out_pos_sd[sd_idx],
                "step {step} scattered target mismatch on joint {name} (bsp={bsp_idx}, sd={sd_idx})"
            );
        }
    }

    // Fail-closed guard: feeding SD-ordered feedback into a BSP-bound policy must fail closed.
    let mut bad_state = pol_bsp.new_state();
    let wrong_fb = OrderedFeedback {
        names: &SD_ACTION_ORDER,
        positions: sd_pos_in,
        velocities: sd_vel_in,
        ts_ns: 1_000_000,
    };
    let err = bad_state
        .advance(
            PolicyObservation {
                sequence: 0,
                reference: PolicyReference::SkillInput(&input),
                feedback: &wrong_fb,
                body: Some(body),
                previous_action: None,
                previous_targets_rad: &[0.0; 23],
                cutoff_ns: 0,
                deadline_ns: 0,
            },
            &mut snap_bsp,
        )
        .expect_err("mismatched joint layout feedback must fail closed");
    assert_eq!(
        err,
        onboard_robot_control_sdk::PolicyStepError::JointLayoutMismatch
    );
}
