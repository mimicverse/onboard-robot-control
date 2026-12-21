// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Shared 23-joint reference topology and policy test fixtures.
//!
//! Compiled strictly under the `test-support` feature (never linked into production binaries)
//! so integration tests across `policy/tests/` and `core/tests/` share one authoritative fixture
//! set without copy-pasting 23-element arrays or contract boilerplate, while preserving
//! independent permutation oracles inside individual test suites.

use crate::{
    ActionHistoryReset, EntryGate, EntryPoseSpec, HistoryLayout, ObservationTerm, PolicyIoContract,
    ReferenceProgramLimits, SettlingLimits, TensorSpec,
    admission::{Axis, MatchedEntryPose, QualifiedEntryGate},
    execution::{History, HistoryInit, ProgramMotion},
};
use onboard_robot_control_sdk::{
    BodyObservation, ChannelDynamics, JointFeedback, PolicyState, PolicyStepError, SkillChannelSpec,
};
use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

/// 23-joint HAL assembly order (`[left_arm, right_arm, left_leg, right_leg, waist]`).
pub const BSP_HAL_ORDER: [&str; 23] = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "left_hip_pitch_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "waist_pitch_joint",
];

/// 23-joint ONNX action output order (`[right_arm, left_arm, waist, right_leg, left_leg]`).
pub const SD_ACTION_ORDER: [&str; 23] = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "waist_pitch_joint",
    "right_hip_pitch_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "left_hip_pitch_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
];

/// 23-joint observation position/velocity order for the frozen bipedal walking policy.
pub const POS_JOINTS_WALK_BIPEDAL: [&str; 23] = [
    "right_shoulder_pitch_joint",
    "right_shoulder_yaw_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_yaw_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "waist_pitch_joint",
    "left_hip_yaw_joint",
    "left_ankle_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_hip_yaw_joint",
    "right_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
];

/// 23-joint observation position/velocity order for the other five frozen policies.
pub const POS_JOINTS_OTHER: [&str; 23] = [
    "right_shoulder_pitch_joint",
    "right_shoulder_yaw_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_yaw_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "waist_pitch_joint",
    "left_hip_yaw_joint",
    "left_ankle_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_hip_yaw_joint",
    "right_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
];

/// Static fixture metadata describing one of the 6 frozen 23-joint ONNX test policies.
#[derive(Clone, Copy, Debug)]
pub struct FrozenPolicyFixtureSpec {
    pub name: &'static str,
    pub file: &'static str,
    pub pos_joints: &'static [&'static str; 23],
    pub body_delay: u8,
    pub vel_delay: u8,
    pub command_semantics: &'static str,
    pub channel_ids: &'static [&'static str],
    pub has_ref: bool,
}

/// Canonical fixture spec for `bipedal_walk.onnx`.
pub const BIPEDAL_WALK_SPEC: FrozenPolicyFixtureSpec = FrozenPolicyFixtureSpec {
    name: "bipedal_walk",
    file: "bipedal_walk.onnx",
    pos_joints: &POS_JOINTS_WALK_BIPEDAL,
    body_delay: 1,
    vel_delay: 1,
    command_semantics: "forward_m_per_s,lateral_m_per_s,yaw_rad_per_s",
    channel_ids: &["vx", "vy", "wz"],
    has_ref: false,
};

/// Canonical fixture specs for all 6 frozen 23-joint test policies.
pub const SIX_FROZEN_MODEL_SPECS: [FrozenPolicyFixtureSpec; 6] = [
    BIPEDAL_WALK_SPEC,
    FrozenPolicyFixtureSpec {
        name: "quadrupedal_walk",
        file: "quadrupedal_walk.onnx",
        pos_joints: &POS_JOINTS_OTHER,
        body_delay: 1,
        vel_delay: 1,
        command_semantics: "forward_m_per_s,lateral_m_per_s,yaw_rad_per_s",
        channel_ids: &["vx", "vy", "wz"],
        has_ref: false,
    },
    FrozenPolicyFixtureSpec {
        name: "bipedal_to_quadrupedal",
        file: "bipedal_to_quadrupedal.onnx",
        pos_joints: &POS_JOINTS_OTHER,
        body_delay: 0,
        vel_delay: 1,
        command_semantics: "phase,target_pitch_rad,target_height_m",
        channel_ids: &[],
        has_ref: true,
    },
    FrozenPolicyFixtureSpec {
        name: "quadrupedal_to_bipedal",
        file: "quadrupedal_to_bipedal.onnx",
        pos_joints: &POS_JOINTS_OTHER,
        body_delay: 0,
        vel_delay: 1,
        command_semantics: "phase,target_pitch_rad,target_height_m",
        channel_ids: &[],
        has_ref: true,
    },
    FrozenPolicyFixtureSpec {
        name: "prone_to_quadrupedal",
        file: "prone_to_quadrupedal.onnx",
        pos_joints: &POS_JOINTS_OTHER,
        body_delay: 1,
        vel_delay: 1,
        command_semantics: "zero_command",
        channel_ids: &[],
        has_ref: false,
    },
    FrozenPolicyFixtureSpec {
        name: "supine_to_quadrupedal",
        file: "supine_to_quadrupedal.onnx",
        pos_joints: &POS_JOINTS_OTHER,
        body_delay: 1,
        vel_delay: 1,
        command_semantics: "normalized_phase",
        channel_ids: &[],
        has_ref: false,
    },
];

/// Builds a `PolicyIoContract` for a 23-joint frozen test model from its on-disk bytes.
pub fn build_frozen_contract(
    model_path: &Path,
    spec: &FrozenPolicyFixtureSpec,
) -> io::Result<PolicyIoContract> {
    let bytes = fs::read(model_path)?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    let pos_vec: Vec<String> = spec.pos_joints.iter().map(|s| (*s).to_owned()).collect();
    let action_vec: Vec<String> = SD_ACTION_ORDER.iter().map(|s| (*s).to_owned()).collect();
    Ok(PolicyIoContract {
        contract_version: 2,
        model_version: spec.name.to_owned(),
        sha256,
        input: TensorSpec {
            name: "obs".into(),
            dtype: "float32".into(),
            shape: [1, 78],
        },
        output: TensorSpec {
            name: "actions".into(),
            dtype: "float32".into(),
            shape: [1, 23],
        },
        observation_terms: vec![
            ObservationTerm::BaseAngularVelocity {
                delay_ticks: spec.body_delay,
            },
            ObservationTerm::ProjectedGravity {
                delay_ticks: spec.body_delay,
            },
            ObservationTerm::JointPositions { delay_ticks: 0 },
            ObservationTerm::JointVelocities {
                delay_ticks: spec.vel_delay,
            },
            ObservationTerm::PreviousActions,
            ObservationTerm::Command {
                width: 3,
                channel_ids: spec.channel_ids.iter().map(|s| (*s).to_owned()).collect(),
            },
        ],
        history_layout: HistoryLayout::SingleStep,
        command_semantics: spec.command_semantics.to_owned(),
        position_joints: pos_vec.clone(),
        velocity_joints: pos_vec,
        action_joints: action_vec,
        action_history_reset: ActionHistoryReset::ZeroAction,
    })
}

/// Builds standard `vx`/`vy`/`wz` rate channel specs with caller-provided `vx`/`vy` tick bounds.
pub fn walk_channel_specs(
    vx_bounds: (i64, i64),
    vy_abs: i64,
    wz_unit: &str,
) -> Vec<SkillChannelSpec> {
    [
        ("vx", vx_bounds.0, vx_bounds.1, "m/s"),
        ("vy", -vy_abs, vy_abs, "m/s"),
        ("wz", -600, 600, wz_unit),
    ]
    .into_iter()
    .map(|(id, min_ticks, max_ticks, unit)| SkillChannelSpec {
        id: id.into(),
        scale_exp: -3,
        min_ticks,
        max_ticks,
        origin_ticks: 0,
        step_ticks: 10,
        default_ticks: 0,
        dynamics: ChannelDynamics::Rate,
        unit: unit.into(),
        reference_frame: "body".into(),
    })
    .collect()
}

/// Builds a single-pose `EntryGate` centered at `projected_gravity`.
pub fn single_pose_entry_gate(projected_gravity: [f64; 3], gravity_error_rad: f64) -> EntryGate {
    EntryGate {
        poses: vec![EntryPoseSpec {
            seed: Some(0),
            projected_gravity,
            joint_positions_rad: None,
            reset_joint_targets_rad: None,
        }],
        handoff_poses: Vec::new(),
        first_pose_only: true,
        max_joint_error_rad: std::f64::consts::PI,
        joint_rmse_rad: None,
        gravity_error_rad,
        angular_speed_rad_per_s: Some(5.0),
    }
}

/// Builds qualification limits for reference-guided transition test fixtures.
pub fn default_reference_limits(gravity_error_rad: f64) -> ReferenceProgramLimits {
    ReferenceProgramLimits {
        entry_joint_error_rad: std::f64::consts::PI,
        entry_gravity_error_rad: gravity_error_rad,
        entry_angular_speed_rad_per_s: 5.0,
        tracking_gravity_error_rad: gravity_error_rad,
        tracking_angular_speed_rad_per_s: 5.0,
    }
}

/// Builds standard endpoint settling limits for timed test policies.
pub fn default_endpoint_settling() -> SettlingLimits {
    SettlingLimits {
        stable_for: Duration::from_millis(200),
        readiness_timeout: Duration::from_secs(3),
        max_sample_gap: Duration::from_millis(100),
        stable_sample_gap: Duration::from_millis(40),
        gravity_error_rad: 0.25,
        angular_speed_rad_per_s: 0.6,
        max_joint_error_rad: None,
        joint_rmse_rad: None,
        max_joint_speed_rad_per_s: None,
        hold_gravity_error_rad: None,
    }
}

/// Resolves the frozen test policies directory strictly from `ONBOARD_TEST_POLICIES_DIR`.
/// Returns `None` when unset so public standalone checkouts skip external-model tests cleanly.
pub fn resolve_test_policies_dir() -> Option<PathBuf> {
    env::var_os("ONBOARD_TEST_POLICIES_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .map(|raw| raw.canonicalize().unwrap_or(raw))
}

/// Resolves the pinned ONNX Runtime shared library path strictly from `ONBOARD_TEST_ORT_LIB`.
pub fn resolve_test_ort_lib() -> Option<PathBuf> {
    env::var_os("ONBOARD_TEST_ORT_LIB")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Real production `QualifiedEntryGate` test wrapper exercising the exact zero-alloc RT gate
/// without requiring an external ONNX Runtime shared library.
pub struct RealEntryGateHarness {
    axes: Vec<Axis>,
    gate: QualifiedEntryGate,
}

impl RealEntryGateHarness {
    pub fn new(joint_names: &[&str], gate: &EntryGate) -> io::Result<Self> {
        let axes = build_identity_test_axes(joint_names);
        let qualified = QualifiedEntryGate::from_spec(gate, &axes)?;
        Ok(Self {
            axes,
            gate: qualified,
        })
    }

    pub fn qualify_ready_rt(
        &self,
        feedback: &dyn JointFeedback,
        body: BodyObservation,
    ) -> Result<Option<usize>, PolicyStepError> {
        self.gate
            .qualify_ready_rt(&self.axes, feedback, body)
            .map(|opt| {
                opt.map(|m| match m {
                    MatchedEntryPose::Direct(i) | MatchedEntryPose::Handoff(i) => i,
                })
            })
    }
}

fn build_identity_test_axes(joint_names: &[&str]) -> Vec<Axis> {
    joint_names
        .iter()
        .enumerate()
        .map(|(i, &name)| Axis {
            hal_index: i,
            body: name.to_owned(),
            position: i,
            velocity: i,
            action: i,
            home: 0.0,
            offset: 0.0,
            scale: 1.0,
            bounds: Some([-2.0, 2.0]),
            handoff_target: Some(0.0),
        })
        .collect()
}

/// Constructs a real production `History` (`PolicyState`) backed by a reference-guided
/// `ProgramMotion`, `QualifiedEntryGate`, and `EndpointHold` `CompletionState` so allocation
/// regression tests can exercise every real RT fault path without ORT dylib.
pub fn build_real_reference_history_for_zero_alloc_test(
    joint_names: &[&str],
    gate: &EntryGate,
    settling: SettlingLimits,
    tracking_gravity_error_rad: f64,
    tracking_angular_speed_rad_per_s: f64,
) -> io::Result<(Box<dyn PolicyState>, usize)> {
    let axes = build_identity_test_axes(joint_names);
    let qualified_gate = QualifiedEntryGate::from_spec(gate, &axes)?;
    let period = Duration::from_millis(20);
    let mut motion = ProgramMotion::synthetic_reference_for_test(
        period,
        NonZeroU32::new(10).unwrap(),
        tracking_gravity_error_rad,
        tracking_angular_speed_rad_per_s,
    );
    let qualified_settling = motion.configure_endpoint_hold(settling)?;
    let axis_count = axes.len();
    let contract = PolicyIoContract {
        contract_version: 2,
        model_version: "zero-alloc-test".into(),
        sha256: "a".repeat(64),
        input: TensorSpec {
            name: "obs".into(),
            dtype: "float32".into(),
            shape: [1, 3 + 3 + axis_count * 3 + 3],
        },
        output: TensorSpec {
            name: "act".into(),
            dtype: "float32".into(),
            shape: [1, axis_count],
        },
        command_semantics: "phase,target_pitch_rad,target_height_m".into(),
        history_layout: HistoryLayout::SingleStep,
        observation_terms: vec![
            ObservationTerm::BaseAngularVelocity { delay_ticks: 0 },
            ObservationTerm::ProjectedGravity { delay_ticks: 0 },
            ObservationTerm::JointPositions { delay_ticks: 0 },
            ObservationTerm::JointVelocities { delay_ticks: 0 },
            ObservationTerm::PreviousActions,
            ObservationTerm::Command {
                width: 3,
                channel_ids: Vec::new(),
            },
        ],
        position_joints: joint_names.iter().map(|s| (*s).to_owned()).collect(),
        velocity_joints: joint_names.iter().map(|s| (*s).to_owned()).collect(),
        action_joints: joint_names.iter().map(|s| (*s).to_owned()).collect(),
        action_history_reset: ActionHistoryReset::ZeroAction,
    };
    let layout = contract.resolve_layout()?;
    let obs_width = layout.total_width;
    let history = History::new(HistoryInit {
        entry_gate: Arc::new(qualified_gate),
        layout: Arc::new(layout),
        axes: Arc::from(axes),
        command_channels: Arc::from(Vec::new()),
        motion: Some(Arc::new(motion)),
        reset: ActionHistoryReset::ZeroAction,
        completion: Some(qualified_settling),
    });
    Ok((Box::new(history), obs_width))
}
