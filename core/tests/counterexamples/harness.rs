// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Shared deterministic in-memory HAL harness and fixture builders for `counterexamples`.

use onboard_hardware_sdk::{
    hal_rt::{
        ActuationFrame, DeviceEpoch, DeviceGuardSnapshot, DeviceState, FramedTransport,
        GimbalCmdOutcome, GimbalFeedback, GimbalFrame, GimbalRunState, HAL_CAP_BODY_JOINTS,
        HAL_CAP_GIMBAL, HAL_CAP_IMU, HalRtChannel, HalRtFrame, MAX_BODY_JOINTS, OutputEvidence,
        VALID_BODY_JOINT_MASK,
    },
    hex::parse_hex_32,
    release::{ActiveRelease, encode_platform_digest_preimage},
};
use onboard_robot_control_core::{
    KernelIdentity, KernelPolicyCatalog, KernelTimingConfig, PolicyPrepEntry, PolicyPrepTable,
    PolicySlotId, RegisteredPolicy, RegisteredPolicyKind, RobotKernel, StopPlan,
    pack_body_limits_f32, topology_body_mask,
};
use onboard_robot_control_policy::{EvaluationFailureKind, PreloadedPolicySlot};
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, ChannelDynamics, MotionStage, PolicyObservation, PolicyState,
    PolicyStepError, ResourceMask, SkillChannelSpec, StartIntent, StopRamp, ValidatedSkillChannels,
    monotonic_ns,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs, io,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct PassPolicyState;
impl PolicyState for PassPolicyState {
    fn advance(
        &mut self,
        _observation: PolicyObservation<'_>,
        snapshot: &mut [f64],
    ) -> Result<MotionStage, PolicyStepError> {
        snapshot.fill(0.0);
        Ok(MotionStage::Actor)
    }
}

pub struct PassPolicySlot;
impl PreloadedPolicySlot for PassPolicySlot {
    fn snapshot_words(&self) -> usize {
        MAX_BODY_JOINTS
    }
    fn action_words(&self) -> usize {
        MAX_BODY_JOINTS
    }
    fn evaluate_slot(
        &self,
        _snapshot: &[f64],
        _cutoff_ns: u64,
        out_positions: &mut [f64],
        out_raw_action: &mut [f64],
    ) -> Result<(), EvaluationFailureKind> {
        out_positions.fill(0.0);
        out_raw_action.fill(0.0);
        Ok(())
    }
}

/// Deterministic in-memory mock HAL transport capturing emitted frames and queuing replies.
pub struct MockHalTransport {
    pub sent: Vec<HalRtFrame>,
    pub rx_queue: VecDeque<HalRtFrame>,
    pub fail_send_would_block: bool,
}

impl MockHalTransport {
    pub fn new() -> Self {
        Self {
            sent: Vec::new(),
            rx_queue: VecDeque::new(),
            fail_send_would_block: false,
        }
    }

    pub fn last_actuation(&self) -> Option<ActuationFrame> {
        self.sent.iter().rev().find_map(|f| match f {
            HalRtFrame::ActuationFrame(a) => Some(*a),
            _ => None,
        })
    }

    pub fn last_gimbal(&self) -> Option<GimbalFrame> {
        self.sent.iter().rev().find_map(|f| match f {
            HalRtFrame::GimbalFrame(g) => Some(*g),
            _ => None,
        })
    }
}

impl FramedTransport for MockHalTransport {
    fn send_packet(&mut self, packet: &[u8]) -> io::Result<()> {
        if self.fail_send_would_block {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        let frame = HalRtFrame::decode_from(packet)?;
        self.sent.push(frame);
        Ok(())
    }

    fn recv_packet(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(frame) = self.rx_queue.pop_front() else {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        };
        frame.encode_into(buf)
    }
}

pub fn platform_digest_v2(
    topo_hex: &str,
    cal_hex: &str,
    lim_hex: &str,
    period_ns: u64,
) -> [u8; 32] {
    let topo = parse_hex_32(topo_hex).unwrap();
    let cal = parse_hex_32(cal_hex).unwrap();
    let lim = parse_hex_32(lim_hex).unwrap();
    Sha256::digest(encode_platform_digest_preimage(
        &topo, &cal, &lim, period_ns,
    ))
    .into()
}

pub fn rel(rev: u64, byte: u8, cat_gen: u64) -> ActiveRelease {
    ActiveRelease {
        revision: rev,
        platform_digest: [0x11; 32],
        catalog_digest: [byte; 32],
        approval_digest: [byte; 32],
        catalog_generation: cat_gen,
    }
}

pub fn rel_with_platform(
    rev: u64,
    byte: u8,
    cat_gen: u64,
    platform_digest: [u8; 32],
) -> ActiveRelease {
    ActiveRelease {
        revision: rev,
        platform_digest,
        catalog_digest: [byte; 32],
        approval_digest: [byte; 32],
        catalog_generation: cat_gen,
    }
}

pub fn device_state(slot: u64, now_ns: u64, torque_mask: u32, vel: f32) -> DeviceState {
    let mut s = DeviceState {
        epoch: DeviceEpoch {
            hal_boot_id: 0xAA,
            connection_epoch: 10,
        },
        slot,
        safety: DeviceGuardSnapshot {
            valid_until_ns: now_ns + 60_000_000_000,
            estop_epoch: 1,
            last_estop_trip_id: 0,
            clear_ack_seq: 0,
            clear_reject_code: 0,
            estop_latched: false,
            output_inhibited: false,
            boot_inhibited: false,
            fault_mask: 0,
            unconfirmed_mask: 0,
        },
        output: OutputEvidence {
            slot,
            output_generation: 0,
            sent_mask: VALID_BODY_JOINT_MASK,
            verified_mask: VALID_BODY_JOINT_MASK,
            unknown_mask: 0,
            dispatched_at_ns: now_ns,
        },
        gimbal: GimbalFeedback {
            sample_ns: now_ns,
            valid_mask: 0x7,
            fault_code: 0,
            position_rad: [0.0; 3],
            commanded_rad: [0.0; 3],
            uncertainty_rad: [0.0; 3],
            run_state: GimbalRunState::Stopped,
            stop_confirmed: true,
            calibrated_mask: 0x7,
            cmd_slot: 0,
            cmd_outcome: GimbalCmdOutcome::None,
        },
        ..DeviceState::default()
    };
    s.body.sample_ns = now_ns;
    s.body.valid_mask = VALID_BODY_JOINT_MASK;
    s.body.torque_on_mask = torque_mask;
    s.body.velocity_rad_per_s = [vel; MAX_BODY_JOINTS];
    s.imu.sample_start_ns = now_ns;
    s.imu.sample_end_ns = now_ns;
    s.imu.valid = true;
    s.imu.projected_gravity = [0.0, 0.0, -1.0];
    s.imu.orientation_xyzw = [0.0, 0.0, 0.0, 1.0];
    s
}

pub fn make_intent(boot_id: u128, expected_gen: u64, r: ActiveRelease) -> StartIntent {
    StartIntent {
        expected_boot_id: boot_id,
        expected_generation: expected_gen,
        scope: ResourceMask::BODY,
        platform_digest: r.platform_digest,
        approval_digest: r.approval_digest,
        catalog_generation: r.catalog_generation,
    }
}

pub fn make_kernel_with_limits(
    active: ActiveRelease,
    body_limits_rad: Vec<[f64; 2]>,
) -> (RobotKernel, PolicyPrepTable, HalRtChannel<MockHalTransport>) {
    let joints: Vec<String> = (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect();
    let vx = SkillChannelSpec {
        id: "vx".into(),
        scale_exp: -3,
        min_ticks: -300,
        max_ticks: 500,
        origin_ticks: 0,
        step_ticks: 10,
        default_ticks: 0,
        dynamics: ChannelDynamics::Rate,
        unit: "m/s".into(),
        reference_frame: "body".into(),
    };
    let mut decel_map = BTreeMap::new();
    decel_map.insert("vx".into(), 500u64);
    let stop_behavior = AuthorizedStopBehavior::ZeroRates {
        zero_channel_ids: BTreeSet::from(["vx".into()]),
        ramp: StopRamp::QualifiedDecel {
            per_channel_max_decel_ticks_per_s2: decel_map,
            max_stop_ms: 1020,
            settled_window_slots: NonZeroU32::new(2).unwrap(),
        },
        stop_adoption_budget_ms: 40,
        settled_confirm_ms: 1000,
    };
    let channels = vec![vx];
    let timing = KernelTimingConfig {
        settle_consecutive_slots: 2,
        ..KernelTimingConfig::default()
    };
    let stop_plan = StopPlan::compile(&stop_behavior, &channels, None, &timing).unwrap();
    let walk_reg = RegisteredPolicy {
        policy_id: "bipedal_walk".into(),
        slot_id: PolicySlotId(0),
        snapshot_words: MAX_BODY_JOINTS,
        action_words: MAX_BODY_JOINTS,
        active_mask: VALID_BODY_JOINT_MASK,
        default_kp_scale: 1.0,
        default_kd_scale: 1.0,
        kind: RegisteredPolicyKind::ChannelDriven {
            stop_plan,
            entry_policy: None,
        },
        approved_approval_digest: active.approval_digest,
        approved_catalog_generation: active.catalog_generation,
        approved_entry_digest: [0x55; 32],
    };
    let timed_reg = RegisteredPolicy {
        policy_id: "timed_transition".into(),
        slot_id: PolicySlotId(1),
        snapshot_words: MAX_BODY_JOINTS,
        action_words: MAX_BODY_JOINTS,
        active_mask: VALID_BODY_JOINT_MASK,
        default_kp_scale: 1.0,
        default_kd_scale: 1.0,
        kind: RegisteredPolicyKind::TimedProgram {
            has_completion: true,
            entry_policy: None,
        },
        approved_approval_digest: active.approval_digest,
        approved_catalog_generation: active.catalog_generation,
        approved_entry_digest: [0x55; 32],
    };
    let packed_limits = pack_body_limits_f32(&body_limits_rad, joints.len()).unwrap();
    let table = PolicyPrepTable::new(
        vec![
            PolicyPrepEntry {
                policy_id: "bipedal_walk".into(),
                policy_idx: 0,
                sorted_channels: ValidatedSkillChannels::new(channels).unwrap(),
                state_factory: Some(Arc::new(|| Box::new(PassPolicyState))),
            },
            PolicyPrepEntry {
                policy_id: "timed_transition".into(),
                policy_idx: 1,
                sorted_channels: ValidatedSkillChannels::default(),
                state_factory: Some(Arc::new(|| Box::new(PassPolicyState))),
            },
        ],
        timing.period_ns,
        topology_body_mask(joints.len()),
        packed_limits,
    );
    let kernel = RobotKernel::new(
        KernelIdentity {
            boot_id: 0xCAFE_0001,
            hal_boot_id: 0xAA,
            active_release: active,
            connection_epoch: 10,
            hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_IMU | HAL_CAP_GIMBAL,
            joint_names: joints,
            topology_sha256: [0x11; 32],
            calibration_sha256: [0x22; 32],
            resolved_limits_sha256: [0x33; 32],
            body_limits_rad,
        },
        KernelPolicyCatalog {
            registered: vec![walk_reg, timed_reg],
            worker_slots: vec![Arc::new(PassPolicySlot), Arc::new(PassPolicySlot)],
            safety_reflex: None,
        },
        timing,
    )
    .unwrap();
    let hal = HalRtChannel::new(MockHalTransport::new());
    (kernel, table, hal)
}

pub fn make_kernel(
    active: ActiveRelease,
) -> (RobotKernel, PolicyPrepTable, HalRtChannel<MockHalTransport>) {
    make_kernel_with_limits(
        active,
        vec![[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS],
    )
}

pub fn temp_path(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rc-v060-test-{}-{}-{}",
        std::process::id(),
        name,
        monotonic_ns()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir.join("active-release.bin")
}

pub fn write_bsp_topology_json(path: &Path, body_joints: &[&str]) -> String {
    let mut joints: Vec<serde_json::Value> = body_joints
        .iter()
        .enumerate()
        .map(|(idx, &name)| {
            serde_json::json!({
                "assembly_index": idx,
                "name": name,
                "domain": "body",
                "kinematic_kind": "bounded",
                "role": "body_joint"
            })
        })
        .collect();
    for (offset, (gname, role)) in [
        ("head_yaw_joint", "gimbal_yaw"),
        ("head_pitch_joint", "gimbal_pitch"),
        ("head_roll_joint", "gimbal_roll"),
    ]
    .into_iter()
    .enumerate()
    {
        joints.push(serde_json::json!({
            "assembly_index": body_joints.len() + offset,
            "name": gname,
            "domain": "gimbal",
            "kinematic_kind": "bounded",
            "role": role
        }));
    }
    let doc = serde_json::json!({
        "schema_version": "approved-robot-topology-v1",
        "board": "test-board",
        "total_joints": joints.len(),
        "body_joints_count": body_joints.len(),
        "gimbal_joints_count": 3,
        "joints": joints,
    });
    let bytes = serde_json::to_vec_pretty(&doc).unwrap();
    fs::write(path, &bytes).unwrap();
    format!("{:x}", Sha256::digest(&bytes))
}

pub fn write_hardware_limits_json(
    path: &Path,
    body_joints: &[&str],
    limits: &[[f64; 2]],
) -> String {
    assert_eq!(body_joints.len(), limits.len());
    let entries: Vec<serde_json::Value> = body_joints
        .iter()
        .zip(limits.iter())
        .enumerate()
        .map(|(idx, (&name, &[min_rad, max_rad]))| {
            serde_json::json!({
                "assembly_index": idx,
                "joint": name,
                "min_rad": min_rad,
                "max_rad": max_rad,
            })
        })
        .collect();
    let doc = serde_json::json!({
        "schema_version": "hardware-limits-v1",
        "board": "test-board",
        "body_joints": entries,
    });
    let bytes = serde_json::to_vec_pretty(&doc).unwrap();
    fs::write(path, &bytes).unwrap();
    format!("{:x}", Sha256::digest(&bytes))
}

pub fn minimal_inline_onnx_bytes(command_semantics: &str) -> Vec<u8> {
    let key = b"command_semantics";
    let val = command_semantics.as_bytes();
    assert!(key.len() < 128 && val.len() < 128);
    let mut prop = Vec::with_capacity(key.len() + val.len() + 4);
    prop.push(0x0a);
    prop.push(key.len() as u8);
    prop.extend_from_slice(key);
    prop.push(0x12);
    prop.push(val.len() as u8);
    prop.extend_from_slice(val);
    assert!(prop.len() < 128);
    let mut model = Vec::with_capacity(prop.len() + 4);
    model.extend_from_slice(&[0x3a, 0x00]);
    model.push(0x72);
    model.push(prop.len() as u8);
    model.extend_from_slice(&prop);
    model
}
