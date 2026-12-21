// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Unit tests for `StartIntent` CAS structure, fail-closed `DeviceGuardSnapshot`, slim
//! `MotionSnapshot` + `PlatformInfo` JSON round-trip, and 4096-waypoint playback framing budget.

use onboard_robot_control_sdk::{
    DeviceGuardSnapshot, ResourceMask, StartIntent, VALID_ALL_AXES_MASK,
};

#[test]
fn start_intent_structural_validation_requires_non_zero_cas_anchors() {
    let valid = StartIntent {
        expected_boot_id: 0x1234,
        expected_generation: 1,
        scope: ResourceMask::BODY,
        platform_digest: [0x11; 32],
        approval_digest: [0x22; 32],
        catalog_generation: 1,
    };
    assert!(valid.validate_structural().is_ok());

    let mut bad_platform = valid;
    bad_platform.platform_digest = [0u8; 32];
    assert!(bad_platform.validate_structural().is_err());

    let mut bad_boot = valid;
    bad_boot.expected_boot_id = 0;
    assert!(bad_boot.validate_structural().is_err());

    let mut bad_scope = valid;
    bad_scope.scope = ResourceMask::NONE;
    assert!(bad_scope.validate_structural().is_err());

    let mut bad_cat = valid;
    bad_cat.catalog_generation = 0;
    assert!(bad_cat.validate_structural().is_err());
}

#[test]
fn device_guard_snapshot_default_is_fail_closed() {
    let s = DeviceGuardSnapshot::default();
    assert!(s.boot_inhibited);
    assert!(s.output_inhibited);
    assert_eq!(s.unconfirmed_mask, VALID_ALL_AXES_MASK);
    assert!(s.is_inhibited());
    assert!(s.has_unconfirmed_axes());
    assert!(!s.allows_energization());
    assert!(!s.clear_accepted());
}

#[cfg(feature = "json-rpc")]
#[test]
fn motion_snapshot_and_platform_info_json_round_trip() {
    use onboard_robot_control_sdk::{
        ActiveRelease, ControlErrorCode, ControlResponse, GimbalRunState, HAL_CAP_BODY_JOINTS,
        HAL_CAP_GIMBAL, HAL_CAP_IMU, InhibitReason, MAX_BODY_JOINTS, MotionMode, MotionPhase,
        MotionSnapshot, PlatformInfo, PlatformJointInfo, TerminationReason, read_frame,
        write_frame,
    };
    use std::io::Cursor;

    let guard = DeviceGuardSnapshot::fail_closed();
    let snap = MotionSnapshot {
        boot_id: u128::MAX,
        hal_boot_id: u128::MAX - 1,
        connection_epoch: 19,
        authority_epoch: 5,
        generation: 7,
        gimbal_generation: 3,
        mode: MotionMode::Policy,
        phase: MotionPhase::Active,
        termination_reason: TerminationReason::None,
        reflex_armed: false,
        reflex_active: false,
        reflex_trigger_seq: 0,
        slot: 42,
        sampled_at_ns: 999_000,
        active_policy_id: Some("bipedal_walk".into()),
        safety: guard,
        joint_valid_mask: 0x7FFFFD,
        joint_position_invalid_mask: 0x000002,
        joint_torque_on_mask: 0x7FFFFF,
        joint_fault_mask: 0,
        joint_position_rad: [0.125; MAX_BODY_JOINTS],
        joint_velocity_rad_per_s: [-0.05; MAX_BODY_JOINTS],
        joint_raw_position_word: [0x1A2B; MAX_BODY_JOINTS],
        gimbal_position_rad: [0.1, -0.2, 0.3],
        gimbal_commanded_rad: [0.15, -0.25, 0.35],
        gimbal_uncertainty_rad: [0.002, 0.003, 0.004],
        gimbal_run_state: GimbalRunState::Running,
        gimbal_stop_confirmed: false,
        gimbal_sample_ns: 999_123,
        gimbal_valid_mask: 0x05,
        gimbal_fault_code: 0x0012,
        gimbal_calibrated_mask: 0x07,
        imu_valid: true,
        imu_projected_gravity: [0.0, 0.0, -1.0],
        imu_angular_velocity_rad_per_s: [0.01, -0.02, 0.03],
        imu_orientation_wxyz: Some([
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
        ]),
        pressure: None,
        touch: None,
        rt_timing: None,
        body_electrical: None,
        joint_bus_voltage_mv: Vec::new(),
        joint_temperature_c: Vec::new(),
        joint_current_ma: Vec::new(),
        ready_off: false,
    };
    assert!(!snap.gimbal_stopped());
    assert!(!snap.motion_allowed());
    assert_eq!(snap.inhibit_reason(), InhibitReason::BootInhibited);
    assert!(snap.clear_required());
    assert!(!snap.clear_allowed());

    let resp = ControlResponse::Snapshot(Box::new(snap));
    let mut buf = Vec::new();
    write_frame(&mut buf, &resp).expect("encode MotionSnapshot with u128::MAX");
    let mut cursor = Cursor::new(buf);
    let decoded: ControlResponse =
        read_frame(&mut cursor).expect("decode MotionSnapshot with u128::MAX");
    assert_eq!(decoded, resp);

    // Verify snake_case wire representation of zero-alloc `gimbal_run_state`.
    let raw = serde_json::to_string(&resp).expect("serialize Snapshot to JSON string");
    assert!(raw.contains("\"gimbal_run_state\":\"running\""));

    for (code, wire_str) in [
        (
            ControlErrorCode::StopNotAuthorized,
            "\"stop_not_authorized\"",
        ),
        (ControlErrorCode::OutOfLimits, "\"out_of_limits\""),
        (ControlErrorCode::Timeout, "\"timeout\""),
    ] {
        assert_eq!(serde_json::to_string(&code).unwrap(), wire_str);
        assert_eq!(
            serde_json::from_str::<ControlErrorCode>(wire_str).unwrap(),
            code
        );
    }

    let pinfo = ControlResponse::PlatformInfo(Box::new(PlatformInfo {
        boot_id: 0x1234_5678,
        hal_boot_id: 0x9988_7766,
        hal_capabilities: HAL_CAP_BODY_JOINTS | HAL_CAP_GIMBAL | HAL_CAP_IMU,
        active_release: ActiveRelease {
            revision: 3,
            platform_digest: [0x11; 32],
            catalog_digest: [0x22; 32],
            approval_digest: [0x33; 32],
            catalog_generation: 4,
        },
        topology_sha256: [0x44; 32],
        calibration_sha256: [0x55; 32],
        resolved_limits_sha256: [0x66; 32],
        control_period_ns: 20_000_000,
        body_joints: vec![PlatformJointInfo {
            assembly_index: 0,
            name: "j0".into(),
            min_rad: Some(-1.0),
            max_rad: Some(1.0),
        }],
        policies: vec![onboard_robot_control_sdk::PlatformPolicyInfo {
            policy_id: "bipedal_walk".into(),
            active_mask: 0x0000_0001,
            default_kp_scale: 0.5,
            default_kd_scale: 0.0,
            entry_joint_positions_rad: Some([0.25; MAX_BODY_JOINTS]),
            entry_projected_gravity: Some([0.0, 0.0, -1.0]),
            entry_max_joint_error_rad: Some(0.35),
            entry_gravity_error_rad: Some(0.35),
            entry_angular_speed_rad_per_s: None,
        }],
    }));
    let mut pbuf = Vec::new();
    write_frame(&mut pbuf, &pinfo).expect("encode PlatformInfo");
    let mut pcur = Cursor::new(pbuf);
    let decoded_pinfo: ControlResponse = read_frame(&mut pcur).expect("decode PlatformInfo");
    assert_eq!(decoded_pinfo, pinfo);
}

#[cfg(feature = "json-rpc")]
#[test]
fn prepare_playback_max_waypoints_round_trips_within_max_control_frame_bytes() {
    use onboard_robot_control_sdk::{
        ControlRequest, MAX_BODY_JOINTS, MAX_CONTROL_FRAME_BYTES, MAX_PLAYBACK_WAYPOINTS,
        PlaybackWaypoint, VALID_BODY_JOINT_MASK, read_frame, write_frame,
    };
    use std::io::Cursor;

    let waypoints: Vec<PlaybackWaypoint> = (0..MAX_PLAYBACK_WAYPOINTS)
        .map(|i| PlaybackWaypoint {
            elapsed_ms: (i as u32) * 20,
            joint_mask: VALID_BODY_JOINT_MASK,
            positions_rad: [-1.234_567_8e-38_f32; MAX_BODY_JOINTS],
        })
        .collect();
    let req = ControlRequest::PreparePlayback {
        platform_digest: [0x11; 32],
        approval_digest: [0xAB; 32],
        catalog_generation: 3,
        kp_scale: Some(0.5),
        kd_scale: Some(0.0),
        waypoints,
    };
    let mut buf = Vec::new();
    write_frame(&mut buf, &req).expect("4096 playback waypoints MUST fit MAX_CONTROL_FRAME_BYTES");
    assert!(buf.len() <= MAX_CONTROL_FRAME_BYTES + 8);
    let mut cursor = Cursor::new(buf);
    let decoded: ControlRequest = read_frame(&mut cursor).expect("round-trip decode");
    assert_eq!(decoded, req);
}

#[cfg(feature = "json-rpc")]
#[test]
fn connect_verified_stream_and_reusable_frame_buffers_avoid_steady_state_realloc() {
    use onboard_robot_control_sdk::{
        ControlRequest, ControlResponse, connect_verified_stream, monotonic_ns, peer_identity,
        read_json_frame_with_buf, write_json_frame_with_buf,
    };
    use std::{fs, io::Cursor, os::unix::net::UnixListener, path::Path, time::Duration};

    assert_eq!(
        connect_verified_stream(Path::new("/dev/null"), None, Duration::from_millis(50))
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::PermissionDenied
    );
    let sock_path = std::env::temp_dir().join(format!(
        "rc-sdk-connect-verified-{}-{}.sock",
        std::process::id(),
        monotonic_ns()
    ));
    let _listener = UnixListener::bind(&sock_path).expect("bind temp sock");
    let ok_stream =
        connect_verified_stream(&sock_path, None, Duration::from_millis(200)).expect("connect");
    let my_uid = peer_identity(&ok_stream).expect("SO_PEERCRED").uid;
    drop(ok_stream);
    let verified = connect_verified_stream(&sock_path, Some(my_uid), Duration::from_millis(200))
        .expect("matching UID");
    assert_eq!(peer_identity(&verified).unwrap().uid, my_uid);
    let bad_uid = my_uid.wrapping_add(1);
    assert_eq!(
        connect_verified_stream(&sock_path, Some(bad_uid), Duration::from_millis(200))
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::PermissionDenied
    );
    let _ = fs::remove_file(&sock_path);

    let mut tx_buf = Vec::with_capacity(512);
    let mut rx_buf = Vec::with_capacity(512);
    let tx_cap_initial = tx_buf.capacity();
    let rx_cap_initial = rx_buf.capacity();
    for seq in 1..=5u64 {
        let mut wire = Vec::new();
        let req = ControlRequest::GetSnapshot;
        write_json_frame_with_buf(&mut wire, &mut tx_buf, &req).expect("write req");
        let mut cur = Cursor::new(wire);
        let decoded: ControlRequest =
            read_json_frame_with_buf(&mut cur, &mut rx_buf).expect("read req");
        assert_eq!(decoded, req);

        let mut resp_wire = Vec::new();
        let resp = ControlResponse::Accepted { generation: seq };
        write_json_frame_with_buf(&mut resp_wire, &mut tx_buf, &resp).expect("write resp");
        let mut rcur = Cursor::new(resp_wire);
        let decoded_resp: ControlResponse =
            read_json_frame_with_buf(&mut rcur, &mut rx_buf).expect("read resp");
        assert_eq!(decoded_resp, resp);
    }
    assert_eq!(tx_buf.capacity(), tx_cap_initial);
    assert_eq!(rx_buf.capacity(), rx_cap_initial);
}

#[test]
fn round2_ssot_validated_channels_fence_and_socket_paths() {
    use onboard_robot_control_sdk::{
        ChannelDynamics, ControlRequest, MAX_SKILL_CHANNELS, SkillChannelSpec, SkillChannelValue,
        SkillInput, ValidatedSkillChannels, connect_verified_stream,
    };
    use std::{path::Path, time::Duration};

    // R2-01: 17 channels rejected fail-closed; valid <=16 channels route default & explicit identically.
    let make_ch = |i: usize| SkillChannelSpec {
        id: format!("ch_{i:02}"),
        scale_exp: -3,
        min_ticks: -100,
        max_ticks: 100,
        origin_ticks: 0,
        step_ticks: 10,
        default_ticks: 0,
        dynamics: ChannelDynamics::Rate,
        unit: "m/s".into(),
        reference_frame: "body".into(),
    };
    let seventeen: Vec<SkillChannelSpec> = (0..=MAX_SKILL_CHANNELS).map(make_ch).collect();
    assert!(ValidatedSkillChannels::new(seventeen).is_err());

    let two = ValidatedSkillChannels::new(vec![make_ch(2), make_ch(1)]).unwrap();
    assert_eq!(two.as_slice()[0].id, "ch_01");
    assert_eq!(two.as_slice()[1].id, "ch_02");
    let def = two.default_input().unwrap();
    assert_eq!(def.channels.len(), 2);
    let explicit = two
        .validate_input(SkillInput {
            channels: vec![
                SkillChannelValue {
                    channel_id: "ch_02".into(),
                    value_ticks: 0,
                },
                SkillChannelValue {
                    channel_id: "ch_01".into(),
                    value_ticks: 0,
                },
            ],
        })
        .unwrap();
    assert_eq!(def, explicit);

    // ControlRequest::fenced (explicit mandatory authority-epoch fence wrapper).
    let base = ControlRequest::Stop {
        expected_generation: Some(4),
    };
    assert_eq!(
        base.clone().fenced(9),
        ControlRequest::Fenced {
            expected_authority_epoch: 9,
            request: Box::new(base),
        }
    );

    // R2-17: Nested /dev/ path rejected consistently via HWI SSOT.
    assert_eq!(
        connect_verified_stream(
            Path::new("/tmp/dev/control.sock"),
            None,
            Duration::from_millis(50)
        )
        .unwrap_err()
        .kind(),
        std::io::ErrorKind::PermissionDenied
    );
}

#[cfg(feature = "json-rpc")]
#[test]
fn round2_gimbal_run_state_serde_uses_hwi_ssot_labels() {
    use onboard_robot_control_sdk::{
        DeviceGuardSnapshot, GimbalRunState, MAX_BODY_JOINTS, MotionMode, MotionPhase,
        MotionSnapshot, TerminationReason,
    };

    for &label in GimbalRunState::VALID_STRS {
        let parsed = GimbalRunState::parse_str(label).expect("canonical label must parse");
        assert_eq!(parsed.as_str(), label);
        let mut snap = MotionSnapshot {
            boot_id: 1,
            hal_boot_id: 2,
            connection_epoch: 1,
            authority_epoch: 1,
            generation: 1,
            gimbal_generation: 1,
            mode: MotionMode::Standby,
            phase: MotionPhase::Idle,
            termination_reason: TerminationReason::None,
            reflex_armed: false,
            reflex_active: false,
            reflex_trigger_seq: 0,
            slot: 1,
            sampled_at_ns: 1,
            active_policy_id: None,
            safety: DeviceGuardSnapshot::fail_closed(),
            joint_valid_mask: 0,
            joint_position_invalid_mask: 0,
            joint_torque_on_mask: 0,
            joint_fault_mask: 0,
            joint_position_rad: [0.0; MAX_BODY_JOINTS],
            joint_velocity_rad_per_s: [0.0; MAX_BODY_JOINTS],
            joint_raw_position_word: [0; MAX_BODY_JOINTS],
            gimbal_position_rad: [0.0; 3],
            gimbal_commanded_rad: [0.0; 3],
            gimbal_uncertainty_rad: [0.0; 3],
            gimbal_run_state: parsed,
            gimbal_stop_confirmed: false,
            gimbal_sample_ns: 1,
            gimbal_valid_mask: 0,
            gimbal_fault_code: 0,
            gimbal_calibrated_mask: 0,
            imu_valid: false,
            imu_projected_gravity: [0.0; 3],
            imu_angular_velocity_rad_per_s: [0.0; 3],
            imu_orientation_wxyz: None,
            pressure: None,
            touch: None,
            rt_timing: None,
            body_electrical: None,
            joint_bus_voltage_mv: Vec::new(),
            joint_temperature_c: Vec::new(),
            joint_current_ma: Vec::new(),
            ready_off: false,
        };
        assert_eq!(snap.gimbal_stopped(), parsed.is_stopped());
        let json = serde_json::to_string(&snap).unwrap();
        let decoded: MotionSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.gimbal_run_state, parsed);

        let bad_json = json.replace(
            &format!("\"gimbal_run_state\":\"{label}\""),
            "\"gimbal_run_state\":\"bogus_state\"",
        );
        assert!(serde_json::from_str::<MotionSnapshot>(&bad_json).is_err());
        snap.gimbal_run_state = GimbalRunState::Stopped;
        assert!(snap.gimbal_stopped());
    }
}

#[cfg(feature = "json-rpc")]
#[test]
fn take_authority_and_exit_json_round_trip_and_defaults() {
    use onboard_robot_control_sdk::{ControlRequest, ExitAction};

    for (action, exp_gen) in [
        (ExitAction::Stop, Some(42)),
        (ExitAction::Release, Some(7)),
        (ExitAction::Stop, None),
        (ExitAction::Release, None),
    ] {
        let req = ControlRequest::TakeAuthorityAndExit {
            expected_boot_id: 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10,
            action,
            expected_generation: exp_gen,
        };
        let json = serde_json::to_string(&req).expect("serialize TakeAuthorityAndExit");
        let parsed: ControlRequest =
            serde_json::from_str(&json).expect("deserialize TakeAuthorityAndExit");
        assert_eq!(parsed, req);
    }
    // Omitting required wire fields MUST fail closed (no legacy serde(default) shims).
    let missing_boot =
        r#"{"take_authority_and_exit":{"action":"stop","expected_generation":null}}"#;
    assert!(serde_json::from_str::<ControlRequest>(missing_boot).is_err());
    let missing_ta_boot = r#"{"take_authority":{}}"#;
    assert!(serde_json::from_str::<ControlRequest>(missing_ta_boot).is_err());
}

#[cfg(feature = "json-rpc")]
#[test]
fn motion_snapshot_encoder_wrap_fields_round_trip_and_default_when_omitted() {
    use onboard_robot_control_sdk::{
        GimbalRunState, MAX_BODY_JOINTS, MotionMode, MotionPhase, MotionSnapshot, TerminationReason,
    };

    let mut raw_words = [0u16; MAX_BODY_JOINTS];
    raw_words[2] = 0xFFFE;
    raw_words[7] = 0x0400;
    let snap = MotionSnapshot {
        boot_id: 1,
        hal_boot_id: 2,
        connection_epoch: 1,
        authority_epoch: 1,
        generation: 1,
        gimbal_generation: 1,
        mode: MotionMode::Standby,
        phase: MotionPhase::Idle,
        termination_reason: TerminationReason::None,
        reflex_armed: false,
        reflex_active: false,
        reflex_trigger_seq: 0,
        slot: 10,
        sampled_at_ns: 1000,
        active_policy_id: None,
        safety: DeviceGuardSnapshot::fail_closed(),
        joint_valid_mask: 0x7FFF_FFFB,
        joint_position_invalid_mask: 0x0000_0004,
        joint_torque_on_mask: 0,
        joint_fault_mask: 0,
        joint_position_rad: [0.0; MAX_BODY_JOINTS],
        joint_velocity_rad_per_s: [0.0; MAX_BODY_JOINTS],
        joint_raw_position_word: raw_words,
        gimbal_position_rad: [0.0; 3],
        gimbal_commanded_rad: [0.0; 3],
        gimbal_uncertainty_rad: [0.0; 3],
        gimbal_run_state: GimbalRunState::Stopped,
        gimbal_stop_confirmed: true,
        gimbal_sample_ns: 1000,
        gimbal_valid_mask: 0,
        gimbal_fault_code: 0,
        gimbal_calibrated_mask: 0,
        imu_valid: false,
        imu_projected_gravity: [0.0; 3],
        imu_angular_velocity_rad_per_s: [0.0; 3],
        imu_orientation_wxyz: None,
        pressure: None,
        touch: None,
        rt_timing: None,
        body_electrical: None,
        joint_bus_voltage_mv: Vec::new(),
        joint_temperature_c: Vec::new(),
        joint_current_ma: Vec::new(),
        ready_off: false,
    };

    let mut val = serde_json::to_value(&snap).expect("serialize MotionSnapshot");
    let decoded: MotionSnapshot =
        serde_json::from_value(val.clone()).expect("round-trip MotionSnapshot");
    assert_eq!(decoded.joint_position_invalid_mask, 0x0000_0004);
    assert_eq!(decoded.joint_raw_position_word, raw_words);

    // Omitting always-serialized wire fields MUST fail closed (no legacy serde(default) shims).
    val.as_object_mut()
        .expect("JSON object")
        .remove("joint_position_invalid_mask");
    assert!(serde_json::from_value::<MotionSnapshot>(val.clone()).is_err());
    val.as_object_mut()
        .expect("JSON object")
        .remove("joint_raw_position_word");
    assert!(serde_json::from_value::<MotionSnapshot>(val).is_err());
}
