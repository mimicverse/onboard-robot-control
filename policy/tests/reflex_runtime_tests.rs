// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Direct public-API verification for promoted `onboard-robot-control-policy` primitives:
//! - [`DeviceJointFeedbackView`] & [`body_observation_from_device`]
//! - [`FallReflexRuntime`] composed of [`ReflexConfig`], [`ReflexObservationBuffer`], and
//!   pre-trigger 2-state [`ReflexLifecycle`] (`Disarmed | Armed`)
//! - Single external-ownership [`ProtectingEpisode`] stepping (`try_trigger_episode_rt`,
//!   `observe_active_episode_rt`, `step_episode_with`, `step_episode_direct`)
//! - Open-loop command-only pitch (`valid_mask = 0x05`, `uncertainty_rad[1] > 0.0`) fallback &
//!   `adopted_target` observation.

use onboard_hardware_sdk::hal_rt::{
    DeviceGuardSnapshot, DeviceState, GimbalCmdOutcome, GimbalFeedback, GimbalRunState,
    MAX_BODY_JOINTS, MAX_GIMBAL_AXES, VALID_GIMBAL_AXIS_MASK,
};
use onboard_robot_control_policy::{
    BoundReflexAxes, BoundReflexAxis, DeviceJointFeedbackView, EvaluationFailureKind,
    FallReflexRuntime, JointFeedback, PolicySlotId, PolicyState, PreloadedSafetyReflex,
    ProtectingEpisode, ReflexArmingSpec, ReflexAxisTarget, ReflexConfig, ReflexFrameLayout,
    ReflexGimbalOverride, ReflexLayout, ReflexLifecycle, ReflexObservationBuffer, ReflexPolicy,
    ReflexSettleSpec, ReflexSpec, ReflexStepDecision, ReflexStepOutcome, ReflexTimingSpec,
    ReflexTriggerSpec, Runtime, SkillPolicy, body_observation_from_device,
};
use std::{collections::BTreeMap, sync::Arc};

const PERIOD_NS: u64 = 20_000_000;
/// Matches open-loop command-only pitch angular uncertainty (~5 deg).
const COMMAND_ONLY_PITCH_UNCERTAINTY_RAD: f32 = 0.087_266_46;

fn make_spec(max_slots: u32, unmeasured_joint: &str) -> ReflexSpec {
    let stand_ref = BTreeMap::from([("b0".to_owned(), 0.0), ("b1".to_owned(), 0.0)]);
    ReflexSpec {
        protocol: "test.reflex.v1".to_owned(),
        release_id: "r1".to_owned(),
        timing: ReflexTimingSpec {
            sample_valid_ns: 40_000_000,
            max_slots,
            unmeasured_velocity_joints: vec![unmeasured_joint.to_owned()],
        },
        arming: ReflexArmingSpec {
            gravity_target: [0.0, 0.0, -1.0],
            max_tilt_rad: 0.25,
            max_gyro_rad_s: 1.5,
            stable_ticks: 2,
        },
        trigger: ReflexTriggerSpec {
            hard_tilt_rad: 0.45,
            min_tilt_rad: 0.15,
            lead_s: 0.10,
            pred_tilt_rad: 0.40,
            confirm_ticks: 1,
        },
        settle: ReflexSettleSpec {
            window_start_slot: 1,
            window_end_slot: 2,
            consecutive_ticks: 2,
            max_tilt_rad: 0.30,
            max_gyro_rad_s: 0.40,
            max_joint_err_rad: 0.30,
            stand_reference_rad: stand_ref,
        },
    }
}

fn make_preloaded_for_gimbal_slot(max_slots: u32, gimbal_slot: usize) -> PreloadedSafetyReflex {
    let axis_count = 3; // 2 body + 1 gimbal; remaining 2 gimbal slots held
    let frame_layout = ReflexFrameLayout::new(axis_count, true).unwrap();
    let axes = vec![
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(1),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Gimbal(gimbal_slot),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.25,
            target_hi: 0.25,
            vel_unmeasured: true,
            stand_ref_rad: None,
        },
    ];
    PreloadedSafetyReflex {
        slot_id: PolicySlotId(0),
        spec: make_spec(max_slots, "g_axis"),
        layout: ReflexLayout {
            history_len: 3,
            frame_dim: frame_layout.frame_dim,
            axis_count,
            frame_layout,
            period_ns: PERIOD_NS,
            gyro_scale_rad_s: 2.0,
            velocity_scale_rad_s: 4.0,
            has_remaining_slot: true,
        },
        bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
        active_mask: 0b11,
        present_gimbal_mask: VALID_GIMBAL_AXIS_MASK,
        kp_scale: 0.5,
        kd_scale: 0.1,
    }
}

fn make_preloaded(max_slots: u32) -> PreloadedSafetyReflex {
    make_preloaded_for_gimbal_slot(max_slots, 1)
}

fn make_device(slot: u64, now_ns: u64, tilt_rad: f32) -> DeviceState {
    let mut dev = DeviceState::fail_closed();
    dev.slot = slot;
    dev.safety = DeviceGuardSnapshot {
        valid_until_ns: now_ns + 100_000_000,
        estop_epoch: 0,
        last_estop_trip_id: 0,
        clear_ack_seq: 0,
        clear_reject_code: 0,
        estop_latched: false,
        output_inhibited: false,
        boot_inhibited: false,
        fault_mask: 0,
        unconfirmed_mask: 0,
    };
    dev.body.sample_ns = now_ns - 1_000_000;
    dev.body.valid_mask = 0b11;
    dev.body.torque_on_mask = 0b11;
    dev.body.position_rad = [0.0; MAX_BODY_JOINTS];
    dev.body.velocity_rad_per_s = [0.0; MAX_BODY_JOINTS];
    dev.imu.valid = true;
    dev.imu.sample_start_ns = now_ns - 2_000_000;
    dev.imu.sample_end_ns = now_ns - 1_000_000;
    dev.imu.projected_gravity = [tilt_rad.sin(), 0.0, -tilt_rad.cos()];
    dev.imu.angular_velocity_rad_per_s = [0.01, -0.02, 0.03];
    dev.imu.orientation_xyzw = [0.1, 0.2, 0.3, 0.9];
    dev.gimbal = GimbalFeedback {
        sample_ns: now_ns - 1_000_000,
        valid_mask: VALID_GIMBAL_AXIS_MASK,
        run_state: GimbalRunState::Running,
        stop_confirmed: false,
        calibrated_mask: VALID_GIMBAL_AXIS_MASK,
        fault_code: 0,
        cmd_slot: 0,
        cmd_outcome: GimbalCmdOutcome::None,
        position_rad: [0.12, 0.0, -0.07],
        commanded_rad: [0.12, 0.0, -0.07],
        uncertainty_rad: [0.0; MAX_GIMBAL_AXES],
    };
    dev
}

#[test]
fn device_observation_adapters_convert_body_and_joints_without_alloc() {
    let mut dev = make_device(1, 100_000_000, 0.0);
    dev.body.position_rad[0] = 0.25;
    dev.body.velocity_rad_per_s[0] = -0.5;
    dev.body.valid_mask = 0b01; // joint 0 valid, joint 1 invalid

    let body = body_observation_from_device(&dev);
    assert_eq!(body.first_observed_ns, dev.imu.sample_start_ns);
    assert_eq!(body.last_observed_ns, dev.imu.sample_end_ns);
    let wxyz = body.orientation_wxyz.expect("orientation_wxyz present");
    assert!((wxyz[0] - f64::from(0.9_f32)).abs() < 1e-6);
    assert!((wxyz[1] - f64::from(0.1_f32)).abs() < 1e-6);
    assert!((wxyz[2] - f64::from(0.2_f32)).abs() < 1e-6);
    assert!((wxyz[3] - f64::from(0.3_f32)).abs() < 1e-6);

    let names_owned = vec!["j0".to_owned(), "j1".to_owned()];
    let view_owned = DeviceJointFeedbackView::new(&names_owned, &dev, 2);
    assert_eq!(view_owned.joint_count(), 2);
    let s0 = view_owned.sample(0).expect("valid joint 0");
    assert_eq!(s0.joint, "j0");
    assert!((s0.position_rad - 0.25).abs() < 1e-6);
    assert!((s0.velocity_rad_per_s.unwrap() + 0.5).abs() < 1e-6);
    assert!(view_owned.sample(1).is_none());
    assert!(view_owned.sample(2).is_none());

    // Static `&[&str]` slice is also supported without allocation.
    let names_static = ["j0", "j1"];
    let view_static = DeviceJointFeedbackView::new(&names_static, &dev, 2);
    assert_eq!(view_static.sample(0).unwrap().joint, "j0");
}

#[test]
fn fall_reflex_runtime_single_external_episode_api_and_direct_wrapper() {
    // Compile-time check that all core root re-exports and `step_episode_direct` are visible.
    let _type_checks: fn(
        &Runtime,
        &SkillPolicy,
        Box<dyn PolicyState>,
        &ReflexPolicy,
        &ReflexConfig,
        &ReflexObservationBuffer,
    ) = |_, _, _, _, _, _| {};
    let _direct_fn: fn(
        &mut FallReflexRuntime,
        &mut ProtectingEpisode,
        &DeviceState,
        u64,
        &ReflexPolicy,
    ) -> Result<ReflexStepOutcome, EvaluationFailureKind> = FallReflexRuntime::step_episode_direct;

    let mut rt = FallReflexRuntime::new(make_preloaded(4)).unwrap();
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Disarmed { arm_streak: 0 });
    assert!(!rt.is_armed());

    // 2 upright ticks arm the reflex (`stable_ticks == 2`).
    let mut now = 1_000_000_000u64;
    let d1 = make_device(1, now, 0.02);
    assert!(rt.try_trigger_episode_rt(&d1, now, true).is_none());
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Disarmed { arm_streak: 1 });

    now += PERIOD_NS;
    let d2 = make_device(2, now, 0.02);
    assert!(rt.try_trigger_episode_rt(&d2, now, true).is_none());
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Armed { trigger_streak: 0 });
    assert!(rt.is_armed());

    // Hard tilt returns an externally-owned ProtectingEpisode token and disarms lifecycle.
    now += PERIOD_NS;
    let d3 = make_device(3, now, 0.55);
    let mut episode = rt
        .try_trigger_episode_rt(&d3, now, true)
        .expect("hard tilt must return authoritative ProtectingEpisode token");
    assert_eq!(episode.start_slot, 3);
    assert_eq!(episode.settle_streak, 0);
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Disarmed { arm_streak: 0 });
    assert!(!rt.is_armed());

    // Step 0 (fallen): clamps targets & captures held uncontrolled gimbal axes (slots 0 & 2).
    let expected_words = rt.config().history_words();
    let out0 = rt
        .step_episode_with(&mut episode, &d3, now, |snap, pos, raw| -> Result<(), ()> {
            assert_eq!(snap.len(), expected_words);
            pos.copy_from_slice(&[0.95, -0.50, 0.40]);
            raw.copy_from_slice(pos);
            Ok(())
        })
        .unwrap();
    assert_eq!(out0.decision, ReflexStepDecision::Active);
    assert!((out0.body_targets_rad[0] - 0.80).abs() < 1e-6);
    assert!((out0.body_targets_rad[1] + 0.50).abs() < 1e-6);
    let ReflexGimbalOverride {
        target_rad,
        reflex_mask,
        present_mask,
    } = out0.gimbal_override.expect("gimbal override expected");
    assert_eq!(reflex_mask, 0b010);
    assert_eq!(present_mask, VALID_GIMBAL_AXIS_MASK);
    assert_eq!(episode.held_gimbal_mask, 0b101);
    assert!((target_rad[0] - 0.12).abs() < 1e-6);
    assert!((target_rad[1] - 0.25).abs() < 1e-6);
    assert!((target_rad[2] + 0.07).abs() < 1e-6);

    // Steps 1 & 2 (upright within settle window [1..=2], consecutive_ticks == 2) -> UprightRecovered!
    now += PERIOD_NS;
    let d4 = make_device(4, now, 0.05);
    rt.observe_active_episode_rt(&d4, now, &episode);
    let out1 = rt
        .step_episode_with(&mut episode, &d4, now, |_, pos, raw| -> Result<(), ()> {
            pos.fill(0.0);
            raw.fill(0.0);
            Ok(())
        })
        .unwrap();
    assert_eq!(out1.decision, ReflexStepDecision::Active);
    assert_eq!(episode.settle_streak, 1);

    now += PERIOD_NS;
    let d5 = make_device(5, now, 0.04);
    rt.observe_active_episode_rt(&d5, now, &episode);
    let out2 = rt
        .step_episode_with(&mut episode, &d5, now, |_, pos, raw| -> Result<(), ()> {
            pos.fill(0.0);
            raw.fill(0.0);
            Ok(())
        })
        .unwrap();
    assert_eq!(out2.decision, ReflexStepDecision::UprightRecovered);
    assert_eq!(episode.settle_streak, 2);
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Disarmed { arm_streak: 0 });
}

#[test]
fn open_loop_command_only_pitch_uncontrolled_hold_and_adopted_target_observation() {
    // Part A: Reflex owns Yaw (slot 0); Pitch (slot 1) is uncontrolled open-loop command-only
    // (`valid_mask = 0x05`, `uncertainty_rad[1] > 0.0`, finite `commanded_rad[1]`).
    // Uncontrolled command-only Pitch MUST fall back to `commanded_rad[1]` rather than suppressing override!
    let mut rt_yaw = FallReflexRuntime::new(make_preloaded_for_gimbal_slot(6, 0)).unwrap();
    let mut now = 3_000_000_000u64;

    let make_cmd_only_pitch_dev = |slot: u64, t_ns: u64, tilt_rad: f32, pitch_cmd: f32| {
        let mut dev = make_device(slot, t_ns, tilt_rad);
        dev.gimbal.valid_mask = 0x05; // yaw (0) + roll (2) measured; pitch (1) command-only
        dev.gimbal.position_rad = [0.10, 0.0, -0.08];
        dev.gimbal.commanded_rad = [0.10, pitch_cmd, -0.08];
        dev.gimbal.uncertainty_rad = [0.0, COMMAND_ONLY_PITCH_UNCERTAINTY_RAD, 0.0];
        dev
    };

    assert!(
        rt_yaw
            .try_trigger_episode_rt(&make_cmd_only_pitch_dev(1, now, 0.02, -0.15), now, true)
            .is_none()
    );
    now += PERIOD_NS;
    assert!(
        rt_yaw
            .try_trigger_episode_rt(&make_cmd_only_pitch_dev(2, now, 0.02, -0.15), now, true)
            .is_none()
    );
    now += PERIOD_NS;
    let d3 = make_cmd_only_pitch_dev(3, now, 0.55, -0.15);
    let mut ep = rt_yaw
        .try_trigger_episode_rt(&d3, now, true)
        .expect("trigger on hard tilt");
    let out = rt_yaw
        .step_episode_with(&mut ep, &d3, now, |_, pos, raw| -> Result<(), ()> {
            pos.copy_from_slice(&[0.2, -0.2, 0.18]);
            raw.copy_from_slice(pos);
            Ok(())
        })
        .unwrap();
    let ov = out
        .gimbal_override
        .expect("open-loop command-only pitch must NOT suppress reflex gimbal override");
    assert_eq!(ov.reflex_mask, 0b001);
    assert!((ov.target_rad[0] - 0.18).abs() < 1e-6);
    assert!(
        (ov.target_rad[1] - (-0.15)).abs() < 1e-6,
        "uncontrolled command-only pitch must hold commanded_rad[1] (-0.15), got {}",
        ov.target_rad[1]
    );
    assert!((ov.target_rad[2] - (-0.08)).abs() < 1e-6);

    // Genuinely invalid non-command-only pitch (`valid_mask = 0x05`, `uncertainty_rad[1] == 0.0`)
    // MUST still be rejected fail-closed!
    now += PERIOD_NS;
    let mut d4_unknown_pitch = make_cmd_only_pitch_dev(4, now, 0.55, -0.15);
    d4_unknown_pitch.gimbal.uncertainty_rad[1] = 0.0;
    rt_yaw.observe_active_episode_rt(&d4_unknown_pitch, now, &ep);
    let out_reject = rt_yaw
        .step_episode_with(
            &mut ep,
            &d4_unknown_pitch,
            now,
            |_, pos, raw| -> Result<(), ()> {
                pos.copy_from_slice(&[0.2, -0.2, 0.18]);
                raw.copy_from_slice(pos);
                Ok(())
            },
        )
        .unwrap();
    assert!(
        out_reject.gimbal_override.is_none(),
        "genuinely invalid non-command-only pitch must still fail closed"
    );

    // Part B: Reflex owns Pitch (slot 1); verify history observation marks `q` & `dq` invalid
    // while accepting `adopted_target` from finite command-only `commanded_rad[1]`!
    let mut rt_pitch = FallReflexRuntime::new(make_preloaded_for_gimbal_slot(6, 1)).unwrap();
    let fl = rt_pitch.config().layout().frame_layout;
    let f_dim = rt_pitch.config().layout().frame_dim;
    let h_len = rt_pitch.config().layout().history_len;
    let d_obs = make_cmd_only_pitch_dev(1, now, 0.02, -0.17);
    let _ = rt_pitch.try_trigger_episode_rt(&d_obs, now, true);
    let hist = rt_pitch.observation_buffer().history_slice();
    let tail = &hist[(h_len - 1) * f_dim..h_len * f_dim];
    let pitch_oi = 2; // axis 2 is Gimbal(1)
    assert_eq!(
        tail[fl.valid_index(fl.q_signal(pitch_oi))],
        0.0,
        "command-only PWM pitch q must remain honestly unmeasured"
    );
    assert_eq!(
        tail[fl.valid_index(fl.dq_signal(pitch_oi))],
        0.0,
        "command-only PWM pitch dq must remain unmeasured"
    );
    assert_eq!(
        tail[fl.valid_index(fl.adopted_target_signal(pitch_oi))],
        1.0,
        "command-only PWM pitch adopted_target must be marked valid while Running"
    );
    assert!(
        (tail[fl.value_index(fl.adopted_target_signal(pitch_oi))] - f64::from(-0.17_f32)).abs()
            < 1e-6,
        "command-only PWM pitch adopted_target must carry commanded_rad[1]"
    );
}

#[test]
fn instantaneous_gyro_tilt_rate_triggers_with_zero_lag_and_ignores_yaw_or_recovery() {
    // Arm the runtime (`stable_ticks == 2`, `min_tilt == 0.15`, `lead_s == 0.10`,
    // `pred_tilt == 0.40`, `hard_tilt == 0.45`).
    let arm_runtime = || {
        let mut rt = FallReflexRuntime::new(make_preloaded(6)).unwrap();
        let mut now = 5_000_000_000u64;
        for s in 1..=2u64 {
            let mut d = make_device(s, now, 0.02);
            d.imu.angular_velocity_rad_per_s = [0.0, 0.0, 0.0];
            assert!(rt.try_trigger_episode_rt(&d, now, true).is_none());
            now += PERIOD_NS;
        }
        assert!(rt.is_armed());
        (rt, now)
    };

    // 1. Pure yaw spin (`w` along body Z) and spin parallel to gravity at `tilt = 0.20 rad`
    //    produce zero instantaneous tilt-rate and MUST NOT false-trigger.
    {
        let (mut rt, mut now) = arm_runtime();
        let mut d_yaw = make_device(3, now, 0.20);
        d_yaw.imu.angular_velocity_rad_per_s = [0.0, 0.0, 6.0];
        assert!(
            rt.try_trigger_episode_rt(&d_yaw, now, true).is_none(),
            "pure body-z yaw spin must produce zero tilt-rate"
        );
        now += PERIOD_NS;
        let mut d_grav_spin = make_device(4, now, 0.20);
        d_grav_spin.imu.angular_velocity_rad_per_s =
            [6.0 * 0.20_f32.sin(), 0.0, -6.0 * 0.20_f32.cos()];
        assert!(
            rt.try_trigger_episode_rt(&d_grav_spin, now, true).is_none(),
            "spin parallel to projected gravity must produce zero tilt-rate"
        );
    }

    // 2. Recovering toward upright (`tilt = 0.20 rad` with `w_y = -3.0 rad/s` opposing forward tilt)
    //    MUST NOT trigger even though finite difference from `0.02 -> 0.20` over 20 ms would have
    //    computed `+9.0 rad/s`!
    {
        let (mut rt, now) = arm_runtime();
        let mut d_rec = make_device(3, now, 0.20);
        d_rec.imu.angular_velocity_rad_per_s = [0.0, -3.0, 0.0];
        assert!(
            rt.try_trigger_episode_rt(&d_rec, now, true).is_none(),
            "recovering angular velocity opposing tilt must suppress predictive trigger"
        );
    }

    // 3. Zero-lag first-tick predictive trigger: settle at steady `tilt = 0.20 rad` (`fd_rate == 0`),
    //    then apply forward pitch rate `w_y = +2.5 rad/s` (`pred = 0.20 + 0.10*2.5 = 0.45 >= 0.40`).
    //    Must trigger immediately on that exact tick without waiting for a second tilted sample!
    {
        let (mut rt, mut now) = arm_runtime();
        let mut d_hold = make_device(3, now, 0.20);
        d_hold.imu.angular_velocity_rad_per_s = [0.0, 0.05, 0.0];
        assert!(rt.try_trigger_episode_rt(&d_hold, now, true).is_none());

        now += PERIOD_NS;
        let mut d_fall = make_device(4, now, 0.20);
        d_fall.imu.angular_velocity_rad_per_s = [0.0, 2.5, 0.0];
        let ep = rt
            .try_trigger_episode_rt(&d_fall, now, true)
            .expect("instantaneous gyro tilt-rate must fire on first falling tick with zero lag");
        assert_eq!(ep.start_slot, 4);
    }

    // 4. Roll-axis parity with HAL quaternion propagation (`g = [0, -sin(theta), -cos(theta)]`,
    //    positive `w_x` increases roll tilt): must trigger on first tick, while `-w_x` must not.
    {
        let (mut rt, mut now) = arm_runtime();
        let theta = 0.20_f32;
        let mut d_roll_rec = make_device(3, now, 0.0);
        d_roll_rec.imu.projected_gravity = [0.0, -theta.sin(), -theta.cos()];
        d_roll_rec.imu.angular_velocity_rad_per_s = [-2.5, 0.0, 0.0];
        assert!(
            rt.try_trigger_episode_rt(&d_roll_rec, now, true).is_none(),
            "recovering roll rate must not trigger"
        );

        now += PERIOD_NS;
        let mut d_roll_fall = make_device(4, now, 0.0);
        d_roll_fall.imu.projected_gravity = [0.0, -theta.sin(), -theta.cos()];
        d_roll_fall.imu.angular_velocity_rad_per_s = [2.5, 0.0, 0.0];
        let ep = rt
            .try_trigger_episode_rt(&d_roll_fall, now, true)
            .expect("falling roll rate must trigger immediately");
        assert_eq!(ep.start_slot, 4);
    }
}

#[test]
fn armed_reflex_disarms_immediately_on_imu_invalid_or_stale() {
    let mut rt = FallReflexRuntime::new(make_preloaded(6)).unwrap();
    let mut now = 6_000_000_000u64;
    for s in 1..=2u64 {
        assert!(
            rt.try_trigger_episode_rt(&make_device(s, now, 0.02), now, true)
                .is_none()
        );
        now += PERIOD_NS;
    }
    assert!(rt.is_armed());

    // Invalid IMU must disarm immediately (never stay Armed).
    let mut d_invalid = make_device(3, now, 0.02);
    d_invalid.imu.valid = false;
    assert!(rt.try_trigger_episode_rt(&d_invalid, now, true).is_none());
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Disarmed { arm_streak: 0 });
    assert!(!rt.is_armed());

    // Re-arm with 2 fresh upright ticks, then test stale IMU (> 40 ms).
    for s in 4..=5u64 {
        now += PERIOD_NS;
        assert!(
            rt.try_trigger_episode_rt(&make_device(s, now, 0.02), now, true)
                .is_none()
        );
    }
    assert!(rt.is_armed());

    now += PERIOD_NS;
    let mut d_stale = make_device(6, now, 0.02);
    d_stale.imu.sample_end_ns = now - 50_000_000;
    d_stale.imu.sample_start_ns = d_stale.imu.sample_end_ns - 1_000_000;
    assert!(rt.try_trigger_episode_rt(&d_stale, now, true).is_none());
    assert_eq!(rt.lifecycle(), ReflexLifecycle::Disarmed { arm_streak: 0 });
    assert!(!rt.is_armed());
}

#[test]
fn prev_gimbal_sample_per_axis_valid_mask_blocks_invalid_to_valid_first_frame_dq() {
    // Measurable Yaw (slot 0) and Roll (slot 2); command-only Pitch (slot 1) is unmeasured.
    let axis_count = 4; // 2 body + Yaw(0) + Roll(2)
    let frame_layout = ReflexFrameLayout::new(axis_count, true).unwrap();
    let axes = vec![
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(1),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Gimbal(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.5,
            target_hi: 0.5,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Gimbal(2),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.5,
            target_hi: 0.5,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
    ];
    let preloaded = PreloadedSafetyReflex {
        slot_id: PolicySlotId(0),
        spec: make_spec(6, "g_unused"),
        layout: ReflexLayout {
            history_len: 3,
            frame_dim: frame_layout.frame_dim,
            axis_count,
            frame_layout,
            period_ns: PERIOD_NS,
            gyro_scale_rad_s: 2.0,
            velocity_scale_rad_s: 4.0,
            has_remaining_slot: true,
        },
        bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
        active_mask: 0b11,
        present_gimbal_mask: VALID_GIMBAL_AXIS_MASK,
        kp_scale: 0.5,
        kd_scale: 0.1,
    };
    let mut rt = FallReflexRuntime::new(preloaded).unwrap();
    let fl = rt.config().layout().frame_layout;
    let f_dim = rt.config().layout().frame_dim;
    let h_len = rt.config().layout().history_len;
    let mut now = 7_000_000_000u64;

    // Frame 1: Roll (bit 2) valid, Yaw (bit 0) invalid with finite stale position 0.40.
    let mut d1 = make_device(1, now, 0.02);
    d1.gimbal.valid_mask = 0x04;
    d1.gimbal.position_rad = [0.40, 0.0, 0.10];
    let _ = rt.try_trigger_episode_rt(&d1, now, true);

    // Frame 2: Yaw recovers (`valid_mask = 0x05`, pos=0.05) while Roll stays valid (0.10 -> 0.14).
    // Yaw MUST provide `q` valid and `dq` INVALID on recovery first frame; Roll MUST provide valid `dq`!
    now += PERIOD_NS;
    let mut d2 = make_device(2, now, 0.02);
    d2.gimbal.valid_mask = 0x05;
    d2.gimbal.position_rad = [0.05, 0.0, 0.14];
    let _ = rt.try_trigger_episode_rt(&d2, now, true);
    let hist = rt.observation_buffer().history_slice();
    let tail = &hist[(h_len - 1) * f_dim..h_len * f_dim];
    let yaw_oi = 2;
    let roll_oi = 3;
    assert_eq!(tail[fl.valid_index(fl.q_signal(yaw_oi))], 1.0);
    assert_eq!(
        tail[fl.valid_index(fl.dq_signal(yaw_oi))],
        0.0,
        "Yaw recovering from invalid -> valid must NOT synthesize finite-diff dq on first frame"
    );
    assert_eq!(tail[fl.valid_index(fl.q_signal(roll_oi))], 1.0);
    assert_eq!(
        tail[fl.valid_index(fl.dq_signal(roll_oi))],
        1.0,
        "Continuously valid Roll must produce valid dq"
    );

    // Frame 3: Yaw remains valid (0.05 -> 0.09 over 20ms -> 2.0 rad/s -> normalized 0.5) -> dq valid!
    now += PERIOD_NS;
    let mut d3 = make_device(3, now, 0.02);
    d3.gimbal.valid_mask = 0x05;
    d3.gimbal.position_rad = [0.09, 0.0, 0.14];
    let _ = rt.try_trigger_episode_rt(&d3, now, true);
    let hist3 = rt.observation_buffer().history_slice();
    let tail3 = &hist3[(h_len - 1) * f_dim..h_len * f_dim];
    assert_eq!(tail3[fl.valid_index(fl.dq_signal(yaw_oi))], 1.0);
    assert!((tail3[fl.value_index(fl.dq_signal(yaw_oi))] - 0.5).abs() < 1e-4);
}

#[test]
fn upright_recovery_requires_fresh_valid_measurable_gimbal_axes_while_allowing_unmeasured() {
    // 2 body + measurable Yaw(0) + unmeasured command-only Pitch(1).
    let axis_count = 4;
    let frame_layout = ReflexFrameLayout::new(axis_count, true).unwrap();
    let axes = vec![
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Body(1),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.8,
            target_hi: 0.8,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Gimbal(0),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.5,
            target_hi: 0.5,
            vel_unmeasured: false,
            stand_ref_rad: Some(0.0),
        },
        BoundReflexAxis {
            target: ReflexAxisTarget::Gimbal(1),
            sensor_center: 0.0,
            sensor_inv_scale: 1.0,
            target_lo: -0.5,
            target_hi: 0.5,
            vel_unmeasured: true,
            stand_ref_rad: Some(0.0),
        },
    ];
    let mut spec = make_spec(10, "g_pitch");
    spec.settle.window_start_slot = 1;
    spec.settle.window_end_slot = 6;
    spec.settle.consecutive_ticks = 2;
    let preloaded = PreloadedSafetyReflex {
        slot_id: PolicySlotId(0),
        spec,
        layout: ReflexLayout {
            history_len: 3,
            frame_dim: frame_layout.frame_dim,
            axis_count,
            frame_layout,
            period_ns: PERIOD_NS,
            gyro_scale_rad_s: 2.0,
            velocity_scale_rad_s: 4.0,
            has_remaining_slot: true,
        },
        bound_axes: BoundReflexAxes::from_axes(Arc::from(axes)).unwrap(),
        active_mask: 0b11,
        present_gimbal_mask: VALID_GIMBAL_AXIS_MASK,
        kp_scale: 0.5,
        kd_scale: 0.1,
    };
    let mut rt = FallReflexRuntime::new(preloaded).unwrap();
    let mut now = 8_000_000_000u64;
    for s in 1..=2u64 {
        assert!(
            rt.try_trigger_episode_rt(&make_device(s, now, 0.02), now, true)
                .is_none()
        );
        now += PERIOD_NS;
    }
    let d3 = make_device(3, now, 0.55);
    let mut ep = rt.try_trigger_episode_rt(&d3, now, true).expect("trigger");

    // Slot 4 (elapsed=1): measurable Yaw invalid (`valid_mask = 0x04`) -> streak MUST NOT advance!
    now += PERIOD_NS;
    let mut d4_no_yaw = make_device(4, now, 0.02);
    d4_no_yaw.gimbal.valid_mask = 0x04;
    d4_no_yaw.gimbal.position_rad = [0.0, 0.0, 0.0];
    rt.observe_active_episode_rt(&d4_no_yaw, now, &ep);
    let out4 = rt
        .step_episode_with(&mut ep, &d4_no_yaw, now, |_, pos, raw| -> Result<(), ()> {
            pos.fill(0.0);
            raw.fill(0.0);
            Ok(())
        })
        .unwrap();
    assert_eq!(out4.decision, ReflexStepDecision::Active);
    assert_eq!(ep.settle_streak, 0);

    // Slot 5 (elapsed=2): Yaw valid, BUT gimbal sample stale (> 40 ms) -> streak MUST NOT advance!
    now += PERIOD_NS;
    let mut d5_stale_g = make_device(5, now, 0.02);
    d5_stale_g.gimbal.valid_mask = 0x05;
    d5_stale_g.gimbal.sample_ns = now - 50_000_000;
    d5_stale_g.gimbal.position_rad = [0.0, 0.0, 0.0];
    rt.observe_active_episode_rt(&d5_stale_g, now, &ep);
    let out5 = rt
        .step_episode_with(&mut ep, &d5_stale_g, now, |_, pos, raw| -> Result<(), ()> {
            pos.fill(0.0);
            raw.fill(0.0);
            Ok(())
        })
        .unwrap();
    assert_eq!(out5.decision, ReflexStepDecision::Active);
    assert_eq!(ep.settle_streak, 0);

    // Slots 6 & 7: Fresh valid Yaw (0x05 — unmeasured command-only Pitch bit 1 clear) -> recovers!
    for s in 6..=7u64 {
        now += PERIOD_NS;
        let mut d_ok = make_device(s, now, 0.02);
        d_ok.gimbal.valid_mask = 0x05;
        d_ok.gimbal.position_rad = [0.0, 0.0, 0.0];
        d_ok.gimbal.commanded_rad = [0.0, 0.0, 0.0];
        d_ok.gimbal.uncertainty_rad = [0.0, COMMAND_ONLY_PITCH_UNCERTAINTY_RAD, 0.0];
        rt.observe_active_episode_rt(&d_ok, now, &ep);
        let out = rt
            .step_episode_with(&mut ep, &d_ok, now, |_, pos, raw| -> Result<(), ()> {
                pos.fill(0.0);
                raw.fill(0.0);
                Ok(())
            })
            .unwrap();
        if s == 6 {
            assert_eq!(out.decision, ReflexStepDecision::Active);
            assert_eq!(ep.settle_streak, 1);
        } else {
            assert_eq!(out.decision, ReflexStepDecision::UprightRecovered);
            assert_eq!(ep.settle_streak, 2);
        }
    }
}
