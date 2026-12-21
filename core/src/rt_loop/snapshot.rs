// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation RT snapshot and `ReadyOff` evaluation for [`RobotKernel`].

use super::{ReflexEntryCondition, RobotKernel};
use crate::preload::RegisteredPolicyKind;
use onboard_hardware_sdk::hal_rt::{
    DeviceState, HAL_CAP_PRESSURE, HAL_CAP_TOUCH, MAX_BODY_JOINTS, SlowSensors,
};
use onboard_robot_control_sdk::{
    BodyElectricalSnapshot, MotionMode, MotionPhase, MotionSnapshot, PlatformPolicyInfo,
    PressureSnapshot, RtTimingSnapshot, TerminationReason, TouchSnapshot,
};

/// Evaluates whether the system satisfies exclusive `ReadyOff`:
/// zero active motion, zero powered support, zero unsettled outputs, HAL safety evidence met,
/// zero unconfirmed axes, and gimbal stop physically confirmed. Zero heap allocations.
pub const fn is_ready_off(
    mode: MotionMode,
    phase: MotionPhase,
    gimbal_active: bool,
    device: &DeviceState,
) -> bool {
    let body_idle = matches!(mode, MotionMode::Standby) && matches!(phase, MotionPhase::Idle);
    let no_powered_support = device.body.torque_on_mask == 0;
    let no_unsettled_output = device.output.unknown_mask == 0;
    let safety_met = !device.safety.estop_latched
        && device.safety.fault_mask == 0
        && !device.safety.has_unconfirmed_axes();
    let gimbal_off = !gimbal_active && device.gimbal.is_stopped() && device.gimbal.stop_confirmed;
    body_idle && no_powered_support && no_unsettled_output && safety_met && gimbal_off
}

/// Fixed-size `Copy` RT snapshot published at the end of every 50 Hz tick (zero heap alloc).
///
/// Stores kernel authority/motion metadata alongside raw HAL [`DeviceState`] and optional
/// [`SlowSensors`]; off-RT `f32 -> f64` IMU conversion and capability-gated slow-sensor
/// projection happen once inside [`build_motion_snapshot_from_rt`].
#[derive(Clone, Copy, Debug)]
pub struct RtConsistentSnapshot {
    pub boot_id: u128,
    pub hal_boot_id: u128,
    pub connection_epoch: u64,
    pub authority_epoch: u64,
    pub generation: u64,
    pub gimbal_generation: u64,
    pub mode: MotionMode,
    pub phase: MotionPhase,
    pub termination_reason: TerminationReason,
    pub reflex_armed: bool,
    pub reflex_active: bool,
    pub reflex_trigger_seq: u64,
    pub active_policy_idx: Option<u32>,
    pub ready_off: bool,
    pub hal_capabilities: u64,
    pub device: DeviceState,
    pub slow: Option<SlowSensors>,
    pub rt_timing: Option<RtTimingSnapshot>,
}

impl Default for RtConsistentSnapshot {
    fn default() -> Self {
        Self {
            boot_id: 0,
            hal_boot_id: 0,
            connection_epoch: 0,
            authority_epoch: 1,
            generation: 1,
            gimbal_generation: 1,
            mode: MotionMode::Standby,
            phase: MotionPhase::Idle,
            termination_reason: TerminationReason::None,
            reflex_armed: false,
            reflex_active: false,
            reflex_trigger_seq: 0,
            active_policy_idx: None,
            ready_off: false,
            hal_capabilities: 0,
            device: DeviceState::fail_closed(),
            slow: None,
            rt_timing: None,
        }
    }
}

/// Converts a fixed-size [`RtConsistentSnapshot`] into a wire [`MotionSnapshot`] off the RT thread.
pub fn build_motion_snapshot_from_rt(
    rt: &RtConsistentSnapshot,
    active_policy_id: Option<&str>,
) -> MotionSnapshot {
    let dev = &rt.device;
    let (imu_projected_gravity, imu_angular_velocity_rad_per_s, imu_orientation_wxyz) =
        if dev.imu.valid {
            let [qx, qy, qz, qw] = dev.imu.orientation_xyzw.map(f64::from);
            let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
            let orientation_wxyz = (norm.is_finite() && norm > 1e-6).then_some([
                qw / norm,
                qx / norm,
                qy / norm,
                qz / norm,
            ]);
            (
                [
                    f64::from(dev.imu.projected_gravity[0]),
                    f64::from(dev.imu.projected_gravity[1]),
                    f64::from(dev.imu.projected_gravity[2]),
                ],
                [
                    f64::from(dev.imu.angular_velocity_rad_per_s[0]),
                    f64::from(dev.imu.angular_velocity_rad_per_s[1]),
                    f64::from(dev.imu.angular_velocity_rad_per_s[2]),
                ],
                orientation_wxyz,
            )
        } else {
            ([0.0; 3], [0.0; 3], None)
        };
    let pressure = rt
        .slow
        .filter(|_| (rt.hal_capabilities & HAL_CAP_PRESSURE) != 0)
        .map(|slow| PressureSnapshot {
            sample_ns: slow.pressure.sample_ns,
            raw_adc: slow.pressure.raw_adc,
            millivolts: slow.pressure.millivolts,
            valid: slow.pressure.valid,
        });
    let touch = rt
        .slow
        .filter(|_| (rt.hal_capabilities & HAL_CAP_TOUCH) != 0)
        .map(|slow| TouchSnapshot {
            sample_ns: slow.touch.sample_ns,
            active_mask: slow.touch.active_mask,
            changed_mask: slow.touch.changed_mask,
            dropped_events: slow.touch.dropped_events,
            resync_seq: slow.touch.resync_seq,
            valid: slow.touch.valid,
        });

    let body_electrical = project_body_electrical(dev);
    let (joint_bus_voltage_mv, joint_temperature_c, joint_current_ma) = if body_electrical.is_some()
    {
        (
            dev.body.bus_voltage_mv.to_vec(),
            dev.body.temperature_c.to_vec(),
            dev.body.phase_current_ma.to_vec(),
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    MotionSnapshot {
        boot_id: rt.boot_id,
        hal_boot_id: rt.hal_boot_id,
        connection_epoch: rt.connection_epoch,
        authority_epoch: rt.authority_epoch,
        generation: rt.generation,
        gimbal_generation: rt.gimbal_generation,
        mode: rt.mode,
        phase: rt.phase,
        termination_reason: rt.termination_reason,
        reflex_armed: rt.reflex_armed,
        reflex_active: rt.reflex_active,
        reflex_trigger_seq: rt.reflex_trigger_seq,
        slot: dev.slot,
        // Preserve original device.body.sample_ns verbatim (never host refresh time).
        sampled_at_ns: dev.body.sample_ns,
        active_policy_id: active_policy_id.map(str::to_owned),
        safety: dev.safety,
        joint_valid_mask: dev.body.valid_mask,
        joint_position_invalid_mask: dev.body.position_invalid_mask,
        joint_torque_on_mask: dev.body.torque_on_mask,
        joint_fault_mask: dev.body.fault_mask,
        joint_position_rad: dev.body.position_rad,
        joint_velocity_rad_per_s: dev.body.velocity_rad_per_s,
        joint_raw_position_word: dev.body.raw_position_word,
        gimbal_position_rad: dev.gimbal.position_rad,
        gimbal_commanded_rad: dev.gimbal.commanded_rad,
        gimbal_uncertainty_rad: dev.gimbal.uncertainty_rad,
        gimbal_run_state: dev.gimbal.run_state,
        gimbal_stop_confirmed: dev.gimbal.stop_confirmed,
        gimbal_sample_ns: dev.gimbal.sample_ns,
        gimbal_valid_mask: dev.gimbal.valid_mask,
        gimbal_fault_code: dev.gimbal.fault_code,
        gimbal_calibrated_mask: dev.gimbal.calibrated_mask,
        imu_valid: dev.imu.valid,
        imu_projected_gravity,
        imu_angular_velocity_rad_per_s,
        imu_orientation_wxyz,
        pressure,
        touch,
        rt_timing: rt.rt_timing,
        body_electrical,
        joint_bus_voltage_mv,
        joint_temperature_c,
        joint_current_ma,
        ready_off: rt.ready_off,
    }
}

fn project_body_electrical(dev: &DeviceState) -> Option<BodyElectricalSnapshot> {
    let mut min_v = u16::MAX;
    let mut max_v = 0u16;
    let mut min_v_idx = 0u8;
    let mut max_t = i16::MIN;
    let mut max_t_idx = 0u8;
    let mut total_c = 0u32;
    let mut peak_c = 0u16;
    let mut peak_c_idx = 0u8;
    let mut has_v = false;
    let mut has_t = false;
    let mut has_c = false;
    for i in 0..MAX_BODY_JOINTS {
        if (dev.body.valid_mask & (1u32 << i)) == 0 {
            continue;
        }
        let v = dev.body.bus_voltage_mv[i];
        if v > 0 {
            has_v = true;
            if v < min_v {
                min_v = v;
                min_v_idx = i as u8;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let t = dev.body.temperature_c[i];
        if t > 0 {
            has_t = true;
            if t > max_t {
                max_t = t;
                max_t_idx = i as u8;
            }
        }
        let cur_abs = dev.body.phase_current_ma[i].unsigned_abs();
        if cur_abs > 0 {
            has_c = true;
            total_c = total_c.saturating_add(u32::from(cur_abs));
            if cur_abs > peak_c {
                peak_c = cur_abs;
                peak_c_idx = i as u8;
            }
        }
    }
    if !has_v && !has_t && !has_c {
        return None;
    }
    Some(BodyElectricalSnapshot {
        min_bus_voltage_mv: if has_v { min_v } else { 0 },
        max_bus_voltage_mv: if has_v { max_v } else { 0 },
        min_voltage_joint_idx: min_v_idx,
        max_motor_temp_c: if has_t { max_t } else { 0 },
        hottest_joint_idx: max_t_idx,
        total_current_ma: total_c,
        peak_current_ma: peak_c,
        peak_current_joint_idx: peak_c_idx,
    })
}

impl RobotKernel {
    /// Builds a wire-level [`MotionSnapshot`] off the RT thread.
    pub fn build_motion_snapshot(&self) -> MotionSnapshot {
        let active_policy_id = self
            .rt
            .snapshot
            .active_policy_idx
            .and_then(|idx| self.policies.get(idx as usize))
            .map(|p| p.policy_id.as_str());
        build_motion_snapshot_from_rt(&self.rt.snapshot, active_policy_id)
    }

    pub(super) fn refresh_snapshot_rt(&mut self) {
        let dev = self.exec.last_device;
        self.rt.snapshot = RtConsistentSnapshot {
            boot_id: self.authority.boot_id(),
            hal_boot_id: self.config.hal_boot_id,
            connection_epoch: self.config.connection_epoch,
            authority_epoch: self.authority.authority_epoch(),
            generation: self.authority.generation(),
            gimbal_generation: self.authority.gimbal().generation,
            mode: self.mode(),
            phase: self.phase(),
            termination_reason: self.exec.termination_reason,
            reflex_armed: self.is_fall_reflex_armed(),
            reflex_active: self.is_fall_reflex_active(),
            reflex_trigger_seq: self.exec.reflex_trigger_seq,
            active_policy_idx: self.active_policy_idx().map(|i| i as u32),
            ready_off: self.ready_off(),
            hal_capabilities: self.config.hal_capabilities,
            device: dev,
            slow: self.exec.last_slow,
            rt_timing: self.rt.timing.snapshot(self.rt.congestion_drops),
        };
    }

    /// Exports off-RT SSOT policy metadata (entry pose, gains, active mask) for `PlatformInfo`.
    pub(super) fn build_platform_policies(&self) -> Vec<PlatformPolicyInfo> {
        self.policies
            .iter()
            .map(|reg| {
                let (
                    entry_joint_positions_rad,
                    entry_projected_gravity,
                    entry_max_joint_error_rad,
                    entry_gravity_error_rad,
                    entry_angular_speed_rad_per_s,
                ) = match &reg.kind {
                    RegisteredPolicyKind::SafetyReflex {
                        stand_hold_targets_rad,
                        entry_gate,
                        ..
                    } => match self
                        .select_reflex_entry_condition(*stand_hold_targets_rad, entry_gate.as_ref())
                    {
                        ReflexEntryCondition::ExplicitGate(gate) => {
                            let mut arr = [0.0f32; MAX_BODY_JOINTS];
                            for (i, &v) in gate
                                .primary_positions()
                                .iter()
                                .enumerate()
                                .take(MAX_BODY_JOINTS)
                            {
                                arr[i] = v as f32;
                            }
                            (
                                Some(arr),
                                Some(gate.primary_gravity()),
                                Some(gate.max_joint_error_rad()),
                                Some(gate.gravity_error_rad()),
                                gate.angular_speed_rad_per_s(),
                            )
                        }
                        ReflexEntryCondition::UprightFallback {
                            stand_hold_targets_rad,
                            arm_gravity_target,
                        } => (
                            Some(stand_hold_targets_rad),
                            arm_gravity_target,
                            None,
                            None,
                            None,
                        ),
                    },
                    RegisteredPolicyKind::ChannelDriven { entry_policy, .. }
                    | RegisteredPolicyKind::TimedProgram { entry_policy, .. } => {
                        if let Some(policy) = entry_policy.as_deref() {
                            let mut arr = [0.0f32; MAX_BODY_JOINTS];
                            for (i, &v) in policy
                                .primary_entry_positions()
                                .iter()
                                .enumerate()
                                .take(MAX_BODY_JOINTS)
                            {
                                arr[i] = v as f32;
                            }
                            (
                                Some(arr),
                                Some(policy.primary_entry_gravity()),
                                Some(policy.entry_max_joint_error_rad()),
                                Some(policy.entry_gravity_error_rad()),
                                policy.entry_angular_speed_rad_per_s(),
                            )
                        } else {
                            (None, None, None, None, None)
                        }
                    }
                };
                PlatformPolicyInfo {
                    policy_id: reg.policy_id.clone(),
                    active_mask: reg.active_mask,
                    default_kp_scale: reg.default_kp_scale,
                    default_kd_scale: reg.default_kd_scale,
                    entry_joint_positions_rad,
                    entry_projected_gravity,
                    entry_max_joint_error_rad,
                    entry_gravity_error_rad,
                    entry_angular_speed_rad_per_s,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_hardware_sdk::hal_rt::{
        DeviceGuardSnapshot, GimbalRunState, PressureSample, TouchSample,
    };

    #[test]
    fn build_motion_snapshot_from_rt_maps_every_field_completely() {
        let mut device = DeviceState::fail_closed();
        device.slot = 1024;
        device.body.sample_ns = 123_456_789;
        device.body.valid_mask = 0x007F_FF01;
        device.body.position_invalid_mask = 0x0000_000E;
        device.body.torque_on_mask = 0x007F_00FF;
        for i in 0..MAX_BODY_JOINTS {
            device.body.position_rad[i] = 0.05 * (i as f32 + 1.0);
            device.body.velocity_rad_per_s[i] = -0.02 * (i as f32 + 1.0);
            device.body.raw_position_word[i] = 1000 + (i as u16) * 17;
        }
        device.safety = DeviceGuardSnapshot {
            valid_until_ns: 9_876_543_210,
            estop_epoch: 4,
            last_estop_trip_id: 99,
            clear_ack_seq: 12,
            clear_reject_code: 0,
            estop_latched: true,
            output_inhibited: true,
            boot_inhibited: false,
            fault_mask: 0x0003,
            unconfirmed_mask: 0x0008,
        };
        device.gimbal.position_rad = [0.11, -0.22, 0.33];
        device.gimbal.commanded_rad = [0.44, -0.55, 0.66];
        device.gimbal.uncertainty_rad = [0.001, 0.002, 0.003];
        device.gimbal.run_state = GimbalRunState::Calibrating;
        device.gimbal.stop_confirmed = false;
        device.gimbal.sample_ns = 123_459_999;
        device.gimbal.valid_mask = 0x05;
        device.gimbal.fault_code = 0x0402;
        device.gimbal.calibrated_mask = 0x03;
        device.imu.valid = true;
        device.imu.projected_gravity = [0.1, -0.2, -0.97];
        device.imu.angular_velocity_rad_per_s = [0.04, -0.05, 0.06];
        device.imu.orientation_xyzw = [
            0.0,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ];

        let slow = SlowSensors {
            pressure: PressureSample {
                sample_ns: 123_450_000,
                raw_adc: 512,
                millivolts: 225.0,
                valid: true,
            },
            touch: TouchSample {
                sample_ns: 123_451_000,
                active_mask: 0x0000_0005,
                changed_mask: 0x0000_0001,
                dropped_events: 0,
                resync_seq: 2,
                valid: true,
            },
            ..SlowSensors::default()
        };
        let rt = RtConsistentSnapshot {
            boot_id: 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF01,
            hal_boot_id: 0xDEAD_BEEF_CAFE_0001,
            connection_epoch: 77,
            authority_epoch: 9,
            generation: 13,
            gimbal_generation: 5,
            mode: MotionMode::Policy,
            phase: MotionPhase::Stopping,
            termination_reason: TerminationReason::Stopped,
            reflex_armed: true,
            reflex_active: true,
            reflex_trigger_seq: 3,
            active_policy_idx: Some(1),
            ready_off: true,
            hal_capabilities: HAL_CAP_PRESSURE | HAL_CAP_TOUCH,
            device,
            slow: Some(slow),
            rt_timing: None,
        };
        let policy_ids = ["bipedal_walk", "quadrupedal_walk"];
        let resolve = |snap: &RtConsistentSnapshot| {
            snap.active_policy_idx
                .and_then(|idx| policy_ids.get(idx as usize).copied())
        };
        let wire = build_motion_snapshot_from_rt(&rt, resolve(&rt));

        let MotionSnapshot {
            boot_id: w_boot_id,
            hal_boot_id: w_hal_boot_id,
            connection_epoch: w_connection_epoch,
            authority_epoch: w_authority_epoch,
            generation: w_generation,
            gimbal_generation: w_gimbal_generation,
            mode: w_mode,
            phase: w_phase,
            termination_reason: w_termination_reason,
            reflex_armed: w_reflex_armed,
            reflex_active: w_reflex_active,
            reflex_trigger_seq: w_reflex_trigger_seq,
            slot: w_slot,
            sampled_at_ns: w_sampled_at_ns,
            active_policy_id: w_active_policy_id,
            safety: w_safety,
            joint_valid_mask: w_joint_valid_mask,
            joint_position_invalid_mask: w_joint_position_invalid_mask,
            joint_torque_on_mask: w_joint_torque_on_mask,
            joint_fault_mask: w_joint_fault_mask,
            joint_position_rad: w_joint_position_rad,
            joint_velocity_rad_per_s: w_joint_velocity_rad_per_s,
            joint_raw_position_word: w_joint_raw_position_word,
            gimbal_position_rad: w_gimbal_position_rad,
            gimbal_commanded_rad: w_gimbal_commanded_rad,
            gimbal_uncertainty_rad: w_gimbal_uncertainty_rad,
            gimbal_run_state: w_gimbal_run_state,
            gimbal_stop_confirmed: w_gimbal_stop_confirmed,
            gimbal_sample_ns: w_gimbal_sample_ns,
            gimbal_valid_mask: w_gimbal_valid_mask,
            gimbal_fault_code: w_gimbal_fault_code,
            gimbal_calibrated_mask: w_gimbal_calibrated_mask,
            imu_valid: w_imu_valid,
            imu_projected_gravity: w_imu_projected_gravity,
            imu_angular_velocity_rad_per_s: w_imu_angular_velocity_rad_per_s,
            imu_orientation_wxyz: w_imu_orientation_wxyz,
            pressure: w_pressure,
            touch: w_touch,
            rt_timing: w_rt_timing,
            body_electrical: w_body_electrical,
            joint_bus_voltage_mv: w_joint_bus_voltage_mv,
            joint_temperature_c: w_joint_temperature_c,
            joint_current_ma: w_joint_current_ma,
            ready_off: w_ready_off,
        } = wire;
        assert!(w_joint_bus_voltage_mv.is_empty());
        assert!(w_joint_temperature_c.is_empty());
        assert!(w_joint_current_ma.is_empty());

        assert_eq!(w_boot_id, rt.boot_id);
        assert_eq!(w_hal_boot_id, rt.hal_boot_id);
        assert_eq!(w_connection_epoch, rt.connection_epoch);
        assert_eq!(w_authority_epoch, rt.authority_epoch);
        assert_eq!(w_generation, rt.generation);
        assert_eq!(w_gimbal_generation, rt.gimbal_generation);
        assert_eq!(w_mode, rt.mode);
        assert_eq!(w_phase, rt.phase);
        assert_eq!(w_termination_reason, rt.termination_reason);
        assert_eq!(w_reflex_armed, rt.reflex_armed);
        assert_eq!(w_reflex_active, rt.reflex_active);
        assert_eq!(w_reflex_trigger_seq, rt.reflex_trigger_seq);
        assert_eq!(w_slot, device.slot);
        assert_eq!(w_sampled_at_ns, device.body.sample_ns);
        assert_eq!(w_active_policy_id.as_deref(), Some("quadrupedal_walk"));
        assert_eq!(w_safety, device.safety);
        assert_eq!(w_joint_valid_mask, device.body.valid_mask);
        assert_eq!(
            w_joint_position_invalid_mask,
            device.body.position_invalid_mask
        );
        assert_eq!(w_joint_torque_on_mask, device.body.torque_on_mask);
        assert_eq!(w_joint_fault_mask, device.body.fault_mask);
        assert_eq!(w_joint_position_rad, device.body.position_rad);
        assert_eq!(w_joint_velocity_rad_per_s, device.body.velocity_rad_per_s);
        assert_eq!(w_joint_raw_position_word, device.body.raw_position_word);
        assert_eq!(w_gimbal_position_rad, device.gimbal.position_rad);
        assert_eq!(w_gimbal_commanded_rad, device.gimbal.commanded_rad);
        assert_eq!(w_gimbal_uncertainty_rad, device.gimbal.uncertainty_rad);
        assert_eq!(w_gimbal_run_state, device.gimbal.run_state);
        assert_eq!(w_gimbal_stop_confirmed, device.gimbal.stop_confirmed);
        assert_eq!(w_gimbal_sample_ns, device.gimbal.sample_ns);
        assert_eq!(w_gimbal_valid_mask, device.gimbal.valid_mask);
        assert_eq!(w_gimbal_fault_code, device.gimbal.fault_code);
        assert_eq!(w_gimbal_calibrated_mask, device.gimbal.calibrated_mask);
        assert_eq!(w_imu_valid, device.imu.valid);
        assert_eq!(
            w_imu_projected_gravity,
            device.imu.projected_gravity.map(f64::from)
        );
        assert_eq!(
            w_imu_angular_velocity_rad_per_s,
            device.imu.angular_velocity_rad_per_s.map(f64::from)
        );
        let q = w_imu_orientation_wxyz.expect("valid unit quaternion projected");
        assert!((q[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!(q[1].abs() < 1e-6);
        assert!(q[2].abs() < 1e-6);
        assert!((q[3] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert_eq!(
            w_pressure,
            Some(PressureSnapshot {
                sample_ns: slow.pressure.sample_ns,
                raw_adc: slow.pressure.raw_adc,
                millivolts: slow.pressure.millivolts,
                valid: slow.pressure.valid,
            })
        );
        assert_eq!(
            w_touch,
            Some(TouchSnapshot {
                sample_ns: slow.touch.sample_ns,
                active_mask: slow.touch.active_mask,
                changed_mask: slow.touch.changed_mask,
                dropped_events: slow.touch.dropped_events,
                resync_seq: slow.touch.resync_seq,
                valid: slow.touch.valid,
            })
        );
        assert_eq!(w_rt_timing, rt.rt_timing);
        assert_eq!(w_body_electrical, None);
        assert_eq!(w_ready_off, rt.ready_off);

        // Capability gating and invalid IMU zeroing are applied off-RT.
        let mut gated = rt;
        gated.hal_capabilities = 0;
        gated.device.imu.valid = false;
        let gated_wire = build_motion_snapshot_from_rt(&gated, None);
        assert_eq!(gated_wire.imu_projected_gravity, [0.0; 3]);
        assert_eq!(gated_wire.imu_angular_velocity_rad_per_s, [0.0; 3]);
        assert!(gated_wire.imu_orientation_wxyz.is_none());
        assert!(gated_wire.pressure.is_none());
        assert!(gated_wire.touch.is_none());

        let mut zero_q = rt;
        zero_q.device.imu.orientation_xyzw = [0.0; 4];
        assert!(
            build_motion_snapshot_from_rt(&zero_q, None)
                .imu_orientation_wxyz
                .is_none()
        );
    }
}
