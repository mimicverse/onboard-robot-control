// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Immutable validated configuration, slot identity, and step outcome types for
//! [`super::reflex_runtime::FallReflexRuntime`].

use super::{
    reflex::ReflexPolicy,
    reflex_spec::{BoundReflexAxes, BoundReflexAxis, ReflexAxisTarget, ReflexLayout, ReflexSpec},
};
use crate::contract::{MAX_MAILBOX_ACTION_WORDS, MAX_MAILBOX_SNAPSHOT_WORDS, invalid};
use onboard_hardware_sdk::hal_rt::{
    DeviceState, MAX_BODY_JOINTS, MAX_GIMBAL_AXES, VALID_GIMBAL_AXIS_MASK,
};
use onboard_robot_control_sdk::gimbal_axis_known_angle_rad;
use std::io;

/// Minimum finite-difference interval (100 us) preventing singular derivative spikes.
const MIN_DIFF_DT_NS: u64 = 100_000;
/// Maximum gimbal velocity finite-difference span as a multiple of `sample_valid_ns`.
const GIMBAL_VEL_DIFF_VALID_MULT: u64 = 5;
/// Maximum IMU tilt-rate finite-difference span as a multiple of `sample_valid_ns`.
const TILT_RATE_DIFF_VALID_MULT: u64 = 6;
/// Hard safety ceiling on any finite-difference differentiation window (500 ms).
const MAX_DIFF_WINDOW_CEILING_NS: u64 = 500_000_000;

/// Unified catalog slot identifier assigned once off-RT and shared across RT descriptors,
/// off-RT prep tables, warmed inference worker slots, and safety-reflex initialization.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PolicySlotId(pub u32);

impl PolicySlotId {
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// One-shot preloaded safety-reflex initialization payload consumed once to construct
/// [`super::reflex_runtime::FallReflexRuntime`].
#[derive(Clone, Debug)]
pub struct PreloadedSafetyReflex {
    pub slot_id: PolicySlotId,
    pub spec: ReflexSpec,
    pub layout: ReflexLayout,
    pub bound_axes: BoundReflexAxes,
    pub active_mask: u32,
    pub present_gimbal_mask: u8,
    pub kp_scale: f32,
    pub kd_scale: f32,
}

impl PreloadedSafetyReflex {
    /// Convenience constructor deriving `layout` and `bound_axes` directly from a loaded
    /// [`ReflexPolicy`] with `slot_id = PolicySlotId(0)` (for direct single-threaded callers).
    pub fn from_policy(
        policy: &ReflexPolicy,
        spec: ReflexSpec,
        active_mask: u32,
        present_gimbal_mask: u8,
        kp_scale: f32,
        kd_scale: f32,
    ) -> Self {
        Self {
            slot_id: PolicySlotId(0),
            spec,
            layout: policy.layout(),
            bound_axes: policy.bound_axes().clone(),
            active_mask,
            present_gimbal_mask,
            kp_scale,
            kd_scale,
        }
    }
}

/// Complete, verified gimbal target frame synthesized by
/// [`super::reflex_runtime::FallReflexRuntime`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflexGimbalOverride {
    pub target_rad: [f32; MAX_GIMBAL_AXES],
    pub reflex_mask: u8,
    pub present_mask: u8,
}

/// Episode decision returned by each active 50 Hz safety-reflex step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReflexStepDecision {
    Active,
    UprightRecovered,
    CompletedRelease,
}

/// Output of one active 50 Hz reflex inference step (zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflexStepOutcome {
    pub body_mask: u32,
    pub body_targets_rad: [f32; MAX_BODY_JOINTS],
    pub kp_scale: f32,
    pub kd_scale: f32,
    pub gimbal_override: Option<ReflexGimbalOverride>,
    pub decision: ReflexStepDecision,
}

/// Immutable validated safety-reflex configuration derived once from [`PreloadedSafetyReflex`].
#[derive(Clone, Debug)]
pub struct ReflexConfig {
    pub(super) slot_id: PolicySlotId,
    pub(super) layout: ReflexLayout,
    pub(super) axes: BoundReflexAxes,
    pub(super) body_mask: u32,
    pub(super) gimbal_mask: u8,
    pub(super) present_gimbal_mask: u8,
    pub(super) kp_scale: f32,
    pub(super) kd_scale: f32,
    pub(super) sample_valid_ns: u64,
    pub(super) diff_min_dt_ns: u64,
    pub(super) gimbal_vel_max_dt_ns: u64,
    pub(super) tilt_rate_max_dt_ns: u64,
    pub(super) max_slots: u32,
    pub(super) arm_gravity_target: [f64; 3],
    pub(super) arm_gravity: [f32; 3],
    pub(super) arm_max_tilt_rad: f32,
    pub(super) arm_max_gyro_rad_s: f32,
    pub(super) arm_stable_ticks: u32,
    pub(super) trig_hard_tilt_rad: f32,
    pub(super) trig_min_tilt_rad: f32,
    pub(super) trig_lead_s: f32,
    pub(super) trig_pred_tilt_rad: f32,
    pub(super) trig_confirm_ticks: u32,
    pub(super) settle_start_slot: u32,
    pub(super) settle_end_slot: u32,
    pub(super) settle_consecutive_ticks: u32,
    pub(super) settle_max_tilt_rad: f32,
    pub(super) settle_max_gyro_rad_s: f32,
    pub(super) settle_max_joint_err_rad: f32,
}

impl ReflexConfig {
    /// Validates and builds immutable [`ReflexConfig`] from [`PreloadedSafetyReflex`] off-RT.
    pub fn from_preloaded(preloaded: PreloadedSafetyReflex) -> io::Result<Self> {
        let total_words = preloaded.layout.history_len * preloaded.layout.frame_dim;
        if total_words == 0 || total_words > MAX_MAILBOX_SNAPSHOT_WORDS {
            return Err(invalid(
                "safety reflex history buffer exceeds fixed RT mailbox capacity",
            ));
        }
        if preloaded.bound_axes.len() != preloaded.layout.axis_count
            || preloaded.layout.axis_count > MAX_MAILBOX_ACTION_WORDS
            || preloaded.layout.frame_layout.axis_count != preloaded.layout.axis_count
            || preloaded.layout.frame_layout.frame_dim != preloaded.layout.frame_dim
            || preloaded
                .layout
                .frame_layout
                .remaining_slot_offset
                .is_some()
                != preloaded.layout.has_remaining_slot
        {
            return Err(invalid(
                "safety reflex axis count or frame_layout inconsistent with ReflexLayout",
            ));
        }
        let model_body_mask = preloaded.bound_axes.body_mask_u32();
        let gimbal_mask = preloaded.bound_axes.gimbal_mask();
        if model_body_mask == 0 {
            return Err(invalid("safety reflex must bind at least one body joint"));
        }
        if preloaded.active_mask == 0 || (preloaded.active_mask & !model_body_mask) != 0 {
            return Err(invalid(
                "safety reflex active_mask must be non-empty subset of bound body joints",
            ));
        }
        for axis in preloaded.bound_axes.as_slice() {
            if let ReflexAxisTarget::Body(bi) = axis.target
                && ((preloaded.active_mask >> bi) & 1) != 0
            {
                let Some(ref_q) = axis.stand_ref_rad else {
                    return Err(invalid(
                        "safety reflex active body joint missing explicit stand_ref_rad",
                    ));
                };
                if !ref_q.is_finite() || ref_q < axis.target_lo || ref_q > axis.target_hi {
                    return Err(invalid(
                        "safety reflex active body joint stand_ref_rad outside validated limits",
                    ));
                }
            }
        }
        if !preloaded.kp_scale.is_finite()
            || preloaded.kp_scale < 0.0
            || !preloaded.kd_scale.is_finite()
            || preloaded.kd_scale < 0.0
        {
            return Err(invalid(
                "safety reflex kp_scale and kd_scale must be finite and non-negative",
            ));
        }
        let s = &preloaded.spec;
        let present_gimbal_mask =
            (preloaded.present_gimbal_mask | gimbal_mask) & VALID_GIMBAL_AXIS_MASK;
        let diff_min_dt_ns = MIN_DIFF_DT_NS.min(preloaded.layout.period_ns.max(1));
        let gimbal_vel_max_dt_ns = s
            .timing
            .sample_valid_ns
            .saturating_mul(GIMBAL_VEL_DIFF_VALID_MULT)
            .max(preloaded.layout.period_ns)
            .min(MAX_DIFF_WINDOW_CEILING_NS);
        let tilt_rate_max_dt_ns = s
            .timing
            .sample_valid_ns
            .saturating_mul(TILT_RATE_DIFF_VALID_MULT)
            .max(preloaded.layout.period_ns)
            .min(MAX_DIFF_WINDOW_CEILING_NS);
        let g = s.arming.gravity_target;
        let g_norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-9);
        Ok(Self {
            slot_id: preloaded.slot_id,
            layout: preloaded.layout,
            axes: preloaded.bound_axes,
            body_mask: preloaded.active_mask,
            gimbal_mask,
            present_gimbal_mask,
            kp_scale: preloaded.kp_scale,
            kd_scale: preloaded.kd_scale,
            sample_valid_ns: s.timing.sample_valid_ns,
            diff_min_dt_ns,
            gimbal_vel_max_dt_ns,
            tilt_rate_max_dt_ns,
            max_slots: s.timing.max_slots,
            arm_gravity_target: g,
            arm_gravity: [
                (g[0] / g_norm) as f32,
                (g[1] / g_norm) as f32,
                (g[2] / g_norm) as f32,
            ],
            arm_max_tilt_rad: s.arming.max_tilt_rad as f32,
            arm_max_gyro_rad_s: s.arming.max_gyro_rad_s as f32,
            arm_stable_ticks: s.arming.stable_ticks,
            trig_hard_tilt_rad: s.trigger.hard_tilt_rad as f32,
            trig_min_tilt_rad: s.trigger.min_tilt_rad as f32,
            trig_lead_s: s.trigger.lead_s as f32,
            trig_pred_tilt_rad: s.trigger.pred_tilt_rad as f32,
            trig_confirm_ticks: s.trigger.confirm_ticks,
            settle_start_slot: s.settle.window_start_slot,
            settle_end_slot: s.settle.window_end_slot,
            settle_consecutive_ticks: s.settle.consecutive_ticks,
            settle_max_tilt_rad: s.settle.max_tilt_rad as f32,
            settle_max_gyro_rad_s: s.settle.max_gyro_rad_s as f32,
            settle_max_joint_err_rad: s.settle.max_joint_err_rad as f32,
        })
    }

    pub const fn slot_id(&self) -> PolicySlotId {
        self.slot_id
    }

    pub const fn layout(&self) -> ReflexLayout {
        self.layout
    }

    pub fn bound_axes(&self) -> &BoundReflexAxes {
        &self.axes
    }

    pub fn axes(&self) -> &[BoundReflexAxis] {
        self.axes.as_slice()
    }

    pub const fn body_mask(&self) -> u32 {
        self.body_mask
    }

    pub const fn gimbal_mask(&self) -> u8 {
        self.gimbal_mask
    }

    pub const fn present_gimbal_mask(&self) -> u8 {
        self.present_gimbal_mask
    }

    pub const fn kp_scale(&self) -> f32 {
        self.kp_scale
    }

    pub const fn kd_scale(&self) -> f32 {
        self.kd_scale
    }

    pub const fn sample_valid_ns(&self) -> u64 {
        self.sample_valid_ns
    }

    pub const fn max_slots(&self) -> u32 {
        self.max_slots
    }

    pub const fn arm_gravity_target(&self) -> [f64; 3] {
        self.arm_gravity_target
    }

    pub const fn history_words(&self) -> usize {
        self.layout.history_len * self.layout.frame_dim
    }

    pub fn fresh_imu_age_ns(&self, device: &DeviceState, now_ns: u64) -> Option<u64> {
        if !device.imu.valid {
            return None;
        }
        let sample_ns = device.imu.sample_end_ns;
        if sample_ns == 0 || device.imu.sample_start_ns > sample_ns || sample_ns > now_ns {
            return None;
        }
        let age_ns = now_ns - sample_ns;
        (age_ns <= self.sample_valid_ns).then_some(age_ns)
    }

    pub fn is_imu_fresh_rt(&self, device: &DeviceState, now_ns: u64) -> bool {
        self.fresh_imu_age_ns(device, now_ns).is_some()
    }

    /// Returns `true` iff IMU observations are valid, fresh, and have finite non-zero gravity and
    /// finite angular velocity (exact SSOT shared with `try_trigger_episode_rt`).
    pub fn has_usable_imu_rt(&self, device: &DeviceState, now_ns: u64) -> bool {
        self.compute_tilt_and_gyro_rate(device, now_ns).is_some()
    }

    /// Computes tilt angle (`rad`), gyro norm (`rad/s`), and exact instantaneous kinematic
    /// tilt-rate `d(tilt)/dt = (w . (g_hat x g0)) / ||g_hat x g0||` directly from body-frame
    /// angular velocity and projected gravity (zero finite-difference lag).
    ///
    /// Returns `None` for the gyro tilt-rate when angular velocity is identically zero (e.g.
    /// synthetic gravity-only fixtures) or near the `sin(tilt) == 0` pole so callers fall back
    /// to timestamped finite differences cleanly.
    pub(super) fn compute_tilt_and_gyro_rate(
        &self,
        device: &DeviceState,
        now_ns: u64,
    ) -> Option<(f32, f32, Option<f32>)> {
        let _ = self.fresh_imu_age_ns(device, now_ns)?;
        let g = device.imu.projected_gravity;
        let w = device.imu.angular_velocity_rad_per_s;
        let g_norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        if !g_norm.is_finite() || g_norm < 1e-6 || !w.iter().all(|v| v.is_finite()) {
            return None;
        }
        let gx = g[0] / g_norm;
        let gy = g[1] / g_norm;
        let gz = g[2] / g_norm;
        let [g0x, g0y, g0z] = self.arm_gravity;
        let dot = gx * g0x + gy * g0y + gz * g0z;
        let tilt = dot.clamp(-1.0, 1.0).acos();
        let gyro_norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        let cx = gy * g0z - gz * g0y;
        let cy = gz * g0x - gx * g0z;
        let cz = gx * g0y - gy * g0x;
        let sin_tilt = (cx * cx + cy * cy + cz * cz).sqrt();
        let gyro_tilt_rate = (gyro_norm >= 1e-6 && sin_tilt >= 1e-3)
            .then(|| (w[0] * cx + w[1] * cy + w[2] * cz) / sin_tilt);
        Some((tilt, gyro_norm, gyro_tilt_rate))
    }

    pub(super) fn compute_tilt_and_gyro(
        &self,
        device: &DeviceState,
        now_ns: u64,
    ) -> Option<(f32, f32)> {
        self.compute_tilt_and_gyro_rate(device, now_ns)
            .map(|(tilt, gyro_norm, _)| (tilt, gyro_norm))
    }

    /// Returns `true` when the robot is upright within the declarative arming envelope with fresh
    /// IMU observations (fallback when no explicit `EntryGate` is attached).
    pub fn check_upright_entry_rt(&self, device: &DeviceState, now_ns: u64) -> bool {
        let Some((tilt, gyro_norm)) = self.compute_tilt_and_gyro(device, now_ns) else {
            return false;
        };
        tilt <= self.arm_max_tilt_rad && gyro_norm <= self.arm_max_gyro_rad_s
    }

    pub(super) fn elapsed_slots(
        &self,
        start_slot: u64,
        start_ns: u64,
        device_slot: u64,
        now_ns: u64,
    ) -> u32 {
        let by_slot = device_slot.saturating_sub(start_slot);
        let by_clock = now_ns.saturating_sub(start_ns) / self.layout.period_ns.max(1);
        by_slot.max(by_clock).min(u64::from(u32::MAX)) as u32
    }

    pub(super) fn upright_settled_now(&self, device: &DeviceState, now_ns: u64) -> bool {
        let Some((tilt, gyro_norm)) = self.compute_tilt_and_gyro(device, now_ns) else {
            return false;
        };
        if tilt > self.settle_max_tilt_rad || gyro_norm > self.settle_max_gyro_rad_s {
            return false;
        }
        let body_fresh = device.body.sample_ns > 0
            && device.body.sample_ns <= now_ns
            && now_ns - device.body.sample_ns <= self.sample_valid_ns;
        let gimbal_fresh = device.gimbal.sample_ns > 0
            && device.gimbal.sample_ns <= now_ns
            && now_ns - device.gimbal.sample_ns <= self.sample_valid_ns;
        for axis in self.axes.as_slice() {
            match axis.target {
                ReflexAxisTarget::Body(bi) => {
                    if ((self.body_mask >> bi) & 1) == 0 {
                        continue;
                    }
                    let Some(ref_q) = axis.stand_ref_rad else {
                        continue;
                    };
                    if !body_fresh
                        || ((device.body.valid_mask >> bi) & 1) == 0
                        || ((device.body.position_invalid_mask >> bi) & 1) != 0
                    {
                        return false;
                    }
                    let measured = device.body.position_rad[bi];
                    if !measured.is_finite()
                        || (measured - ref_q).abs() > self.settle_max_joint_err_rad
                    {
                        return false;
                    }
                }
                ReflexAxisTarget::Gimbal(gi) => {
                    if axis.vel_unmeasured {
                        if let Some(ref_q) = axis.stand_ref_rad
                            && gimbal_fresh
                            && ((device.gimbal.valid_mask >> gi) & 1) != 0
                        {
                            let measured = device.gimbal.position_rad[gi];
                            if !measured.is_finite()
                                || (measured - ref_q).abs() > self.settle_max_joint_err_rad
                            {
                                return false;
                            }
                        }
                        continue;
                    }
                    if !gimbal_fresh || ((device.gimbal.valid_mask >> gi) & 1) == 0 {
                        return false;
                    }
                    let measured = device.gimbal.position_rad[gi];
                    if !measured.is_finite() {
                        return false;
                    }
                    if let Some(ref_q) = axis.stand_ref_rad
                        && (measured - ref_q).abs() > self.settle_max_joint_err_rad
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn build_gimbal_override_rt(
        &self,
        device: &DeviceState,
        now_ns: u64,
        mut gimbal_targets_rad: [f32; MAX_GIMBAL_AXES],
        held_gimbal_targets_rad: &mut [f32; MAX_GIMBAL_AXES],
        held_gimbal_mask: &mut u8,
    ) -> Option<ReflexGimbalOverride> {
        if self.gimbal_mask == 0 {
            return None;
        }
        let present_mask =
            (self.present_gimbal_mask | device.gimbal.calibrated_mask | device.gimbal.valid_mask)
                & VALID_GIMBAL_AXIS_MASK;
        let uncontrolled_mask = present_mask & !self.gimbal_mask;
        let gimbal_fresh = device.gimbal.sample_ns > 0
            && device.gimbal.sample_ns <= now_ns
            && now_ns - device.gimbal.sample_ns <= self.sample_valid_ns;
        for (gi, slot_target) in gimbal_targets_rad.iter_mut().enumerate() {
            if ((uncontrolled_mask >> gi) & 1) == 0 {
                continue;
            }
            if !gimbal_fresh {
                return None;
            }
            let known_angle = gimbal_axis_known_angle_rad(&device.gimbal, gi)?;
            if ((*held_gimbal_mask >> gi) & 1) == 0 {
                held_gimbal_targets_rad[gi] = known_angle;
                *held_gimbal_mask |= 1u8 << gi;
            }
            *slot_target = held_gimbal_targets_rad[gi];
        }
        Some(ReflexGimbalOverride {
            target_rad: gimbal_targets_rad,
            reflex_mask: self.gimbal_mask,
            present_mask,
        })
    }
}
