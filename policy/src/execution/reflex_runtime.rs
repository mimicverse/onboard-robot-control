// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation 50 Hz opt-in safety-reflex runtime (`FallReflexRuntime`).
//!
//! Layer-2 (`execution`) state machine decoupled from [`crate::worker::InferenceWorker`]:
//! - Strictly pre-allocated once at startup (`(0, 0, 0)` heap allocations during stepping).
//! - Composed from three algebraic parts:
//!   - [`ReflexConfig`]: immutable validated layout, bound axes, masks, gains, and thresholds.
//!   - [`ReflexObservationBuffer`]: causal history ring, pending body command readback ring,
//!     finite-difference caches, and pre-allocated evaluator output scratch.
//!   - [`ProtectingEpisode`]: single authoritative external-ownership protection episode token
//!     embeddable directly inside the caller's executor (e.g. `BodyExecutor::Protecting` or a
//!     simulation companion state machine), eliminating split-brain state synchronization.
//!   - [`ReflexLifecycle`]: explicit 2-state pre-trigger arming enum (`Disarmed`, `Armed`).
//! - Single external-ownership episode API (`try_trigger_episode_rt`, `observe_active_episode_rt`,
//!   `step_episode_with`, and `step_episode_direct`).

pub use super::reflex_config::{
    PolicySlotId, PreloadedSafetyReflex, ReflexConfig, ReflexGimbalOverride, ReflexStepDecision,
    ReflexStepOutcome,
};
use super::{engine::EvaluationFailureKind, reflex::ReflexPolicy, reflex_spec::ReflexAxisTarget};
use crate::contract::{MAX_MAILBOX_ACTION_WORDS, MAX_MAILBOX_SNAPSHOT_WORDS, invalid};
use onboard_hardware_sdk::hal_rt::{DeviceState, MAX_BODY_JOINTS, MAX_GIMBAL_AXES};
use onboard_robot_control_sdk::gimbal_axis_is_command_only;
use std::io;

/// Fixed-size history ring of recently transmitted body actuation frames correlated against
/// HAL `OutputEvidence` readback (`slot`, `output_generation`, `verified_mask`) so `adopted_target`
/// is NEVER fabricated from socket `send_frame()` success.
const PENDING_BODY_CMD_RING: usize = 8;
const NS_PER_SEC_F32: f32 = 1e9;

#[derive(Clone, Copy, Debug, Default)]
struct SentBodyCommand {
    slot: u64,
    generation: u64,
    active_mask: u32,
    target_rad: [f32; MAX_BODY_JOINTS],
}

#[derive(Clone, Copy, Debug)]
struct PrevTiltSample {
    tilt_rad: f32,
    sample_ns: u64,
}

#[derive(Clone, Copy, Debug)]
struct PrevGimbalSample {
    position_rad: [f32; MAX_GIMBAL_AXES],
    valid_mask: u8,
    sample_ns: u64,
}

/// Authoritative active fall-reflex protection episode state token.
///
/// Owned exclusively by the caller's executor (e.g. `BodyExecutor::Protecting` in `robot-core`
/// or a companion state machine in `sim-engine`), eliminating split-brain state synchronization
/// between outer executors and [`FallReflexRuntime`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProtectingEpisode {
    pub start_slot: u64,
    pub start_ns: u64,
    pub settle_streak: u32,
    pub held_gimbal_targets_rad: [f32; MAX_GIMBAL_AXES],
    pub held_gimbal_mask: u8,
}

impl ProtectingEpisode {
    pub const fn new(start_slot: u64, start_ns: u64) -> Self {
        Self {
            start_slot,
            start_ns,
            settle_streak: 0,
            held_gimbal_targets_rad: [0.0; MAX_GIMBAL_AXES],
            held_gimbal_mask: 0,
        }
    }
}

/// Pre-allocated causal history ring, transmitted body-command readback ring, finite-difference
/// caches, and RT inference scratch buffers owned by [`FallReflexRuntime`].
#[derive(Clone, Debug)]
pub struct ReflexObservationBuffer {
    history_ring: Box<[f64]>,
    out_positions: [f64; MAX_MAILBOX_ACTION_WORDS],
    out_raw: [f64; MAX_MAILBOX_ACTION_WORDS],
    prev_tilt: Option<PrevTiltSample>,
    prev_gimbal: Option<PrevGimbalSample>,
    pending_body_cmds: [SentBodyCommand; PENDING_BODY_CMD_RING],
    pending_body_next: usize,
    pending_body_count: usize,
}

impl ReflexObservationBuffer {
    /// Allocates the fixed causal history buffer once off-RT.
    pub fn new(total_history_words: usize) -> io::Result<Self> {
        if total_history_words == 0 || total_history_words > MAX_MAILBOX_SNAPSHOT_WORDS {
            return Err(invalid(
                "safety reflex history buffer exceeds fixed RT mailbox capacity",
            ));
        }
        Ok(Self {
            history_ring: vec![0.0f64; total_history_words].into_boxed_slice(),
            out_positions: [0.0; MAX_MAILBOX_ACTION_WORDS],
            out_raw: [0.0; MAX_MAILBOX_ACTION_WORDS],
            prev_tilt: None,
            prev_gimbal: None,
            pending_body_cmds: [SentBodyCommand::default(); PENDING_BODY_CMD_RING],
            pending_body_next: 0,
            pending_body_count: 0,
        })
    }

    pub fn history_slice(&self) -> &[f64] {
        &self.history_ring
    }

    pub fn clear_tilt_cache_rt(&mut self) {
        self.prev_tilt = None;
    }

    pub fn reset_rt(&mut self) {
        self.clear_tilt_cache_rt();
        self.prev_gimbal = None;
        self.pending_body_next = 0;
        self.pending_body_count = 0;
        self.history_ring.fill(0.0);
    }

    /// Records a transmitted body actuation command into the fixed stack ring so future ticks can
    /// correlate it against HAL `OutputEvidence` readback (`slot`, `output_generation`,
    /// `verified_mask`) before marking `adopted_target` valid.
    pub fn record_sent_body_rt(
        &mut self,
        slot: u64,
        generation: u64,
        active_mask: u32,
        targets: &[f32; MAX_BODY_JOINTS],
    ) {
        self.pending_body_cmds[self.pending_body_next] = SentBodyCommand {
            slot,
            generation,
            active_mask,
            target_rad: *targets,
        };
        self.pending_body_next = (self.pending_body_next + 1) % PENDING_BODY_CMD_RING;
        if self.pending_body_count < PENDING_BODY_CMD_RING {
            self.pending_body_count += 1;
        }
    }

    fn find_verified_body_cmd(&self, device: &DeviceState) -> Option<&SentBodyCommand> {
        if !device.safety.allows_energization()
            || device.output.output_generation == 0
            || device.output.verified_mask == 0
        {
            return None;
        }
        // Scan newest-first across the fixed ring for an exact (slot, output_generation) match.
        for step in 0..self.pending_body_count {
            let idx =
                (self.pending_body_next + PENDING_BODY_CMD_RING - 1 - step) % PENDING_BODY_CMD_RING;
            let cmd = &self.pending_body_cmds[idx];
            if cmd.slot == device.output.slot && cmd.generation == device.output.output_generation {
                return (cmd.active_mask != 0).then_some(cmd);
            }
        }
        None
    }

    fn update_tilt_rate_rt(&mut self, config: &ReflexConfig, tilt: f32, sample_ns: u64) -> f32 {
        let tilt_rate = if let Some(prev) = self.prev_tilt
            && sample_ns > prev.sample_ns
        {
            let dt_ns = sample_ns - prev.sample_ns;
            if dt_ns >= config.diff_min_dt_ns && dt_ns <= config.tilt_rate_max_dt_ns {
                (tilt - prev.tilt_rad) / (dt_ns as f32 / NS_PER_SEC_F32)
            } else {
                0.0
            }
        } else {
            0.0
        };
        self.prev_tilt = Some(PrevTiltSample {
            tilt_rad: tilt,
            sample_ns,
        });
        tilt_rate
    }

    fn append_frame_rt(
        &mut self,
        config: &ReflexConfig,
        active_episode: Option<&ProtectingEpisode>,
        device: &DeviceState,
        now_ns: u64,
    ) {
        let h_len = config.layout.history_len;
        let f_dim = config.layout.frame_dim;
        let (imu_ok, imu_age) = match config.fresh_imu_age_ns(device, now_ns) {
            Some(age) => (true, age),
            None => (false, u64::MAX),
        };
        let verified_body_cmd = self.find_verified_body_cmd(device).copied();
        let verified_body_mask = verified_body_cmd.map_or(0, |cmd| {
            cmd.active_mask & device.output.verified_mask & !device.output.unknown_mask
        });

        if h_len > 1 {
            self.history_ring.copy_within(f_dim..h_len * f_dim, 0);
        }
        let tail = &mut self.history_ring[(h_len - 1) * f_dim..h_len * f_dim];
        tail.fill(0.0);

        let fl = config.layout.frame_layout;
        let valid_ns = config.sample_valid_ns;

        let write_sig = |buf: &mut [f64], idx: usize, val: f32, ok: bool, age_ns: u64| {
            if !ok || !val.is_finite() || age_ns > valid_ns {
                buf[fl.value_index(idx)] = 0.0;
                buf[fl.valid_index(idx)] = 0.0;
                buf[fl.age_index(idx)] = 1.0;
            } else {
                buf[fl.value_index(idx)] = f64::from(val);
                buf[fl.valid_index(idx)] = 1.0;
                buf[fl.age_index(idx)] =
                    f64::from((age_ns as f32 / valid_ns as f32).clamp(0.0, 1.0));
            }
        };

        let inv_gyro = 1.0 / config.layout.gyro_scale_rad_s;
        for k in 0..3 {
            write_sig(
                tail,
                fl.angular_velocity_offset + k,
                device.imu.angular_velocity_rad_per_s[k] * inv_gyro,
                imu_ok,
                imu_age,
            );
            write_sig(
                tail,
                fl.projected_gravity_offset + k,
                device.imu.projected_gravity[k],
                imu_ok,
                imu_age,
            );
        }

        let body_age = if device.body.sample_ns == 0 || device.body.sample_ns > now_ns {
            u64::MAX
        } else {
            now_ns - device.body.sample_ns
        };
        let body_adopted_age =
            if device.output.dispatched_at_ns == 0 || device.output.dispatched_at_ns > now_ns {
                u64::MAX
            } else {
                now_ns - device.output.dispatched_at_ns
            };

        let gimbal_age = if device.gimbal.sample_ns == 0 || device.gimbal.sample_ns > now_ns {
            u64::MAX
        } else {
            now_ns - device.gimbal.sample_ns
        };
        let mut gimbal_vel = [0.0f32; MAX_GIMBAL_AXES];
        let mut gimbal_vel_valid_mask = 0u8;
        if let Some(prev) = self.prev_gimbal
            && device.gimbal.sample_ns > prev.sample_ns
        {
            let dt_ns = device.gimbal.sample_ns - prev.sample_ns;
            if dt_ns >= config.diff_min_dt_ns && dt_ns <= config.gimbal_vel_max_dt_ns {
                let dt_s = dt_ns as f32 / NS_PER_SEC_F32;
                let both_valid = device.gimbal.valid_mask & prev.valid_mask;
                for (g, vel) in gimbal_vel.iter_mut().enumerate().take(MAX_GIMBAL_AXES) {
                    if ((both_valid >> g) & 1) != 0
                        && device.gimbal.position_rad[g].is_finite()
                        && prev.position_rad[g].is_finite()
                    {
                        *vel = (device.gimbal.position_rad[g] - prev.position_rad[g]) / dt_s;
                        gimbal_vel_valid_mask |= 1u8 << g;
                    }
                }
            }
        }
        if device.gimbal.sample_ns > 0 && device.gimbal.sample_ns <= now_ns {
            self.prev_gimbal = Some(PrevGimbalSample {
                position_rad: device.gimbal.position_rad,
                valid_mask: device.gimbal.valid_mask,
                sample_ns: device.gimbal.sample_ns,
            });
        } else {
            self.prev_gimbal = None;
        }
        let gimbal_cmd_active = device.gimbal.is_running() && !device.gimbal.has_fault();

        let inv_vel = 1.0 / config.layout.velocity_scale_rad_s;
        for (oi, axis) in config.axes.as_slice().iter().enumerate() {
            match axis.target {
                ReflexAxisTarget::Body(bi) => {
                    let ok = ((device.body.valid_mask >> bi) & 1) != 0;
                    let q_n =
                        (device.body.position_rad[bi] - axis.sensor_center) * axis.sensor_inv_scale;
                    write_sig(tail, fl.q_signal(oi), q_n, ok, body_age);
                    let dq_n = device.body.velocity_rad_per_s[bi] * inv_vel;
                    write_sig(
                        tail,
                        fl.dq_signal(oi),
                        dq_n,
                        ok && !axis.vel_unmeasured,
                        body_age,
                    );
                    let tgt_ok = ((verified_body_mask >> bi) & 1) != 0;
                    let tgt_rad = verified_body_cmd.map_or(0.0, |cmd| cmd.target_rad[bi]);
                    let tgt_n = (tgt_rad - axis.sensor_center) * axis.sensor_inv_scale;
                    write_sig(
                        tail,
                        fl.adopted_target_signal(oi),
                        tgt_n,
                        tgt_ok,
                        body_adopted_age,
                    );
                }
                ReflexAxisTarget::Gimbal(gi) => {
                    let measured_ok = ((device.gimbal.valid_mask >> gi) & 1) != 0;
                    let command_only_ok = gimbal_axis_is_command_only(&device.gimbal, gi);
                    let q_n = (device.gimbal.position_rad[gi] - axis.sensor_center)
                        * axis.sensor_inv_scale;
                    write_sig(tail, fl.q_signal(oi), q_n, measured_ok, gimbal_age);
                    let dq_n = gimbal_vel[gi] * inv_vel;
                    let vel_ok = ((gimbal_vel_valid_mask >> gi) & 1) != 0 && !axis.vel_unmeasured;
                    write_sig(tail, fl.dq_signal(oi), dq_n, vel_ok, gimbal_age);
                    let tgt_ok = gimbal_cmd_active && (measured_ok || command_only_ok);
                    let tgt_n = (device.gimbal.commanded_rad[gi] - axis.sensor_center)
                        * axis.sensor_inv_scale;
                    write_sig(
                        tail,
                        fl.adopted_target_signal(oi),
                        tgt_n,
                        tgt_ok,
                        gimbal_age,
                    );
                }
            }
        }
        self.write_remaining_slot_rt(config, active_episode, device.slot, now_ns);
    }

    fn write_remaining_slot_rt(
        &mut self,
        config: &ReflexConfig,
        active_episode: Option<&ProtectingEpisode>,
        device_slot: u64,
        now_ns: u64,
    ) {
        let Some(rem_offset) = config.layout.frame_layout.remaining_slot_offset else {
            return;
        };
        let f_dim = config.layout.frame_dim;
        let idx = (config.layout.history_len - 1) * f_dim + rem_offset;
        self.history_ring[idx] = match active_episode {
            Some(ep) => {
                let elapsed = config.elapsed_slots(ep.start_slot, ep.start_ns, device_slot, now_ns);
                f64::from(config.max_slots.saturating_sub(elapsed)) / f64::from(config.max_slots)
            }
            None => 0.0,
        };
    }
}

/// Algebraic 2-state pre-trigger safety-reflex arming lifecycle (`Disarmed` <-> `Armed`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReflexLifecycle {
    Disarmed { arm_streak: u32 },
    Armed { trigger_streak: u32 },
}

impl Default for ReflexLifecycle {
    fn default() -> Self {
        Self::Disarmed { arm_streak: 0 }
    }
}

impl ReflexLifecycle {
    pub const fn is_armed(self) -> bool {
        matches!(self, Self::Armed { .. })
    }
}

/// Zero-allocation 50 Hz safety-reflex state machine composed of [`ReflexConfig`],
/// [`ReflexObservationBuffer`], and [`ReflexLifecycle`].
pub struct FallReflexRuntime {
    config: ReflexConfig,
    obs: ReflexObservationBuffer,
    lifecycle: ReflexLifecycle,
}

impl FallReflexRuntime {
    /// Pre-allocates the safety-reflex runtime once off-RT from [`PreloadedSafetyReflex`].
    pub fn new(preloaded: PreloadedSafetyReflex) -> io::Result<Self> {
        let config = ReflexConfig::from_preloaded(preloaded)?;
        let obs = ReflexObservationBuffer::new(config.history_words())?;
        Ok(Self {
            config,
            obs,
            lifecycle: ReflexLifecycle::default(),
        })
    }

    pub const fn config(&self) -> &ReflexConfig {
        &self.config
    }

    pub const fn observation_buffer(&self) -> &ReflexObservationBuffer {
        &self.obs
    }

    pub const fn lifecycle(&self) -> ReflexLifecycle {
        self.lifecycle
    }

    pub const fn is_armed(&self) -> bool {
        self.lifecycle.is_armed()
    }

    pub const fn slot_id(&self) -> PolicySlotId {
        self.config.slot_id()
    }

    pub const fn body_mask(&self) -> u32 {
        self.config.body_mask()
    }

    pub const fn arm_gravity_target(&self) -> [f64; 3] {
        self.config.arm_gravity_target()
    }

    pub fn is_imu_fresh_rt(&self, device: &DeviceState, now_ns: u64) -> bool {
        self.config.is_imu_fresh_rt(device, now_ns)
    }

    pub fn has_usable_imu_rt(&self, device: &DeviceState, now_ns: u64) -> bool {
        self.config.has_usable_imu_rt(device, now_ns)
    }

    /// Returns `true` when the robot is upright within the declarative arming envelope with fresh
    /// IMU observations (fallback when no explicit `EntryGate` is attached).
    pub fn check_upright_entry_rt(&self, device: &DeviceState, now_ns: u64) -> bool {
        self.config.check_upright_entry_rt(device, now_ns)
    }

    pub fn clear_active_episode_rt(&mut self) {
        self.lifecycle = ReflexLifecycle::Disarmed { arm_streak: 0 };
        self.obs.clear_tilt_cache_rt();
    }

    /// Unconditionally aborts active protection and disarms on `E-Stop`, safety fault, or `Release`.
    pub fn abort_rt(&mut self) {
        self.lifecycle = ReflexLifecycle::Disarmed { arm_streak: 0 };
        self.obs.reset_rt();
    }

    /// Records a transmitted body actuation command for HAL readback correlation (`adopted_target`).
    pub fn record_sent_body_rt(
        &mut self,
        slot: u64,
        generation: u64,
        active_mask: u32,
        targets: &[f32; MAX_BODY_JOINTS],
    ) {
        self.obs
            .record_sent_body_rt(slot, generation, active_mask, targets);
    }

    /// Appends one live sensor observation frame into the causal history ring for an externally
    /// owned active [`ProtectingEpisode`] (zero split-brain, zero heap allocations).
    pub fn observe_active_episode_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        episode: &ProtectingEpisode,
    ) {
        self.obs
            .append_frame_rt(&self.config, Some(episode), device, now_ns);
    }

    /// Updates the causal history ring, upright arming state, and pure-physics fall trigger.
    /// On the rising trigger edge, resets internal arming state to `Disarmed`, updates the
    /// causal history ring's `remaining_slot` channel, and returns a fresh authoritative
    /// [`ProtectingEpisode`] token for the caller to own. Zero heap allocations.
    pub fn try_trigger_episode_rt(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        energized: bool,
    ) -> Option<ProtectingEpisode> {
        self.obs.append_frame_rt(&self.config, None, device, now_ns);
        let Some((tilt, gyro_norm, gyro_tilt_rate)) =
            self.config.compute_tilt_and_gyro_rate(device, now_ns)
        else {
            self.obs.clear_tilt_cache_rt();
            self.lifecycle = ReflexLifecycle::Disarmed { arm_streak: 0 };
            return None;
        };
        let fd_rate = self
            .obs
            .update_tilt_rate_rt(&self.config, tilt, device.imu.sample_end_ns);
        let tilt_rate = gyro_tilt_rate.unwrap_or(fd_rate);

        if !energized {
            self.lifecycle = ReflexLifecycle::Disarmed { arm_streak: 0 };
            return None;
        }

        match self.lifecycle {
            ReflexLifecycle::Disarmed { arm_streak } => {
                if tilt <= self.config.arm_max_tilt_rad
                    && gyro_norm <= self.config.arm_max_gyro_rad_s
                {
                    let next_streak = arm_streak.saturating_add(1);
                    if next_streak >= self.config.arm_stable_ticks {
                        self.lifecycle = ReflexLifecycle::Armed { trigger_streak: 0 };
                    } else {
                        self.lifecycle = ReflexLifecycle::Disarmed {
                            arm_streak: next_streak,
                        };
                    }
                } else {
                    self.lifecycle = ReflexLifecycle::Disarmed { arm_streak: 0 };
                }
                None
            }
            ReflexLifecycle::Armed { trigger_streak } => {
                let pred_tilt = tilt + self.config.trig_lead_s * tilt_rate;
                let tripped = tilt >= self.config.trig_hard_tilt_rad
                    || (tilt >= self.config.trig_min_tilt_rad
                        && pred_tilt >= self.config.trig_pred_tilt_rad);
                if tripped {
                    let next_streak = trigger_streak.saturating_add(1);
                    if next_streak >= self.config.trig_confirm_ticks {
                        let episode = ProtectingEpisode::new(device.slot, now_ns);
                        self.lifecycle = ReflexLifecycle::Disarmed { arm_streak: 0 };
                        self.obs.write_remaining_slot_rt(
                            &self.config,
                            Some(&episode),
                            device.slot,
                            now_ns,
                        );
                        return Some(episode);
                    }
                    self.lifecycle = ReflexLifecycle::Armed {
                        trigger_streak: next_streak,
                    };
                } else {
                    self.lifecycle = ReflexLifecycle::Armed { trigger_streak: 0 };
                }
                None
            }
        }
    }

    /// Runs one pre-allocated 50 Hz reflex inference tick against an authoritative caller-owned
    /// [`ProtectingEpisode`] through a caller-supplied evaluator closure
    /// `(history_snapshot, out_positions, out_raw_action)` with zero heap allocations.
    pub fn step_episode_with<E>(
        &mut self,
        episode: &mut ProtectingEpisode,
        device: &DeviceState,
        now_ns: u64,
        mut eval: impl FnMut(&[f64], &mut [f64], &mut [f64]) -> Result<(), E>,
    ) -> Result<ReflexStepOutcome, E> {
        let action_words = self.config.layout.axis_count;
        eval(
            &self.obs.history_ring,
            &mut self.obs.out_positions[..action_words],
            &mut self.obs.out_raw[..action_words],
        )?;

        let mut body_targets_rad = [0.0f32; MAX_BODY_JOINTS];
        let mut gimbal_targets_rad = [0.0f32; MAX_GIMBAL_AXES];
        for (oi, axis) in self.config.axes.as_slice().iter().enumerate() {
            let val = (self.obs.out_positions[oi] as f32).clamp(axis.target_lo, axis.target_hi);
            match axis.target {
                ReflexAxisTarget::Body(bi) if ((self.config.body_mask >> bi) & 1) != 0 => {
                    body_targets_rad[bi] = val;
                }
                ReflexAxisTarget::Body(_) => {}
                ReflexAxisTarget::Gimbal(gi) => gimbal_targets_rad[gi] = val,
            }
        }

        let elapsed_slot =
            self.config
                .elapsed_slots(episode.start_slot, episode.start_ns, device.slot, now_ns);
        let max_duration_ns =
            u64::from(self.config.max_slots).saturating_mul(self.config.layout.period_ns);
        let window_expired = elapsed_slot.saturating_add(1) >= self.config.max_slots
            || now_ns.saturating_sub(episode.start_ns) >= max_duration_ns;

        let in_settle_window = elapsed_slot >= self.config.settle_start_slot
            && elapsed_slot <= self.config.settle_end_slot;
        let settled_now = self.config.upright_settled_now(device, now_ns);
        episode.settle_streak = if in_settle_window && settled_now {
            episode.settle_streak.saturating_add(1)
        } else {
            0
        };

        let gimbal_override = self.config.build_gimbal_override_rt(
            device,
            now_ns,
            gimbal_targets_rad,
            &mut episode.held_gimbal_targets_rad,
            &mut episode.held_gimbal_mask,
        );

        let decision = if episode.settle_streak >= self.config.settle_consecutive_ticks {
            self.clear_active_episode_rt();
            ReflexStepDecision::UprightRecovered
        } else if window_expired {
            self.clear_active_episode_rt();
            ReflexStepDecision::CompletedRelease
        } else {
            ReflexStepDecision::Active
        };

        Ok(ReflexStepOutcome {
            body_mask: self.config.body_mask,
            body_targets_rad,
            kp_scale: self.config.kp_scale,
            kd_scale: self.config.kd_scale,
            gimbal_override,
            decision,
        })
    }

    /// Runs one pre-allocated 50 Hz reflex inference tick against an authoritative caller-owned
    /// [`ProtectingEpisode`] directly through a [`ReflexPolicy`] without spawning an inference
    /// worker thread (zero heap allocations).
    pub fn step_episode_direct(
        &mut self,
        episode: &mut ProtectingEpisode,
        device: &DeviceState,
        now_ns: u64,
        policy: &ReflexPolicy,
    ) -> Result<ReflexStepOutcome, EvaluationFailureKind> {
        self.step_episode_with(
            episode,
            device,
            now_ns,
            |snapshot, out_positions, out_raw| {
                policy.evaluate_direct(snapshot, out_positions, out_raw)
            },
        )
    }
}
