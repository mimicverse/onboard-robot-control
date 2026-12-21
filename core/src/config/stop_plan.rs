// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Compiled, immutable, fixed-size RT stop execution plans.
//!
//! Resolves global timing defaults, validates post-`f32` settling velocity thresholds, enforces
//! the deadman × stopability contract (continuous `Rate` policies cannot be `CancelOnly`), and
//! verifies fixed-point rate-deceleration reachability using the exact strict `< deadline`
//! semantics enforced by `PhysicalSettlingTracker::mark_zero_command_reached_rt`.

use super::schema::{KernelTimingConfig, invalid_data};
use onboard_robot_control_policy::SettlingLimits;
use onboard_robot_control_sdk::{
    AuthorizedStopBehavior, ChannelDynamics, MAX_SKILL_CHANNELS, SkillChannelSpec, StopRamp,
};
use std::io;

/// Exact integer fixed-point deceleration ramp configuration for one rate channel.
///
/// Guarantees zero floating-point math and `(0, 0, 0)` heap allocations on the 50 Hz RT thread
/// while keeping every intermediate tick strictly aligned to `SkillChannelSpec.step_ticks` and
/// never exceeding declared `max_decel_ticks_per_s` over any prefix of ticks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RateDecelChannelSpec {
    /// Positive channel grid quantum (`SkillChannelSpec.step_ticks`), or `0` for immediate zero.
    pub step_ticks: i64,
    /// Per-RT-tick numerator increment: `max_decel_ticks_per_s * period_ns`.
    pub budget_inc_num: u128,
    /// Grid step denominator in numerator units: `step_ticks * 1_000_000_000`.
    pub grid_denom: u128,
}

impl RateDecelChannelSpec {
    pub const NS_PER_SEC: u128 = 1_000_000_000;

    /// Advances one RT tick on `value_ticks` with fixed-point accumulator `budget_num`.
    ///
    /// - When `step_ticks == 0` (`StopRamp::ImmediateZero`), immediately sets `value_ticks = 0`.
    /// - Otherwise accumulates `budget_num += budget_inc_num` and advances toward `0` strictly by
    ///   integer multiples of `step_ticks` whenever `budget_num >= grid_denom`.
    #[inline]
    pub fn step_rt(&self, value_ticks: &mut i64, budget_num: &mut u128) {
        if *value_ticks == 0 {
            *budget_num = 0;
            return;
        }
        if self.step_ticks <= 0 || self.grid_denom == 0 || self.budget_inc_num == 0 {
            *value_ticks = 0;
            *budget_num = 0;
            return;
        }
        *budget_num = budget_num.saturating_add(self.budget_inc_num);
        let grid_steps = *budget_num / self.grid_denom;
        if grid_steps == 0 {
            return;
        }
        *budget_num %= self.grid_denom;
        let delta = grid_steps
            .saturating_mul(self.step_ticks as u128)
            .min(i64::MAX as u128) as i64;
        if value_ticks.abs() <= delta {
            *value_ticks = 0;
            *budget_num = 0;
        } else if *value_ticks > 0 {
            *value_ticks -= delta;
        } else {
            *value_ticks += delta;
        }
    }
}

/// Precomputes the `u16` bitmask of `ChannelDynamics::Rate` channels indexed by canonically
/// sorted channel ID order (matching `active_skill_input.channels`, zero RT string compares).
pub fn compute_rate_channel_mask(sorted_channels: &[SkillChannelSpec]) -> u16 {
    const _: () = assert!(MAX_SKILL_CHANNELS <= u16::BITS as usize);
    assert!(
        sorted_channels.len() <= MAX_SKILL_CHANNELS,
        "skill channel count exceeds MAX_SKILL_CHANNELS"
    );
    debug_assert!(sorted_channels.windows(2).all(|w| w[0].id <= w[1].id));
    let mut mask = 0u16;
    for (idx, spec) in sorted_channels.iter().enumerate() {
        if spec.dynamics == ChannelDynamics::Rate {
            mask |= 1u16 << idx;
        }
    }
    mask
}

/// Precomputes exact integer fixed-point deceleration ramp specs indexed by canonically sorted
/// channel ID order, verifying `step_ticks` grid alignment and strict `< deadline`
/// `max_stop_ms` reachability for every `Rate` channel.
pub fn compute_rate_decel_specs(
    stop_behavior: &AuthorizedStopBehavior,
    sorted_channels: &[SkillChannelSpec],
    period_ns: u64,
) -> io::Result<[RateDecelChannelSpec; MAX_SKILL_CHANNELS]> {
    if sorted_channels.len() > MAX_SKILL_CHANNELS {
        return Err(invalid_data(
            "skill channel count exceeds MAX_SKILL_CHANNELS",
        ));
    }
    if period_ns == 0 {
        return Err(invalid_data(
            "deceleration control period_ns must be positive",
        ));
    }
    debug_assert!(sorted_channels.windows(2).all(|w| w[0].id <= w[1].id));
    let mut specs = [RateDecelChannelSpec::default(); MAX_SKILL_CHANNELS];
    if let AuthorizedStopBehavior::ZeroRates {
        ramp:
            StopRamp::QualifiedDecel {
                per_channel_max_decel_ticks_per_s2,
                max_stop_ms,
                ..
            },
        ..
    } = stop_behavior
    {
        if *max_stop_ms == 0 {
            return Err(invalid_data("QualifiedDecel max_stop_ms must be positive"));
        }
        let max_stop_ns = u128::from(*max_stop_ms) * 1_000_000;
        // RT `mark_zero_command_reached_rt()` enforces strict `now_ns < decel_deadline_ns`.
        // Since the first deceleration tick can occur up to one full `period_ns` after Stop
        // admission, tick `k` executes at `t_stop + k * period_ns`, which satisfies
        // `t_stop + k * period_ns < t_stop + max_stop_ns` iff `k <= (max_stop_ns - 1) / period_ns`.
        let max_ticks_in_budget = max_stop_ns.saturating_sub(1) / u128::from(period_ns);
        for (i, spec) in sorted_channels.iter().enumerate() {
            if spec.dynamics != ChannelDynamics::Rate {
                continue;
            }
            if spec.step_ticks < 1 {
                return Err(invalid_data(format!(
                    "rate channel {} step_ticks must be >= 1",
                    spec.id
                )));
            }
            let rate = per_channel_max_decel_ticks_per_s2
                .get(&spec.id)
                .copied()
                .filter(|&r| r > 0)
                .ok_or_else(|| {
                    invalid_data(format!(
                        "QualifiedDecel missing positive decel rate for rate channel {}",
                        spec.id
                    ))
                })?;
            let step = spec.step_ticks as u128;
            let budget_inc_num = u128::from(rate) * u128::from(period_ns);
            let grid_denom = step * RateDecelChannelSpec::NS_PER_SEC;
            let max_pos_steps = (spec.max_ticks.max(0) as u128) / step;
            let max_neg_steps = (spec.min_ticks.min(0).unsigned_abs() as u128) / step;
            let max_grid_steps = max_pos_steps.max(max_neg_steps);
            if max_grid_steps > 0 {
                let achievable_grid_steps = max_ticks_in_budget
                    .checked_mul(budget_inc_num)
                    .map(|total| total / grid_denom)
                    .unwrap_or(u128::MAX);
                if achievable_grid_steps < max_grid_steps {
                    return Err(invalid_data(format!(
                        "rate channel {} cannot reach zero strictly before max_stop_ms={} on step_ticks={} grid at {} ticks/s ({} < {} steps in {} strict ticks)",
                        spec.id,
                        max_stop_ms,
                        spec.step_ticks,
                        rate,
                        achievable_grid_steps,
                        max_grid_steps,
                        max_ticks_in_budget,
                    )));
                }
            }
            specs[i] = RateDecelChannelSpec {
                step_ticks: spec.step_ticks,
                budget_inc_num,
                grid_denom,
            };
        }
    }
    Ok(specs)
}

/// Compiled, validated, immutable physical settling budget resolved once off-RT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettlePlan {
    pub adoption_budget_ns: Option<u64>,
    pub settle_timeout_ns: u64,
    pub velocity_threshold_rad_per_s: f32,
    pub required_consecutive_slots: u32,
    pub stable_sample_gap_ns: u64,
}

impl SettlePlan {
    /// Builds the validated fallback settling plan for `Manual` and `Playback` modes from
    /// [`KernelTimingConfig`].
    pub const fn fallback_for_timing(timing: &KernelTimingConfig) -> Self {
        Self {
            adoption_budget_ns: None,
            settle_timeout_ns: (timing.settle_timeout_ms as u64).saturating_mul(1_000_000),
            velocity_threshold_rad_per_s: timing.settle_velocity_threshold_rad_per_s,
            required_consecutive_slots: timing.settle_consecutive_slots,
            stable_sample_gap_ns: timing.period_ns.saturating_mul(2),
        }
    }
}

/// Compiled, validated, immutable fixed-point deceleration ramp for `StopPlan::ZeroRates`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RateRamp {
    pub rate_channel_mask: u16,
    pub decel_budget_ns: Option<u64>,
    pub specs: [RateDecelChannelSpec; MAX_SKILL_CHANNELS],
}

/// Immutable, validated, fixed-size stop execution plan compiled once off-RT.
/// Kept inline `Copy` (zero heap indirection) for hard-RT 50 Hz access.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum StopPlan {
    CancelOnly,
    HoldCurrentTargets(SettlePlan),
    ZeroRates {
        ramp: RateRamp,
        settling: SettlePlan,
    },
}

impl StopPlan {
    /// Compiles an [`AuthorizedStopBehavior`], canonically sorted channel specs, optional
    /// per-policy [`SettlingLimits`] override, and global [`KernelTimingConfig`] defaults into
    /// one self-contained, immutable RT [`StopPlan`].
    pub fn compile(
        stop_behavior: &AuthorizedStopBehavior,
        sorted_channels: &[SkillChannelSpec],
        settling: Option<SettlingLimits>,
        timing: &KernelTimingConfig,
    ) -> io::Result<Self> {
        timing.validate()?;
        stop_behavior
            .validate(sorted_channels)
            .map_err(invalid_data)?;
        if let Some(limits) = settling {
            limits.qualify(timing.period(), None)?;
        }
        let velocity_threshold_rad_per_s = match settling.and_then(|s| s.max_joint_speed_rad_per_s)
        {
            Some(v_f64) => {
                let v_f32 = v_f64 as f32;
                if !v_f64.is_finite() || v_f64 <= 0.0 || !v_f32.is_finite() || v_f32 <= 0.0 {
                    return Err(invalid_data(
                        "settling.max_joint_speed_rad_per_s must be finite and positive in f32",
                    ));
                }
                v_f32
            }
            None => timing.settle_velocity_threshold_rad_per_s,
        };
        let stable_sample_gap_ns = settling
            .map(|s| s.stable_sample_gap.as_nanos().min(u128::from(u64::MAX)) as u64)
            .unwrap_or_else(|| timing.period_ns.saturating_mul(2));
        match stop_behavior {
            AuthorizedStopBehavior::CancelOnly => Ok(Self::CancelOnly),
            AuthorizedStopBehavior::HoldCurrentTargets {
                stop_adoption_budget_ms,
                settled_confirm_ms,
            } => {
                let adoption_budget_ns =
                    Some(u64::from(*stop_adoption_budget_ms).saturating_mul(1_000_000));
                let total_ms = stop_adoption_budget_ms.saturating_add(*settled_confirm_ms);
                let settle_timeout_ns = u64::from(total_ms).saturating_mul(1_000_000);
                Ok(Self::HoldCurrentTargets(SettlePlan {
                    adoption_budget_ns,
                    settle_timeout_ns,
                    velocity_threshold_rad_per_s,
                    required_consecutive_slots: timing.settle_consecutive_slots,
                    stable_sample_gap_ns,
                }))
            }
            AuthorizedStopBehavior::ZeroRates {
                ramp,
                stop_adoption_budget_ms,
                settled_confirm_ms,
                ..
            } => {
                let specs =
                    compute_rate_decel_specs(stop_behavior, sorted_channels, timing.period_ns)?;
                let rate_channel_mask = compute_rate_channel_mask(sorted_channels);
                let (decel_ms, required_consecutive_slots) = match ramp {
                    StopRamp::QualifiedDecel {
                        max_stop_ms,
                        settled_window_slots,
                        ..
                    } => (*max_stop_ms, settled_window_slots.get()),
                    StopRamp::ImmediateZero => (0, timing.settle_consecutive_slots),
                };
                let decel_budget_ns =
                    (decel_ms > 0).then_some(u64::from(decel_ms).saturating_mul(1_000_000));
                let adoption_budget_ns =
                    Some(u64::from(*stop_adoption_budget_ms).saturating_mul(1_000_000));
                let total_ms = stop_adoption_budget_ms
                    .saturating_add(decel_ms)
                    .saturating_add(*settled_confirm_ms);
                let settle_timeout_ns = u64::from(total_ms).saturating_mul(1_000_000);
                Ok(Self::ZeroRates {
                    ramp: RateRamp {
                        rate_channel_mask,
                        decel_budget_ns,
                        specs,
                    },
                    settling: SettlePlan {
                        adoption_budget_ns,
                        settle_timeout_ns,
                        velocity_threshold_rad_per_s,
                        required_consecutive_slots,
                        stable_sample_gap_ns,
                    },
                })
            }
        }
    }

    pub const fn permits_stop(&self) -> bool {
        !matches!(self, Self::CancelOnly)
    }

    pub const fn is_zero_rates(&self) -> bool {
        matches!(self, Self::ZeroRates { .. })
    }

    pub const fn rate_ramp(&self) -> Option<&RateRamp> {
        match self {
            Self::ZeroRates { ramp, .. } => Some(ramp),
            Self::CancelOnly | Self::HoldCurrentTargets(_) => None,
        }
    }

    pub const fn settle_plan(&self) -> Option<SettlePlan> {
        match self {
            Self::HoldCurrentTargets(plan) | Self::ZeroRates { settling: plan, .. } => Some(*plan),
            Self::CancelOnly => None,
        }
    }

    pub const fn rate_channel_mask(&self) -> u16 {
        match self {
            Self::ZeroRates { ramp, .. } => ramp.rate_channel_mask,
            Self::CancelOnly | Self::HoldCurrentTargets(_) => 0,
        }
    }
}
