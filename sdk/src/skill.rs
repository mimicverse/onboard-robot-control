// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Integer-domain skill channel specifications, exact physical scaling, and authorized stop contracts.

#[cfg(feature = "config-schema")]
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

pub const SAFE_TICK_MIN: i64 = -1_000_000_000;
pub const SAFE_TICK_MAX: i64 = 1_000_000_000;
pub const SCALE_EXP_MIN: i32 = -6;
pub const SCALE_EXP_MAX: i32 = 0;
pub const MAX_SKILL_CHANNELS: usize = 16;
const _: () = assert!(MAX_SKILL_CHANNELS <= u16::BITS as usize);

pub const DENOM: [f64; 7] = [1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0];

/// Converts an integer tick inside `[-10^9, 10^9]` via single exact division by `DENOM`.
pub fn ticks_to_physical(ticks: i64, scale_exp: i32) -> Result<f64, &'static str> {
    if !(SAFE_TICK_MIN..=SAFE_TICK_MAX).contains(&ticks) {
        return Err("channel ticks out of range [-10^9, 10^9]");
    }
    if !(SCALE_EXP_MIN..=SCALE_EXP_MAX).contains(&scale_exp) {
        return Err("channel scale exponent must be between -6 and 0");
    }
    Ok((ticks as f64) / DENOM[(-scale_exp) as usize])
}

/// Dynamics class of a declared skill channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "config-schema", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "config-schema", serde(rename_all = "snake_case"))]
pub enum ChannelDynamics {
    Rate,
    Target,
}

/// Control-authoritative integer-domain channel bounds for one skill mode.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "config-schema", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "config-schema", serde(deny_unknown_fields))]
pub struct SkillChannelSpec {
    pub id: String,
    pub scale_exp: i32,
    pub min_ticks: i64,
    pub max_ticks: i64,
    pub origin_ticks: i64,
    pub step_ticks: i64,
    pub default_ticks: i64,
    pub dynamics: ChannelDynamics,
    pub unit: String,
    pub reference_frame: String,
}

impl SkillChannelSpec {
    pub fn validate(&self, requires_zero_grid: bool) -> Result<(), &'static str> {
        if self.id.trim().is_empty() {
            return Err("channel id must not be empty");
        }
        if !(SCALE_EXP_MIN..=SCALE_EXP_MAX).contains(&self.scale_exp) {
            return Err("channel scale exponent must be between -6 and 0");
        }
        for v in [
            self.min_ticks,
            self.max_ticks,
            self.origin_ticks,
            self.step_ticks,
            self.default_ticks,
        ] {
            if !(SAFE_TICK_MIN..=SAFE_TICK_MAX).contains(&v) {
                return Err("channel bounds out of range [-10^9, 10^9]");
            }
        }
        if self.step_ticks < 1 {
            return Err("channel step size must be positive");
        }
        if self.min_ticks > self.max_ticks
            || self.default_ticks < self.min_ticks
            || self.default_ticks > self.max_ticks
        {
            return Err("channel default value must lie within [min, max]");
        }
        if (self.default_ticks - self.origin_ticks) % self.step_ticks != 0 {
            return Err("channel default value is not aligned to step grid");
        }
        if requires_zero_grid {
            if !(self.min_ticks..=self.max_ticks).contains(&0) {
                return Err("rate-stop channel range must include 0");
            }
            if (0 - self.origin_ticks) % self.step_ticks != 0 {
                return Err("rate-stop channel must align 0 to step grid");
            }
        }
        Ok(())
    }

    pub fn validate_value(&self, ticks: i64) -> Result<f64, &'static str> {
        if !(SAFE_TICK_MIN..=SAFE_TICK_MAX).contains(&ticks) {
            return Err("channel value out of range [-10^9, 10^9]");
        }
        if !(SAFE_TICK_MIN..=SAFE_TICK_MAX).contains(&self.origin_ticks) {
            return Err("channel origin out of range [-10^9, 10^9]");
        }
        if self.step_ticks < 1 || self.step_ticks > SAFE_TICK_MAX {
            return Err("channel step size out of range [1, 10^9]");
        }
        if ticks < self.min_ticks || ticks > self.max_ticks {
            return Err("channel value outside declared bounds");
        }
        if (ticks - self.origin_ticks) % self.step_ticks != 0 {
            return Err("channel value is not aligned to step grid");
        }
        ticks_to_physical(ticks, self.scale_exp)
    }
}

/// One named integer-domain channel setting on the Control wire.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "config-schema", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "config-schema", serde(deny_unknown_fields))]
pub struct SkillChannelValue {
    pub channel_id: String,
    pub value_ticks: i64,
}

/// Canonical named integer-domain skill input.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "config-schema", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "config-schema", serde(deny_unknown_fields))]
pub struct SkillInput {
    pub channels: Vec<SkillChannelValue>,
}

impl SkillInput {
    /// Validates non-empty unique IDs and safe integer domain, sorting channels in place with zero
    /// extra `Vec` or `String` clones.
    pub fn into_canonical_sorted(mut self) -> Result<Self, &'static str> {
        if self.channels.len() > MAX_SKILL_CHANNELS {
            return Err("skill input exceeds 16 channels");
        }
        for ch in &self.channels {
            if ch.channel_id.trim().is_empty() {
                return Err("invalid or duplicate channel id in skill input");
            }
            if !(SAFE_TICK_MIN..=SAFE_TICK_MAX).contains(&ch.value_ticks) {
                return Err("channel value out of range [-10^9, 10^9]");
            }
        }
        self.channels
            .sort_by(|a, b| a.channel_id.cmp(&b.channel_id));
        if self
            .channels
            .windows(2)
            .any(|pair| pair[0].channel_id == pair[1].channel_id)
        {
            return Err("invalid or duplicate channel id in skill input");
        }
        Ok(self)
    }
}

/// Validated, canonically sorted collection of `<= MAX_SKILL_CHANNELS` unique
/// [`SkillChannelSpec`]s serving as the single entry point for both explicit and default
/// [`SkillInput`] construction.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ValidatedSkillChannels {
    channels: Vec<SkillChannelSpec>,
}

impl ValidatedSkillChannels {
    /// Validates channel count (`<= MAX_SKILL_CHANNELS`), per-channel integer grids (forcing
    /// zero-grid alignment for `Rate` channels), and ID uniqueness, returning canonically sorted
    /// channel specifications.
    pub fn new(mut channels: Vec<SkillChannelSpec>) -> Result<Self, &'static str> {
        if channels.len() > MAX_SKILL_CHANNELS {
            return Err("declared skill channels exceed maximum count (16)");
        }
        for ch in &channels {
            ch.validate(ch.dynamics == ChannelDynamics::Rate)?;
        }
        channels.sort_by(|a, b| a.id.cmp(&b.id));
        if channels.windows(2).any(|pair| pair[0].id == pair[1].id) {
            return Err("duplicate channel id in skill channels");
        }
        Ok(Self { channels })
    }

    pub fn as_slice(&self) -> &[SkillChannelSpec] {
        &self.channels
    }

    pub fn len(&self) -> usize {
        self.channels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Validates and canonicalizes an explicit [`SkillInput`] against this channel specification.
    pub fn validate_input(&self, input: SkillInput) -> Result<SkillInput, &'static str> {
        let sorted = input.into_canonical_sorted()?;
        if sorted.channels.len() != self.channels.len() {
            return Err("skill input channel count does not match policy channels");
        }
        for (ch, spec) in sorted.channels.iter().zip(&self.channels) {
            if ch.channel_id != spec.id {
                return Err("skill input contains an undeclared channel id");
            }
            let _ = spec.validate_value(ch.value_ticks)?;
        }
        Ok(sorted)
    }

    /// Builds the default [`SkillInput`] from declared `default_ticks` and validates it through
    /// the exact same [`Self::validate_input`] path as explicit client inputs.
    pub fn default_input(&self) -> Result<SkillInput, &'static str> {
        let channels = self
            .channels
            .iter()
            .map(|s| SkillChannelValue {
                channel_id: s.id.clone(),
                value_ticks: s.default_ticks,
            })
            .collect();
        self.validate_input(SkillInput { channels })
    }
}

/// Deceleration ramp for `AuthorizedStopBehavior::ZeroRates`.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "config-schema", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "config-schema", serde(deny_unknown_fields))]
pub enum StopRamp {
    ImmediateZero,
    QualifiedDecel {
        per_channel_max_decel_ticks_per_s2: BTreeMap<String, u64>,
        max_stop_ms: u32,
        settled_window_slots: NonZeroU32,
    },
}

impl StopRamp {
    fn validate_for_rates(&self, rate_ids: &BTreeSet<String>) -> Result<(), &'static str> {
        let Self::QualifiedDecel {
            per_channel_max_decel_ticks_per_s2,
            max_stop_ms,
            ..
        } = self
        else {
            return Ok(());
        };
        if *max_stop_ms == 0 {
            return Err("deceleration stop budget must be positive");
        }
        for id in rate_ids {
            if per_channel_max_decel_ticks_per_s2
                .get(id)
                .is_none_or(|&rate| rate == 0)
            {
                return Err(
                    "deceleration stop requires a positive decel rate for every rate channel",
                );
            }
        }
        Ok(())
    }
}

fn validate_stop_budgets(
    stop_adoption_budget_ms: u32,
    settled_confirm_ms: u32,
) -> Result<(), &'static str> {
    if stop_adoption_budget_ms == 0 || settled_confirm_ms == 0 {
        return Err("stop adoption and settle budgets must be positive");
    }
    Ok(())
}

/// Control-authoritative stop behavior statically bound to each policy mode.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "config-schema", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "config-schema", serde(deny_unknown_fields))]
pub enum AuthorizedStopBehavior {
    ZeroRates {
        zero_channel_ids: BTreeSet<String>,
        ramp: StopRamp,
        stop_adoption_budget_ms: u32,
        settled_confirm_ms: u32,
    },
    HoldCurrentTargets {
        stop_adoption_budget_ms: u32,
        settled_confirm_ms: u32,
    },
    CancelOnly,
}

impl AuthorizedStopBehavior {
    pub fn validate(&self, channels: &[SkillChannelSpec]) -> Result<(), &'static str> {
        if channels.len() > MAX_SKILL_CHANNELS {
            return Err("declared skill channels exceed maximum count (16)");
        }
        let rate_ids: BTreeSet<String> = channels
            .iter()
            .filter(|c| c.dynamics == ChannelDynamics::Rate)
            .map(|c| c.id.clone())
            .collect();
        match self {
            Self::ZeroRates {
                zero_channel_ids,
                ramp,
                stop_adoption_budget_ms,
                settled_confirm_ms,
            } => {
                if rate_ids.is_empty() || zero_channel_ids != &rate_ids {
                    return Err(
                        "zero-rate stop channels must match the exact set of rate channels",
                    );
                }
                validate_stop_budgets(*stop_adoption_budget_ms, *settled_confirm_ms)?;
                for ch in channels
                    .iter()
                    .filter(|c| c.dynamics == ChannelDynamics::Rate)
                {
                    ch.validate(true)?;
                }
                ramp.validate_for_rates(&rate_ids)
            }
            Self::HoldCurrentTargets {
                stop_adoption_budget_ms,
                settled_confirm_ms,
            } => {
                if !rate_ids.is_empty() {
                    return Err(
                        "hold-current-targets stop is not allowed when rate channels exist",
                    );
                }
                validate_stop_budgets(*stop_adoption_budget_ms, *settled_confirm_ms)
            }
            Self::CancelOnly => {
                if !rate_ids.is_empty() {
                    return Err("cancel-only stop is not allowed when rate channels exist");
                }
                Ok(())
            }
        }
    }
}
