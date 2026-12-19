// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Physical settling tracker enforcing fresh post-adoption per-joint
//! `velocity_rad_per_s` verification with full axis coverage, strict sent-vs-adopted slot
//! separation, and bounded deadline.
//!
//! Splits immutable per-stop configuration ([`SettlingConfig`]) from a `Copy` 5-state tagged
//! lifecycle ([`SettlingPhase`]) so invalid intermediate combinations (such as adoption prior to
//! stop-frame transmission or settled-slot accumulation prior to adoption) are unrepresentable.

use onboard_hardware_sdk::hal_rt::{DeviceState, MAX_BODY_JOINTS, VALID_BODY_JOINT_MASK};
pub use onboard_robot_control_sdk::{
    CONTROL_PERIOD_NS, DEFAULT_SETTLE_CONSECUTIVE_SLOTS, DEFAULT_SETTLE_TIMEOUT_MS,
    DEFAULT_SETTLE_VELOCITY_RAD_PER_S,
};

/// Default maximum allowed sample-timestamp gap between consecutive settling slots (2 periods).
pub const DEFAULT_STABLE_SAMPLE_GAP_NS: u64 = CONTROL_PERIOD_NS * 2;

/// Per-stop settling and adoption budget handed into [`PhysicalSettlingTracker::begin`].
#[derive(Clone, Copy, Debug)]
pub struct SettlingBudget {
    pub active_mask: u32,
    pub decel_deadline_ns: Option<u64>,
    pub adoption_budget_ns: Option<u64>,
    pub settle_deadline_ns: u64,
    pub velocity_threshold_rad_per_s: f32,
    pub required_consecutive_slots: u32,
    pub stable_sample_gap_ns: u64,
    pub starts_at_zero: bool,
    pub started_at_ns: u64,
}

/// Immutable per-stop physical settling parameters bound on [`PhysicalSettlingTracker::begin`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettlingConfig {
    pub active_mask: u32,
    pub adoption_budget_ns: Option<u64>,
    pub settle_deadline_ns: u64,
    pub velocity_threshold_rad_per_s: f32,
    pub required_consecutive_slots: u32,
    pub stable_sample_gap_ns: u64,
}

impl Default for SettlingConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SettlingConfig {
    pub const fn new() -> Self {
        Self {
            active_mask: 0,
            adoption_budget_ns: None,
            settle_deadline_ns: 0,
            velocity_threshold_rad_per_s: DEFAULT_SETTLE_VELOCITY_RAD_PER_S,
            required_consecutive_slots: DEFAULT_SETTLE_CONSECUTIVE_SLOTS,
            stable_sample_gap_ns: DEFAULT_STABLE_SAMPLE_GAP_NS,
        }
    }
}

/// Exact 5-state `Copy` algebraic phase machine for physical settling (zero heap allocations).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SettlingPhase {
    #[default]
    Inactive,
    Decelerating {
        decel_deadline_ns: Option<u64>,
    },
    AwaitingStopSend {
        adopt_deadline_ns: Option<u64>,
    },
    AwaitingAdoption {
        sent_slot: u64,
        adopt_deadline_ns: Option<u64>,
    },
    Settling {
        sent_slot: u64,
        adopted_at_ns: u64,
        last_device_slot: Option<u64>,
        last_sample_ns: Option<u64>,
        settled_slots: u32,
    },
}

/// Physical settling tracker enforcing fresh, strictly monotonic post-adoption per-joint
/// `velocity_rad_per_s` verification with full axis coverage, rate-channel zero-command gating,
/// mode-consistent energization/readback proof, and bounded deadlines.
#[derive(Clone, Copy, Debug)]
pub struct PhysicalSettlingTracker {
    config: SettlingConfig,
    phase: SettlingPhase,
}

impl Default for PhysicalSettlingTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalSettlingTracker {
    pub const fn new() -> Self {
        Self {
            config: SettlingConfig::new(),
            phase: SettlingPhase::Inactive,
        }
    }

    pub const fn config(&self) -> &SettlingConfig {
        &self.config
    }

    pub const fn phase(&self) -> SettlingPhase {
        self.phase
    }

    pub const fn is_active(&self) -> bool {
        !matches!(self.phase, SettlingPhase::Inactive)
    }

    pub fn begin(&mut self, budget: SettlingBudget) {
        self.config = SettlingConfig {
            active_mask: budget.active_mask & VALID_BODY_JOINT_MASK,
            adoption_budget_ns: budget.adoption_budget_ns,
            settle_deadline_ns: budget.settle_deadline_ns,
            velocity_threshold_rad_per_s: budget.velocity_threshold_rad_per_s,
            required_consecutive_slots: budget.required_consecutive_slots.max(1),
            stable_sample_gap_ns: budget.stable_sample_gap_ns,
        };
        self.phase = if budget.starts_at_zero {
            SettlingPhase::AwaitingStopSend {
                adopt_deadline_ns: budget
                    .adoption_budget_ns
                    .map(|b| budget.started_at_ns.saturating_add(b)),
            }
        } else {
            SettlingPhase::Decelerating {
                decel_deadline_ns: budget.decel_deadline_ns,
            }
        };
    }

    /// Single source of truth for stopping phase deadlines (`decel`, `adopt`, `overall`),
    /// evaluated with consistent `now_ns >= deadline` semantics BEFORE mutating completion or
    /// adoption state. Zero heap allocations.
    #[inline]
    pub const fn is_deadline_expired_rt(&self, now_ns: u64) -> bool {
        match self.phase {
            SettlingPhase::Inactive => false,
            SettlingPhase::Decelerating { decel_deadline_ns } => {
                let decel_expired = match decel_deadline_ns {
                    Some(d) => now_ns >= d,
                    None => false,
                };
                decel_expired || now_ns >= self.config.settle_deadline_ns
            }
            SettlingPhase::AwaitingStopSend { adopt_deadline_ns }
            | SettlingPhase::AwaitingAdoption {
                adopt_deadline_ns, ..
            } => {
                let adopt_expired = match adopt_deadline_ns {
                    Some(d) => now_ns >= d,
                    None => false,
                };
                adopt_expired || now_ns >= self.config.settle_deadline_ns
            }
            SettlingPhase::Settling { .. } => now_ns >= self.config.settle_deadline_ns,
        }
    }

    #[inline]
    fn expire_if_deadline_passed_rt(&mut self, now_ns: u64) -> bool {
        if self.is_deadline_expired_rt(now_ns) {
            self.phase = SettlingPhase::Inactive;
            true
        } else {
            false
        }
    }

    /// Marks that all rate channels have reached zero command, arming the
    /// post-zero stop-adoption deadline only when no stopping deadline has already expired.
    /// Zero heap allocations.
    pub fn mark_zero_command_reached_rt(&mut self, now_ns: u64) {
        if !matches!(self.phase, SettlingPhase::Decelerating { .. }) {
            return;
        }
        if self.is_deadline_expired_rt(now_ns) {
            return;
        }
        self.phase = SettlingPhase::AwaitingStopSend {
            adopt_deadline_ns: self
                .config
                .adoption_budget_ns
                .map(|budget| now_ns.saturating_add(budget)),
        };
    }

    /// Records the slot on which the first zero-rate `Stopping` body `ActuationFrame` was
    /// successfully sent to HAL. Only HAL `OutputEvidence` with `output.slot > sent_slot` can
    /// confirm adoption of the stop command, strictly separating prior target holds and non-zero
    /// decel frames from final zero-rate stop adoption.
    pub fn mark_stop_frame_sent_rt(&mut self, slot: u64) {
        if let SettlingPhase::AwaitingStopSend { adopt_deadline_ns } = self.phase {
            self.phase = SettlingPhase::AwaitingAdoption {
                sent_slot: slot,
                adopt_deadline_ns,
            };
        }
    }

    pub fn clear(&mut self) {
        self.config = SettlingConfig::new();
        self.phase = SettlingPhase::Inactive;
    }

    /// Resets consecutive settled-slot progress on any slot discontinuity (stale/zero/future
    /// feedback, skipped intermediate backlog frame, or duplicate/regressed HAL slot) while
    /// still enforcing decel/adoption/settle deadlines.
    /// Returns `true` when any settling deadline has expired. Zero heap allocations.
    pub fn observe_slot_discontinuity_rt(&mut self, now_ns: u64) -> bool {
        if matches!(self.phase, SettlingPhase::Inactive) {
            return false;
        }
        if let SettlingPhase::Settling {
            last_device_slot,
            last_sample_ns,
            settled_slots,
            ..
        } = &mut self.phase
        {
            *settled_slots = 0;
            *last_device_slot = None;
            *last_sample_ns = None;
        }
        self.expire_if_deadline_passed_rt(now_ns)
    }

    /// Resets consecutive settled slots on any stale/zero/future feedback tick during `Stopping`
    /// while still enforcing decel/adoption/settle deadlines.
    /// Returns `true` when any settling deadline has expired. Zero heap allocations.
    pub fn on_stale_feedback_rt(&mut self, now_ns: u64) -> bool {
        self.observe_slot_discontinuity_rt(now_ns)
    }

    /// Evaluates one fresh `DeviceState` against physical settling invariants.
    ///
    /// Re-verifies on EVERY settling slot (not only the first adoption tick):
    /// 1. All rate channels have reached zero (`Decelerating` -> `AwaitingStopSend`), bounded by
    ///    `decel_deadline_ns`.
    /// 2. At least one zero-rate stopping `ActuationFrame` has been transmitted
    ///    (`AwaitingStopSend` -> `AwaitingAdoption { sent_slot, .. }`).
    /// 3. HAL `OutputEvidence` strictly after `sent_slot` (`output.slot > sent_slot`), matching
    ///    `active_output_generation`, with mode-consistent `HoldPosition` readback (`sent_mask`,
    ///    `verified_mask`, zero `unknown_mask`, `torque_on_mask`, `safety.allows_energization()`),
    ///    and non-zero `dispatched_at_ns`.
    /// 4. Strictly increasing `0 < body.sample_ns <= now_ns` with `body.sample_ns >= adopted_at_ns`,
    ///    full `valid_mask`, and finite per-joint `|velocity_rad_per_s| <= threshold` for
    ///    `required_consecutive_slots` (resetting `settled_slots = 0` on any gap or mismatch).
    ///
    /// Zero heap allocations.
    pub fn evaluate_rt(
        &mut self,
        state: &DeviceState,
        active_output_generation: u64,
        now_ns: u64,
    ) -> SettlingStatus {
        if matches!(self.phase, SettlingPhase::Inactive) {
            return SettlingStatus::Inactive;
        }
        let active_mask = self.config.active_mask;
        if active_mask == 0 {
            self.phase = SettlingPhase::Inactive;
            return SettlingStatus::Settled;
        }
        // Check all phase deadlines consistently BEFORE mutating adoption or settling state.
        if self.expire_if_deadline_passed_rt(now_ns) {
            return SettlingStatus::TimedOut;
        }

        let mode_consistent = state.safety.allows_energization()
            && (state.output.sent_mask & active_mask) == active_mask
            && (state.output.verified_mask & active_mask) == active_mask
            && (state.output.unknown_mask & active_mask) == 0
            && (state.body.torque_on_mask & active_mask) == active_mask;

        let output_adopted_for = |sent_slot: u64| {
            state.output.slot > sent_slot
                && state.output.output_generation == active_output_generation
                && mode_consistent
                && state.output.dispatched_at_ns > 0
        };

        match self.phase {
            SettlingPhase::Inactive => SettlingStatus::Inactive,
            SettlingPhase::Decelerating { .. } | SettlingPhase::AwaitingStopSend { .. } => {
                SettlingStatus::AwaitingAdoption
            }
            SettlingPhase::AwaitingAdoption { sent_slot, .. } => {
                if !output_adopted_for(sent_slot) {
                    return SettlingStatus::AwaitingAdoption;
                }
                self.phase = SettlingPhase::Settling {
                    sent_slot,
                    adopted_at_ns: state.output.dispatched_at_ns,
                    last_device_slot: None,
                    last_sample_ns: None,
                    settled_slots: 0,
                };
                self.evaluate_settling_sample_rt(state, now_ns, true)
            }
            SettlingPhase::Settling { sent_slot, .. } => {
                let output_adopted_now = output_adopted_for(sent_slot);
                self.evaluate_settling_sample_rt(state, now_ns, output_adopted_now)
            }
        }
    }

    fn evaluate_settling_sample_rt(
        &mut self,
        state: &DeviceState,
        now_ns: u64,
        output_adopted_now: bool,
    ) -> SettlingStatus {
        let SettlingPhase::Settling {
            adopted_at_ns,
            last_device_slot,
            last_sample_ns,
            settled_slots,
            ..
        } = &mut self.phase
        else {
            return SettlingStatus::Inactive;
        };
        let active_mask = self.config.active_mask;
        if !output_adopted_now
            || state.body.sample_ns == 0
            || state.body.sample_ns > now_ns
            || state.body.sample_ns < *adopted_at_ns
            || (state.body.valid_mask & active_mask) != active_mask
            || (state.body.position_invalid_mask & active_mask) != 0
        {
            *settled_slots = 0;
            *last_device_slot = None;
            *last_sample_ns = None;
            return SettlingStatus::Settling;
        }

        if let (Some(prev_slot), Some(prev_ns)) = (*last_device_slot, *last_sample_ns) {
            if state.body.sample_ns <= prev_ns || state.slot <= prev_slot {
                // Duplicate or regressed timestamp/slot breaks consecutive fresh-slot proof.
                *settled_slots = 0;
                return SettlingStatus::Settling;
            }
            let slot_skipped = state.slot != prev_slot.saturating_add(1);
            let gap_exceeded = self.config.stable_sample_gap_ns > 0
                && state.body.sample_ns - prev_ns > self.config.stable_sample_gap_ns;
            if slot_skipped || gap_exceeded {
                *settled_slots = 0;
            }
        }

        for i in 0..MAX_BODY_JOINTS {
            if ((active_mask >> i) & 1) == 0 {
                continue;
            }
            let vel = state.body.velocity_rad_per_s[i];
            if !vel.is_finite() || vel.abs() > self.config.velocity_threshold_rad_per_s {
                *settled_slots = 0;
                *last_device_slot = Some(state.slot);
                *last_sample_ns = Some(state.body.sample_ns);
                return SettlingStatus::Settling;
            }
        }

        *last_device_slot = Some(state.slot);
        *last_sample_ns = Some(state.body.sample_ns);
        *settled_slots = settled_slots.saturating_add(1);
        if *settled_slots >= self.config.required_consecutive_slots {
            self.phase = SettlingPhase::Inactive;
            SettlingStatus::Settled
        } else {
            SettlingStatus::Settling
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SettlingStatus {
    Inactive,
    AwaitingAdoption,
    Settling,
    Settled,
    TimedOut,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adopted_device(slot: u64, generation: u64, mask: u32, now_ns: u64) -> DeviceState {
        let mut d = DeviceState::fail_closed();
        d.slot = slot;
        d.safety.boot_inhibited = false;
        d.safety.output_inhibited = false;
        d.safety.unconfirmed_mask = 0;
        d.body.sample_ns = now_ns;
        d.body.valid_mask = mask;
        d.body.torque_on_mask = mask;
        d.output.slot = slot;
        d.output.output_generation = generation;
        d.output.sent_mask = mask;
        d.output.verified_mask = mask;
        d.output.unknown_mask = 0;
        d.output.dispatched_at_ns = now_ns;
        d
    }

    #[test]
    fn late_zero_reach_cannot_mask_expired_decel_deadline() {
        let mut tracker = PhysicalSettlingTracker::new();
        tracker.begin(SettlingBudget {
            active_mask: 0b1,
            decel_deadline_ns: Some(1_040),
            adoption_budget_ns: Some(40),
            settle_deadline_ns: 2_000,
            velocity_threshold_rad_per_s: 0.05,
            required_consecutive_slots: 2,
            stable_sample_gap_ns: 40,
            starts_at_zero: false,
            started_at_ns: 1_000,
        });
        assert_eq!(
            tracker.phase(),
            SettlingPhase::Decelerating {
                decel_deadline_ns: Some(1_040)
            }
        );
        // Reaching zero AT/AFTER decel_deadline_ns must NOT leave Decelerating or mask timeout.
        tracker.mark_zero_command_reached_rt(1_040);
        assert_eq!(
            tracker.phase(),
            SettlingPhase::Decelerating {
                decel_deadline_ns: Some(1_040)
            }
        );
        assert!(tracker.is_deadline_expired_rt(1_040));
        let dev = adopted_device(5, 1, 0b1, 1_040);
        assert_eq!(
            tracker.evaluate_rt(&dev, 1, 1_040),
            SettlingStatus::TimedOut
        );
        assert_eq!(tracker.phase(), SettlingPhase::Inactive);
    }

    #[test]
    fn late_adoption_cannot_mask_expired_adoption_deadline() {
        let mut tracker = PhysicalSettlingTracker::new();
        tracker.begin(SettlingBudget {
            active_mask: 0b1,
            decel_deadline_ns: None,
            adoption_budget_ns: Some(40),
            settle_deadline_ns: 2_000,
            velocity_threshold_rad_per_s: 0.05,
            required_consecutive_slots: 2,
            stable_sample_gap_ns: 40,
            starts_at_zero: true,
            started_at_ns: 1_000,
        });
        assert_eq!(
            tracker.phase(),
            SettlingPhase::AwaitingStopSend {
                adopt_deadline_ns: Some(1_040)
            }
        );
        tracker.mark_stop_frame_sent_rt(1);
        assert_eq!(
            tracker.phase(),
            SettlingPhase::AwaitingAdoption {
                sent_slot: 1,
                adopt_deadline_ns: Some(1_040),
            }
        );
        // Output finally adopted AT adoption_deadline_ns (1_040): must time out, not record adoption!
        let dev = adopted_device(2, 7, 0b1, 1_040);
        assert_eq!(
            tracker.evaluate_rt(&dev, 7, 1_040),
            SettlingStatus::TimedOut
        );
        assert_eq!(tracker.phase(), SettlingPhase::Inactive);

        // Stale path agrees on the exact same boundary.
        let mut stale_tracker = PhysicalSettlingTracker::new();
        stale_tracker.begin(SettlingBudget {
            active_mask: 0b1,
            decel_deadline_ns: None,
            adoption_budget_ns: Some(40),
            settle_deadline_ns: 2_000,
            velocity_threshold_rad_per_s: 0.05,
            required_consecutive_slots: 2,
            stable_sample_gap_ns: 40,
            starts_at_zero: true,
            started_at_ns: 1_000,
        });
        assert!(!stale_tracker.on_stale_feedback_rt(1_039));
        assert!(stale_tracker.on_stale_feedback_rt(1_040));
        assert_eq!(stale_tracker.phase(), SettlingPhase::Inactive);
    }

    #[test]
    fn algebraic_phase_transitions_through_all_five_states_to_settled() {
        let mut tracker = PhysicalSettlingTracker::new();
        assert_eq!(tracker.phase(), SettlingPhase::Inactive);
        tracker.begin(SettlingBudget {
            active_mask: 0b11,
            decel_deadline_ns: Some(1_100),
            adoption_budget_ns: Some(60),
            settle_deadline_ns: 2_000,
            velocity_threshold_rad_per_s: 0.05,
            required_consecutive_slots: 2,
            stable_sample_gap_ns: 40,
            starts_at_zero: false,
            started_at_ns: 1_000,
        });
        assert!(matches!(
            tracker.phase(),
            SettlingPhase::Decelerating {
                decel_deadline_ns: Some(1_100)
            }
        ));
        // Stop-frame send before zero reached is ignored.
        tracker.mark_stop_frame_sent_rt(10);
        assert!(matches!(
            tracker.phase(),
            SettlingPhase::Decelerating { .. }
        ));

        tracker.mark_zero_command_reached_rt(1_050);
        assert_eq!(
            tracker.phase(),
            SettlingPhase::AwaitingStopSend {
                adopt_deadline_ns: Some(1_110)
            }
        );
        tracker.mark_stop_frame_sent_rt(11);
        // Subsequent send marks do not overwrite the initial stop-frame slot.
        tracker.mark_stop_frame_sent_rt(12);
        assert_eq!(
            tracker.phase(),
            SettlingPhase::AwaitingAdoption {
                sent_slot: 11,
                adopt_deadline_ns: Some(1_110)
            }
        );

        let dev1 = adopted_device(12, 3, 0b11, 1_070);
        assert_eq!(
            tracker.evaluate_rt(&dev1, 3, 1_070),
            SettlingStatus::Settling
        );
        assert_eq!(
            tracker.phase(),
            SettlingPhase::Settling {
                sent_slot: 11,
                adopted_at_ns: 1_070,
                last_device_slot: Some(12),
                last_sample_ns: Some(1_070),
                settled_slots: 1,
            }
        );

        // Stale feedback resets settled_slots without losing adoption proof.
        assert!(!tracker.on_stale_feedback_rt(1_080));
        assert_eq!(
            tracker.phase(),
            SettlingPhase::Settling {
                sent_slot: 11,
                adopted_at_ns: 1_070,
                last_device_slot: None,
                last_sample_ns: None,
                settled_slots: 0,
            }
        );

        let dev2 = adopted_device(13, 3, 0b11, 1_090);
        assert_eq!(
            tracker.evaluate_rt(&dev2, 3, 1_090),
            SettlingStatus::Settling
        );
        let dev3 = adopted_device(14, 3, 0b11, 1_110);
        assert_eq!(
            tracker.evaluate_rt(&dev3, 3, 1_110),
            SettlingStatus::Settled
        );
        assert_eq!(tracker.phase(), SettlingPhase::Inactive);
    }

    #[test]
    fn skipped_slot_duplicate_timestamp_and_sample_gap_reset_consecutive_streak() {
        let mut tracker = PhysicalSettlingTracker::new();
        tracker.begin(SettlingBudget {
            active_mask: 0b1,
            decel_deadline_ns: None,
            adoption_budget_ns: Some(200),
            settle_deadline_ns: 5_000,
            velocity_threshold_rad_per_s: 0.05,
            required_consecutive_slots: 3,
            stable_sample_gap_ns: 40,
            starts_at_zero: true,
            started_at_ns: 1_000,
        });
        tracker.mark_stop_frame_sent_rt(9);

        // Slot 10 -> streak 1.
        assert_eq!(
            tracker.evaluate_rt(&adopted_device(10, 1, 0b1, 1_020), 1, 1_020),
            SettlingStatus::Settling
        );
        // Skipped slot 11 (jumps straight to 12) -> resets prior streak; current sample starts at 1.
        assert_eq!(
            tracker.evaluate_rt(&adopted_device(12, 1, 0b1, 1_040), 1, 1_040),
            SettlingStatus::Settling
        );
        // Slot 13 -> streak 2 (NOT Settled because slot 11 was skipped!).
        assert_eq!(
            tracker.evaluate_rt(&adopted_device(13, 1, 0b1, 1_060), 1, 1_060),
            SettlingStatus::Settling
        );
        assert!(matches!(
            tracker.phase(),
            SettlingPhase::Settling {
                settled_slots: 2,
                last_device_slot: Some(13),
                ..
            }
        ));
        // Duplicate timestamp on slot 14 resets streak to 0!
        let mut dup_ts = adopted_device(14, 1, 0b1, 1_060);
        dup_ts.output.dispatched_at_ns = 1_020;
        assert_eq!(
            tracker.evaluate_rt(&dup_ts, 1, 1_080),
            SettlingStatus::Settling
        );
        assert!(matches!(
            tracker.phase(),
            SettlingPhase::Settling {
                settled_slots: 0,
                ..
            }
        ));
        // Gap > stable_sample_gap_ns (1_120 - 1_060 = 60 > 40) restarts streak at 1.
        assert_eq!(
            tracker.evaluate_rt(&adopted_device(14, 1, 0b1, 1_120), 1, 1_120),
            SettlingStatus::Settling
        );
        assert!(matches!(
            tracker.phase(),
            SettlingPhase::Settling {
                settled_slots: 1,
                last_device_slot: Some(14),
                ..
            }
        ));
        // Consecutive slots 15 and 16 within gap complete 3-slot proof -> Settled!
        assert_eq!(
            tracker.evaluate_rt(&adopted_device(15, 1, 0b1, 1_140), 1, 1_140),
            SettlingStatus::Settling
        );
        assert_eq!(
            tracker.evaluate_rt(&adopted_device(16, 1, 0b1, 1_160), 1, 1_160),
            SettlingStatus::Settled
        );
    }
}
