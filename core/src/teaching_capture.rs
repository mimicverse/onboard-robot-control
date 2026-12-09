// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    Core,
    binding::FeedbackRequirement,
    grant::{Gate, Owner},
};
use onboard_hardware_sdk::joint::Control as JointControl;
use std::{
    sync::{Arc, TryLockError},
    thread,
    time::{Duration, Instant},
};

pub(super) fn required_samples(
    first: Instant,
    until: Instant,
    closed: Instant,
    period: Duration,
) -> u64 {
    let span = closed.min(until).saturating_duration_since(first);
    span.as_nanos()
        .div_ceil(period.as_nanos())
        .min(u128::from(u64::MAX)) as u64
}

impl<B: JointControl + Send + 'static> Core<B> {
    pub(super) fn capture_teaching(
        self: Arc<Self>,
        owner: Owner,
        mut tick: Instant,
        until: Instant,
        period: Duration,
        read_budget: Duration,
    ) {
        let mut sample_index = 0u64;
        while tick < until {
            let wait = tick.saturating_duration_since(Instant::now());
            if !wait.is_zero() {
                if owner
                    .expiration
                    .as_ref()
                    .is_some_and(|timer| timer.cancelled())
                {
                    break;
                }
                thread::park_timeout(wait);
                continue;
            }
            let Some(next) = tick.checked_add(period) else {
                break;
            };
            let Some(deadline) = tick.checked_add(read_budget).map(|at| at.min(until)) else {
                break;
            };
            let index = sample_index;
            sample_index += 1;
            tick = next;

            let Ok(mut body) = self.ordinary.try_lock() else {
                continue;
            };
            match self.gate.try_lock() {
                Ok(gate)
                    if gate.admitting
                        && matches!(&gate.phase, Gate::Open(current) if current.same_generation(&owner)) =>
                    {}
                Err(TryLockError::WouldBlock) => continue,
                _ => break,
            }
            let started = Instant::now();
            if started >= deadline {
                drop(body);
                let _ = self.close_at(&owner, None, deadline);
                break;
            }
            // Holding the physical owner stops a subsequent grant from
            // starting between this qualification and the unscoped read.
            let sampled = body.read(deadline);
            drop(body);
            let Ok(batch) = sampled else {
                let _ = self.close_at(&owner, None, deadline.min(Instant::now()));
                break;
            };
            let mode = &self.binding.config.modes[owner.mode];
            if Instant::now() >= deadline
                || self
                    .binding
                    .config
                    .body()
                    .samples(
                        &self.joints,
                        &batch,
                        mode.body_mode().synchronized_feedback,
                        Some(started),
                        FeedbackRequirement::TorqueOff,
                        |_| true,
                    )
                    .is_err()
            {
                let _ = self.close_at(&owner, None, deadline.min(Instant::now()));
                break;
            }
            match self.gate.try_lock() {
                Ok(gate)
                    if gate.admitting
                        && matches!(&gate.phase, Gate::Open(current) if current.same_generation(&owner)) =>
                {
                    self.feed.teaching_feedback(owner.grant, index, batch);
                }
                Err(TryLockError::WouldBlock) => continue,
                _ => break,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_ends_before_the_first_close_or_expiry() {
        let first = Instant::now();
        let period = Duration::from_millis(500);
        let expiry = first + period * 2;
        assert_eq!(required_samples(first, expiry, expiry, period), 2);
        assert_eq!(
            required_samples(first, expiry, expiry + period * 3, period),
            2
        );
        assert_eq!(required_samples(first, expiry, first + period, period), 1);
        assert_eq!(
            required_samples(
                first,
                expiry,
                first + period + Duration::from_nanos(1),
                period
            ),
            2
        );
        assert_eq!(required_samples(first, expiry, first, period), 0);
    }
}
