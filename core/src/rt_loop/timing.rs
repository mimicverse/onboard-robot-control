// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation rolling latency and jitter tracker for the 50 Hz RT control loop.

use onboard_hardware_sdk::hal_rt::DeviceState;
use onboard_robot_control_sdk::RtTimingSnapshot;

/// Single source of truth for body joint feedback freshness across `tick_rt` and `StartPolicy`
/// admission: requires a non-zero, non-future sample strictly within `adopt_budget_ns`.
#[inline]
pub(super) const fn is_body_feedback_fresh(
    device: &DeviceState,
    now_ns: u64,
    adopt_budget_ns: u64,
) -> bool {
    device.body.sample_ns > 0
        && device.body.sample_ns <= now_ns
        && now_ns < device.body.sample_ns.saturating_add(adopt_budget_ns)
}

/// Single source of truth for IMU observation freshness across policy startup admission:
/// requires a valid, consistent, non-future sample window strictly within `max_age_ns`.
#[inline]
pub(super) const fn is_imu_fresh(device: &DeviceState, now_ns: u64, max_age_ns: u64) -> bool {
    device.imu.valid
        && device.imu.sample_end_ns > 0
        && device.imu.sample_start_ns <= device.imu.sample_end_ns
        && device.imu.sample_end_ns <= now_ns
        && now_ns < device.imu.sample_end_ns.saturating_add(max_age_ns)
}

/// Fixed rolling window length (64 ticks = 1.28 s at 50 Hz) stored strictly inline on the stack.
const WINDOW: usize = 64;

#[derive(Clone, Copy, Debug)]
struct MaxRing {
    samples: [u32; WINDOW],
    head: usize,
    len: usize,
    last: u32,
}

impl Default for MaxRing {
    fn default() -> Self {
        Self {
            samples: [0; WINDOW],
            head: 0,
            len: 0,
            last: 0,
        }
    }
}

impl MaxRing {
    #[inline]
    fn push(&mut self, value: u32) {
        self.samples[self.head] = value;
        self.head = (self.head + 1) % WINDOW;
        if self.len < WINDOW {
            self.len += 1;
        }
        self.last = value;
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn max(&self) -> u32 {
        let mut best = 0u32;
        let mut i = 0usize;
        while i < self.len {
            if self.samples[i] > best {
                best = self.samples[i];
            }
            i += 1;
        }
        best
    }

    #[inline]
    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.last = 0;
    }
}

#[inline]
fn ns_to_us_sat(ns: u64) -> u32 {
    (ns / 1_000).min(u64::from(u32::MAX)) as u32
}

/// Strictly zero-allocation RT loop, sensor-age, bus-read, and ORT inference latency tracker.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RtTimingTracker {
    prev_tick_ns: u64,
    period: MaxRing,
    jitter: MaxRing,
    compute: MaxRing,
    policy_infer: MaxRing,
    imu_age: MaxRing,
    last_body_ipc_age_us: u32,
    last_body_bus_read_us: Option<u32>,
    last_imu_span_us: Option<u32>,
    last_gimbal_age_us: Option<u32>,
    inference_misses: u64,
    initialized: bool,
}

impl RtTimingTracker {
    /// Records pre-compute tick arrival, period/jitter, and sensor freshness at `now_ns`.
    #[inline]
    pub(super) fn on_tick_start(
        &mut self,
        device: &DeviceState,
        now_ns: u64,
        nominal_period_ns: u64,
    ) {
        self.initialized = true;
        if self.prev_tick_ns > 0 && now_ns >= self.prev_tick_ns {
            let dt_ns = now_ns - self.prev_tick_ns;
            self.period.push(ns_to_us_sat(dt_ns));
            self.jitter
                .push(ns_to_us_sat(dt_ns.abs_diff(nominal_period_ns)));
        }
        self.prev_tick_ns = now_ns;

        self.last_body_ipc_age_us = if device.body.sample_ns > 0 && now_ns >= device.body.sample_ns
        {
            ns_to_us_sat(now_ns - device.body.sample_ns)
        } else {
            0
        };

        let max_bus_span_ns = nominal_period_ns.saturating_mul(2);
        self.last_body_bus_read_us = if device.body.torque_on_mask != 0
            && device.output.dispatched_at_ns > 0
            && device.body.sample_ns >= device.output.dispatched_at_ns
        {
            let span_ns = device.body.sample_ns - device.output.dispatched_at_ns;
            (span_ns <= max_bus_span_ns).then(|| ns_to_us_sat(span_ns))
        } else {
            None
        };

        if device.imu.valid
            && device.imu.sample_start_ns > 0
            && device.imu.sample_end_ns >= device.imu.sample_start_ns
        {
            let span_ns = device.imu.sample_end_ns - device.imu.sample_start_ns;
            let midpoint_ns = device.imu.sample_start_ns.saturating_add(span_ns / 2);
            self.last_imu_span_us = Some(ns_to_us_sat(span_ns));
            if now_ns >= midpoint_ns {
                self.imu_age.push(ns_to_us_sat(now_ns - midpoint_ns));
            }
        } else {
            self.last_imu_span_us = None;
            self.imu_age.clear();
        }

        self.last_gimbal_age_us =
            if device.gimbal.sample_ns > 0 && now_ns >= device.gimbal.sample_ns {
                Some(ns_to_us_sat(now_ns - device.gimbal.sample_ns))
            } else {
                None
            };
    }

    /// Records active policy ORT inference duration in nanoseconds (`None` clears rolling policy window).
    #[inline]
    pub(super) fn record_policy_infer(&mut self, duration_ns: Option<u64>) {
        match duration_ns {
            Some(ns) => self.policy_infer.push(ns_to_us_sat(ns)),
            None => self.policy_infer.clear(),
        }
    }

    /// Records end-of-tick compute duration and cumulative miss counters.
    #[inline]
    pub(super) fn on_tick_finish(&mut self, compute_ns: u64, inference_missed: bool) {
        self.compute.push(ns_to_us_sat(compute_ns));
        if inference_missed {
            self.inference_misses = self.inference_misses.saturating_add(1);
        }
    }

    /// Builds a fixed-size `Copy` [`RtTimingSnapshot`] (`None` prior to first RT tick).
    #[inline]
    pub(super) fn snapshot(&self, congestion_drops: u64) -> Option<RtTimingSnapshot> {
        if !self.initialized {
            return None;
        }
        Some(RtTimingSnapshot {
            period_us: self.period.last,
            period_max_us: self.period.max(),
            jitter_max_us: self.jitter.max(),
            rt_compute_us: self.compute.last,
            rt_compute_max_us: self.compute.max(),
            policy_infer_us: (!self.policy_infer.is_empty()).then_some(self.policy_infer.last),
            policy_infer_max_us: (!self.policy_infer.is_empty()).then_some(self.policy_infer.max()),
            body_ipc_age_us: self.last_body_ipc_age_us,
            body_bus_read_us: self.last_body_bus_read_us,
            imu_age_us: (!self.imu_age.is_empty()).then_some(self.imu_age.last),
            imu_age_max_us: (!self.imu_age.is_empty()).then_some(self.imu_age.max()),
            imu_span_us: self.last_imu_span_us,
            gimbal_age_us: self.last_gimbal_age_us,
            inference_misses: self.inference_misses,
            congestion_drops,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_and_imu_freshness_ssot_enforces_strict_bounds() {
        let now = 1_000_000_000u64;
        let budget = 19_000_000u64;
        let mut dev = DeviceState::fail_closed();

        // Zero timestamps are stale.
        assert!(!is_body_feedback_fresh(&dev, now, budget));
        assert!(!is_imu_fresh(&dev, now, budget));

        // Exact now_ns and budget - 1 are fresh; exact budget and future are stale.
        dev.body.sample_ns = now;
        assert!(is_body_feedback_fresh(&dev, now, budget));
        dev.body.sample_ns = now - budget + 1;
        assert!(is_body_feedback_fresh(&dev, now, budget));
        dev.body.sample_ns = now - budget;
        assert!(!is_body_feedback_fresh(&dev, now, budget));
        dev.body.sample_ns = now + 1;
        assert!(!is_body_feedback_fresh(&dev, now, budget));

        // IMU requires valid=true, sample_start_ns <= sample_end_ns <= now, and age < budget.
        dev.imu.valid = true;
        dev.imu.sample_start_ns = now;
        dev.imu.sample_end_ns = now;
        assert!(is_imu_fresh(&dev, now, budget));

        dev.imu.sample_end_ns = now - budget + 1;
        dev.imu.sample_start_ns = dev.imu.sample_end_ns - 1_000_000;
        assert!(is_imu_fresh(&dev, now, budget));

        dev.imu.sample_end_ns = now - budget;
        dev.imu.sample_start_ns = dev.imu.sample_end_ns - 1_000_000;
        assert!(!is_imu_fresh(&dev, now, budget));

        dev.imu.sample_end_ns = now + 1;
        dev.imu.sample_start_ns = now;
        assert!(!is_imu_fresh(&dev, now, budget));

        dev.imu.sample_start_ns = now;
        dev.imu.sample_end_ns = now - 1;
        assert!(!is_imu_fresh(&dev, now, budget));

        dev.imu.sample_start_ns = now;
        dev.imu.sample_end_ns = now;
        dev.imu.valid = false;
        assert!(!is_imu_fresh(&dev, now, budget));
    }
}
