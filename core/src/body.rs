// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::binding::invalid;
use onboard_hardware_sdk::joint;
use onboard_robot_control_sdk::{BodyObservation, BodyVelocity};
use serde::{Deserialize, Serialize};
use std::{
    io,
    ops::RangeInclusive,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Single latest-value port for the trusted sampler installed by the assembly.
/// Publishing takes place outside the Core cycle.
pub struct BodyFeedback {
    gravity_norm_tolerance: f64,
    last_observed: Mutex<Option<Instant>>,
    // Only withdrawal and device admission exclude each other. A newer valid
    // sample preserves the qualification of a frame already in flight.
    admission: Mutex<()>,
    epoch: AtomicU64,
    interval: PublishedInterval,
}

/// Management readers must not take the lock used by a device dispatch.
/// The publisher prepares the inactive slot before publishing its revision.
#[derive(Default)]
struct PublishedInterval {
    origin: OnceLock<Instant>,
    revision: AtomicU64,
    slots: [IntervalSlot; 2],
}

#[derive(Default)]
struct IntervalSlot {
    end_stamp: AtomicU64,
    span_ns: AtomicU64,
    angular_velocity: [AtomicU64; 3],
    gravity: [AtomicU64; 3],
    has_orientation: AtomicBool,
    orientation: [AtomicU64; 4],
}

struct PublishedSample {
    stamp: u64,
    span_ns: u64,
    angular_velocity_rad_per_s: [f64; 3],
    projected_gravity: [f64; 3],
    orientation_wxyz: Option<[f64; 4]>,
}

impl PublishedInterval {
    fn publish(&self, sample: Option<BodyObservation>) {
        let interval = sample.and_then(|sample| {
            let origin = self.origin.get_or_init(|| sample.last_observed);
            let elapsed = sample.last_observed.duration_since(*origin);
            let span = sample.last_observed.duration_since(sample.first_observed);
            Some((
                u64::try_from(elapsed.as_nanos() + 1).ok()?,
                u64::try_from(span.as_nanos()).ok()?,
            ))
        });
        let revision = self.revision.load(Ordering::Relaxed).wrapping_add(1);
        let slot = &self.slots[(revision & 1) as usize];
        let (stamp, span_ns) = interval.unwrap_or_default();
        slot.end_stamp.store(stamp, Ordering::SeqCst);
        slot.span_ns.store(span_ns, Ordering::SeqCst);
        if let Some(sample) = sample {
            for axis in 0..3 {
                slot.angular_velocity[axis].store(
                    sample.angular_velocity_rad_per_s[axis].to_bits(),
                    Ordering::SeqCst,
                );
                slot.gravity[axis]
                    .store(sample.projected_gravity[axis].to_bits(), Ordering::SeqCst);
            }
            if let Some(quat) = sample.orientation_wxyz {
                for (target, value) in slot.orientation.iter().zip(quat) {
                    target.store(value.to_bits(), Ordering::SeqCst);
                }
                slot.has_orientation.store(true, Ordering::SeqCst);
            } else {
                slot.has_orientation.store(false, Ordering::SeqCst);
            }
        }
        self.revision.store(revision, Ordering::SeqCst);
    }

    fn read_revision(&self, revision: u64) -> Option<(u64, u64)> {
        let slot = &self.slots[(revision & 1) as usize];
        let stamp = slot.end_stamp.load(Ordering::SeqCst);
        let span = slot.span_ns.load(Ordering::SeqCst);
        (self.revision.load(Ordering::SeqCst) == revision).then_some((stamp, span))
    }

    fn snapshot(&self) -> io::Result<Option<BodyObservation>> {
        // A reader may overlap a publication. Bound its work to two attempts.
        let read = || {
            let revision = self.revision.load(Ordering::SeqCst);
            let slot = &self.slots[(revision & 1) as usize];
            let angular_velocity_rad_per_s = std::array::from_fn(|axis| {
                f64::from_bits(slot.angular_velocity[axis].load(Ordering::SeqCst))
            });
            let projected_gravity = std::array::from_fn(|axis| {
                f64::from_bits(slot.gravity[axis].load(Ordering::SeqCst))
            });
            let orientation_wxyz = slot.has_orientation.load(Ordering::SeqCst).then(|| {
                std::array::from_fn(|axis| {
                    f64::from_bits(slot.orientation[axis].load(Ordering::SeqCst))
                })
            });
            let (stamp, span_ns) = self.read_revision(revision)?;
            Some(PublishedSample {
                stamp,
                span_ns,
                angular_velocity_rad_per_s,
                projected_gravity,
                orientation_wxyz,
            })
        };
        let sample = read().or_else(read).ok_or(io::ErrorKind::WouldBlock)?;
        let Some(offset) = sample.stamp.checked_sub(1) else {
            return Ok(None);
        };
        let span = Duration::from_nanos(sample.span_ns);
        let origin = self
            .origin
            .get()
            .expect("A published interval has an origin");
        let last_observed = *origin + Duration::from_nanos(offset);
        Ok(last_observed
            .checked_sub(span)
            .map(|first_observed| BodyObservation {
                angular_velocity_rad_per_s: sample.angular_velocity_rad_per_s,
                projected_gravity: sample.projected_gravity,
                orientation_wxyz: sample.orientation_wxyz,
                first_observed,
                last_observed,
            }))
    }

    fn observation(
        &self,
        max_age: Duration,
        max_span: Duration,
    ) -> io::Result<Option<(BodyObservation, Instant)>> {
        Ok(self.snapshot()?.and_then(|sample| {
            let valid_until = sample.first_observed.checked_add(max_age)?;
            let span = sample.last_observed.duration_since(sample.first_observed);
            (span <= max_span && Instant::now() <= valid_until).then_some((sample, valid_until))
        }))
    }

    fn available(&self, max_age: Duration, max_span: Duration) -> bool {
        self.observation(max_age, max_span)
            .is_ok_and(|sample| sample.is_some())
    }
}

impl BodyFeedback {
    pub fn new(gravity_norm_tolerance: f64) -> io::Result<Self> {
        if !gravity_norm_tolerance.is_finite() || !(0.0..1.0).contains(&gravity_norm_tolerance) {
            return Err(invalid("invalid projected gravity norm tolerance"));
        }
        Ok(Self {
            gravity_norm_tolerance,
            last_observed: Mutex::default(),
            admission: Mutex::default(),
            epoch: AtomicU64::new(0),
            interval: PublishedInterval::default(),
        })
    }

    /// `None` withdraws observation evidence. Invalid samples also withdraw it.
    pub fn publish(&self, sample: Option<BodyObservation>) -> io::Result<()> {
        let qualified = sample.filter(|sample| {
            let norm = sample
                .projected_gravity
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            let orientation_ok = sample.orientation_wxyz.is_none_or(|quat| {
                let qnorm = quat.iter().map(|value| value * value).sum::<f64>().sqrt();
                quat.iter().all(|value| value.is_finite()) && (qnorm - 1.0).abs() <= 0.01
            });
            sample.first_observed <= sample.last_observed
                && sample.last_observed <= Instant::now()
                && sample
                    .angular_velocity_rad_per_s
                    .iter()
                    .all(|value| value.is_finite())
                && (norm - 1.0).abs() <= self.gravity_norm_tolerance
                && orientation_ok
        });
        let mut last_observed = self.last_observed.lock().unwrap();
        let epoch = self.epoch.load(Ordering::SeqCst);
        if epoch == u64::MAX {
            return Err(io::Error::other("body observation epoch exhausted"));
        }
        if let Some(sample) = qualified
            .filter(|sample| last_observed.is_none_or(|previous| previous < sample.last_observed))
        {
            *last_observed = Some(sample.last_observed);
            self.interval.publish(Some(sample));
            return Ok(());
        }
        let _admission = self.admission.lock().unwrap();
        // Clear the snapshot before exposing the new epoch. Readers that
        // copied the old sample must still present its old epoch at dispatch.
        self.interval.publish(None);
        self.epoch.store(epoch + 1, Ordering::SeqCst);
        if sample.is_some() {
            return Err(invalid("invalid or reordered body observation"));
        }
        Ok(())
    }

    pub(super) fn available(&self, max_age: Duration, max_span: Duration) -> bool {
        self.interval.available(max_age, max_span)
    }

    pub(super) fn observation(
        &self,
        max_age: Duration,
        max_span: Duration,
    ) -> io::Result<Option<(BodyObservation, Instant)>> {
        self.interval.observation(max_age, max_span)
    }
}

/// Per-axis rate for advancing adopted nonzero manual Walk commands.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WalkAcceleration {
    pub forward_m_per_s2: f64,
    pub lateral_m_per_s2: f64,
    pub yaw_rad_per_s2: f64,
}

impl WalkAcceleration {
    pub fn is_valid(self) -> bool {
        [
            self.forward_m_per_s2,
            self.lateral_m_per_s2,
            self.yaw_rad_per_s2,
        ]
        .into_iter()
        .all(|axis| axis.is_finite() && axis > 0.0)
    }

    pub fn qualifies_for(self, bounds: [&RangeInclusive<f64>; 3]) -> bool {
        self.is_valid() && bounds.into_iter().all(|axis| axis.contains(&0.0))
    }
}

/// Bounded velocity and observation admission for a Walk reference.
pub struct WalkInput {
    pub forward_m_per_s: RangeInclusive<f64>,
    pub lateral_m_per_s: RangeInclusive<f64>,
    pub yaw_rad_per_s: RangeInclusive<f64>,
    pub manual_acceleration: Option<WalkAcceleration>,
    pub body: Arc<BodyFeedback>,
    pub max_observation_age: Duration,
    /// Maximum span across the inertial interval and the joint batch.
    pub max_observation_span: Duration,
}

/// Inertial evidence limits for a configured posture transition.
pub struct TransitionInput {
    pub body: Arc<BodyFeedback>,
    pub max_observation_age: Duration,
    pub max_observation_span: Duration,
}

impl WalkInput {
    pub(super) fn valid_limits(&self) -> bool {
        let bounds = [
            &self.forward_m_per_s,
            &self.lateral_m_per_s,
            &self.yaw_rad_per_s,
        ];
        bounds
            .into_iter()
            .all(|axis| axis.start().is_finite() && axis.end().is_finite() && !axis.is_empty())
            && self
                .manual_acceleration
                .is_none_or(|rate| rate.qualifies_for(bounds))
    }

    pub(super) fn admits(&self, velocity: BodyVelocity) -> bool {
        self.forward_m_per_s.contains(&velocity.forward_m_per_s)
            && self.lateral_m_per_s.contains(&velocity.lateral_m_per_s)
            && self.yaw_rad_per_s.contains(&velocity.yaw_rad_per_s)
    }

    pub(super) fn manual_velocity(
        &self,
        previous: BodyVelocity,
        target: BodyVelocity,
        period: Duration,
    ) -> BodyVelocity {
        let Some(rate) = self.manual_acceleration else {
            return target;
        };
        let slew = |prior: f64, next: f64, rate: f64| {
            if next == 0.0 {
                return 0.0;
            }
            let step = rate * period.as_secs_f64();
            next.clamp(prior - step, prior + step)
        };
        BodyVelocity {
            forward_m_per_s: slew(
                previous.forward_m_per_s,
                target.forward_m_per_s,
                rate.forward_m_per_s2,
            ),
            lateral_m_per_s: slew(
                previous.lateral_m_per_s,
                target.lateral_m_per_s,
                rate.lateral_m_per_s2,
            ),
            yaw_rad_per_s: slew(
                previous.yaw_rad_per_s,
                target.yaw_rad_per_s,
                rate.yaw_rad_per_s2,
            ),
        }
    }
}

impl BodyFeedback {
    pub(super) fn observe(
        &self,
        batch: &joint::Batch,
        through: Instant,
        max_age: Duration,
        max_span: Duration,
    ) -> io::Result<BodyFrame<'_>> {
        let epoch = self.epoch.load(Ordering::SeqCst);
        let sample = self
            .interval
            .snapshot()?
            .ok_or_else(|| invalid("body observation unavailable"))?;
        let valid_through = sample
            .first_observed
            .checked_add(max_age)
            .ok_or(io::ErrorKind::InvalidInput)?;
        if through < sample.first_observed || through > valid_through {
            return Err(invalid("body observation expires before adoption"));
        }
        let first = batch.started_at.min(sample.first_observed);
        let last = batch.finished_at.max(sample.last_observed);
        if last.duration_since(first) > max_span {
            return Err(invalid("body and joint observations are not coherent"));
        }
        Ok(BodyFrame {
            sample,
            source: self,
            epoch,
            valid_through,
        })
    }
}

pub struct BodyFrame<'a> {
    pub sample: BodyObservation,
    source: &'a BodyFeedback,
    epoch: u64,
    pub valid_through: Instant,
}

impl BodyFrame<'_> {
    pub fn while_available<T>(&self, action: impl FnOnce() -> T) -> Option<T> {
        let _guard = self.lock_available().ok()?;
        Some(action())
    }

    pub fn lock_available(&self) -> io::Result<impl Drop + '_> {
        let admission = self
            .source
            .admission
            .try_lock()
            .map_err(|_| io::ErrorKind::WouldBlock)?;
        if self.source.epoch.load(Ordering::SeqCst) != self.epoch
            || Instant::now() > self.valid_through
        {
            return Err(invalid("body observation withdrawn before dispatch"));
        }
        Ok(admission)
    }
}

pub(super) struct CycleFeedback<'a> {
    pub batch: Arc<joint::Batch>,
    pub body: Option<BodyFrame<'a>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healthy_publication_and_admission_do_not_exclude_each_other() {
        let body = BodyFeedback::new(0.001).unwrap();
        let now = Instant::now();
        let original = BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            orientation_wxyz: Some([1.0, 0.0, 0.0, 0.0]),
        };
        let batch = joint::Batch {
            binding: Arc::new(joint::Binding { joints: Vec::new() }),
            started_at: now,
            finished_at: now,
            samples: Vec::new(),
            synchronized: false,
        };
        let observe = || {
            body.observe(
                &batch,
                Instant::now(),
                Duration::from_secs(2),
                Duration::from_secs(2),
            )
        };
        body.publish(Some(original)).unwrap();

        // A publisher preparing the next observation leaves the last committed
        // observation available for both feedback and dispatch.
        let publishing = body.last_observed.lock().unwrap();
        let frame = observe().unwrap();
        let admission = frame.lock_available().unwrap();
        drop(publishing);

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let stamp = Instant::now();
                let refreshed = BodyObservation {
                    first_observed: stamp,
                    last_observed: stamp,
                    ..original
                };
                tx.send((body.publish(Some(refreshed)), stamp)).unwrap();
            });
            let result = rx.recv_timeout(Duration::from_secs(1));
            drop(admission);
            let (published, stamp) = result.unwrap();
            published.unwrap();
            assert_eq!(observe().unwrap().sample.last_observed, stamp);
            assert!(frame.lock_available().is_ok());
        });

        // A reordered sample withdraws qualification even if a later valid
        // publication has made this source available again.
        assert!(body.publish(Some(original)).is_err());
        assert!(observe().is_err());
        let stamp = Instant::now();
        body.publish(Some(BodyObservation {
            first_observed: stamp,
            last_observed: stamp,
            ..original
        }))
        .unwrap();
        assert!(frame.lock_available().is_err());
        assert!(observe().unwrap().lock_available().is_ok());
    }

    #[test]
    fn status_reads_only_a_committed_observation_interval() {
        let view = PublishedInterval::default();
        let now = Instant::now();
        let mut sample = BodyObservation {
            first_observed: now - Duration::from_millis(3),
            last_observed: now - Duration::from_millis(2),
            angular_velocity_rad_per_s: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            orientation_wxyz: None,
        };
        let available = || view.available(Duration::from_secs(10), Duration::from_millis(5));
        view.publish(Some(sample));
        let first = view.revision.load(Ordering::SeqCst);
        let inactive = &view.slots[((first + 1) & 1) as usize];
        inactive.span_ns.store(u64::MAX, Ordering::SeqCst);
        assert!(available());
        sample.last_observed += Duration::from_millis(1);
        view.publish(Some(sample));
        assert_eq!(view.read_revision(first), None);
        assert!(available());
        let second = view.revision.load(Ordering::SeqCst);
        sample.last_observed = now;
        view.publish(Some(sample));
        assert_eq!(view.read_revision(second), None);
        assert!(available());
        view.publish(None);
        assert!(!available());
    }
}
