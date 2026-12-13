// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::gimbal::GimbalBodyReadback;
use crate::{
    BodyFeedback, Core, DeviceBinding, Mode, binding::FeedbackRequirement, device::Device,
    grant::OperationInFlight, invalid, session::peer_uid,
};
use onboard_hardware_sdk::{
    gimbal::{GimbalStatus, PitchReference},
    joint,
};
use onboard_robot_control_sdk::{
    BodyFeedbackSample, BodyObservation, DeviceTransaction, GimbalBodyJoints, GimbalEstimate,
    GimbalPitchReference, JointObservation, Observation, Operation, Outcome, StandbyFeedbackSample,
    send_observation,
};
use std::{
    collections::VecDeque,
    io::{self, Read, Write},
    num::NonZeroUsize,
    os::unix::net::UnixStream,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const FEEDBACK: u8 = 1;
const RECEIPTS: u8 = 2;
const BODY_FEEDBACK: u8 = 4;
const STANDBY_FEEDBACK: u8 = 8;

pub(super) struct BodySource {
    source: Arc<BodyFeedback>,
    max_age: Duration,
    max_span: Duration,
}

impl BodySource {
    pub(super) fn new(
        source: Arc<BodyFeedback>,
        max_age: Duration,
        max_span: Duration,
    ) -> io::Result<Self> {
        if max_age.is_zero() || max_span.is_zero() || Instant::now().checked_add(max_age).is_none()
        {
            return Err(invalid("invalid body observation limits"));
        }
        Ok(Self {
            source,
            max_age,
            max_span,
        })
    }

    pub(super) fn bind(modes: &[Mode]) -> io::Result<Self> {
        let mut sources = modes.iter().filter_map(Mode::body);
        let (source, mut max_age, mut max_span) = sources
            .next()
            .ok_or_else(|| invalid("body observation requires a bound locomotion source"))?;
        for (next, age, span) in sources {
            if !Arc::ptr_eq(source, next) {
                return Err(invalid(
                    "body observation requires one bound locomotion source",
                ));
            }
            max_age = max_age.min(age);
            max_span = max_span.min(span);
        }
        Ok(Self {
            source: Arc::clone(source),
            max_age,
            max_span,
        })
    }

    pub(super) fn available(&self) -> bool {
        self.source.available(self.max_age, self.max_span)
    }

    fn observation(&self) -> io::Result<Option<(BodyObservation, Instant)>> {
        self.source.observation(self.max_age, self.max_span)
    }
}

/// The assembly authorizes the connected UID to read the selected whole streams
/// of this binding until disconnect or withdrawal of `active`.
pub struct ObservationPermit {
    pub uid: u32,
    pub binding: String,
    pub feedback: bool,
    pub receipts: bool,
    pub body_feedback: bool,
    pub standby_feedback: bool,
    pub active: Mutex<bool>,
    pub capacity: NonZeroUsize,
    pub check_period: Duration,
}

impl ObservationPermit {
    /// Withdraw this endpoint's permit, ordering the change with its sends.
    pub fn revoke(&self) {
        *self.active.lock().unwrap() = false;
    }
}

struct ObservationWriter<'a> {
    socket: &'a mut UnixStream,
    permit: &'a ObservationPermit,
}

impl Write for ObservationWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let active = self.permit.active.lock().unwrap();
        if !*active {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        // Hold the endpoint permit for exactly one nonblocking write.
        self.socket.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) struct Feed {
    readers: Box<[Reader]>,
    standby: Mutex<Option<StandbyBatch>>,
}

#[derive(Clone)]
struct StandbyBatch {
    revision: u64,
    valid_until: Instant,
    batch: Arc<joint::Batch>,
}

const SEQ_MASK: u64 = (1u64 << 48) - 1;

#[derive(Default)]
struct Reader {
    /// Packs `(session_epoch << 8) | event_mask` so producers detect slot reuse.
    state: AtomicU64,
    /// Packs `(session_epoch << 48) | (next_sequence & SEQ_MASK)`.
    next: AtomicU64,
    queue: Mutex<Option<Queue>>,
    readable: Condvar,
}

struct Queue {
    limit: usize,
    events: VecDeque<(u64, Event)>,
}

struct Receipt {
    source: String,
    operation: Operation,
    reported_at: Instant,
    outcome: Outcome,
}

#[derive(Clone, Copy)]
pub(super) enum FeedbackSource {
    Transaction(DeviceTransaction),
    Teaching { grant: u64, sample_index: u64 },
}

enum Event {
    Feedback(FeedbackSource, Arc<joint::Batch>),
    TeachingEnded {
        grant: u64,
        ended_at: Instant,
        required_samples: u64,
    },
    Gimbal {
        grant: u64,
        status: Arc<GimbalStatus>,
        body_joints_supported: Option<bool>,
        body_source: Option<GimbalBodyReadback>,
    },
    Body,
    Standby,
    Receipt(Arc<Receipt>),
}

impl Feed {
    pub fn new(capacity: usize) -> io::Result<Self> {
        let mut readers = Vec::new();
        readers
            .try_reserve_exact(capacity)
            .map_err(io::Error::other)?;
        readers.resize_with(capacity, Reader::default);
        Ok(Self {
            readers: readers.into_boxed_slice(),
            standby: Mutex::default(),
        })
    }

    pub fn feedback(&self, source: FeedbackSource, batch: &Arc<joint::Batch>) {
        for reader in &self.readers {
            reader.post(FEEDBACK, || {
                Some(Event::Feedback(source, Arc::clone(batch)))
            });
        }
    }

    pub(super) fn teaching_feedback(&self, grant: u64, sample_index: u64, batch: joint::Batch) {
        let source = FeedbackSource::Teaching {
            grant,
            sample_index,
        };
        self.post_shared_feedback(batch, |batch| Event::Feedback(source, batch));
    }

    pub(super) fn teaching_ended(&self, grant: u64, ended_at: Instant, required_samples: u64) {
        for reader in &self.readers {
            reader.post(FEEDBACK, || {
                Some(Event::TeachingEnded {
                    grant,
                    ended_at,
                    required_samples,
                })
            });
        }
    }

    pub fn receives_receipts(&self) -> bool {
        self.readers
            .iter()
            .any(|reader| (reader.state.load(Ordering::Acquire) as u8) & RECEIPTS != 0)
    }

    pub fn gimbal(
        &self,
        grant: u64,
        status: GimbalStatus,
        body_joints_supported: Option<bool>,
        body_source: Option<GimbalBodyReadback>,
    ) {
        self.post_shared_feedback(status, |status| Event::Gimbal {
            grant,
            status,
            body_joints_supported,
            body_source: body_source.clone(),
        });
    }

    fn post_shared_feedback<T>(&self, value: T, event: impl Fn(Arc<T>) -> Event) {
        let mut value = Some(value);
        let mut shared = None;
        for reader in &self.readers {
            reader.post(FEEDBACK, || {
                let shared = shared.get_or_insert_with(|| Arc::new(value.take().unwrap()));
                Some(event(Arc::clone(shared)))
            });
        }
    }

    pub fn receipt(&self, saved: Option<(String, Operation, Outcome)>) {
        let receipt = saved.map(|(source, operation, outcome)| {
            Arc::new(Receipt {
                source,
                operation,
                reported_at: Instant::now(),
                outcome,
            })
        });
        for reader in &self.readers {
            reader.post(RECEIPTS, || {
                receipt
                    .as_ref()
                    .map(|value| Event::Receipt(Arc::clone(value)))
            });
        }
    }
}

impl Reader {
    fn post(&self, kind: u8, event: impl FnOnce() -> Option<Event>) -> bool {
        let state = self.state.load(Ordering::Acquire);
        if (state as u8) & kind == 0 {
            return false;
        }
        // Publish in queue order. A skipped event still consumes a sequence,
        // but only for the exact session epoch observed before try_lock.
        let queue = self.queue.try_lock();
        if self.state.load(Ordering::Acquire) != state {
            return false;
        }
        let epoch = state >> 8;
        let Ok(previous) = self
            .next
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                ((word >> 48) == epoch).then(|| {
                    let seq = word & SEQ_MASK;
                    (epoch << 48) | ((seq + 1) & SEQ_MASK)
                })
            })
        else {
            return false;
        };
        let sequence = previous & SEQ_MASK;
        if let Ok(mut queue) = queue
            && let Some(queue) = queue.as_mut()
            && queue.events.len() < queue.limit
            && let Some(event) = event()
        {
            queue.events.push_back((sequence, event));
            self.readable.notify_one();
            return true;
        }
        false
    }
}

impl<B: Device> Core<B> {
    /// Refresh the shared read-only Body view. The host calls this from one sampler.
    pub fn poll_standby_feedback(&self, budget: Duration) {
        let sample = self.read_standby_feedback(budget).ok();
        *self.feed.standby.lock().unwrap() = sample;
    }

    fn read_standby_feedback(&self, budget: Duration) -> io::Result<StandbyBatch> {
        if !self
            .feed
            .readers
            .iter()
            .any(|reader| (reader.state.load(Ordering::Acquire) as u8) & STANDBY_FEEDBACK != 0)
        {
            return Err(io::ErrorKind::NotConnected.into());
        }
        let DeviceBinding::Body(body) = &self.binding.config.device else {
            return Err(io::ErrorKind::Unsupported.into());
        };
        let mut device = self
            .ordinary
            .try_lock()
            .map_err(|_| io::ErrorKind::WouldBlock)?;
        let revision = {
            let mut gate = self.gate.lock().unwrap();
            let revision = gate.standby_revision().ok_or(io::ErrorKind::WouldBlock)?;
            gate.operations += 1;
            revision
        };
        let _in_flight = OperationInFlight(&self.gate);
        let started = Instant::now();
        let end = started
            .checked_add(budget.min(body.max_feedback_age))
            .ok_or(io::ErrorKind::InvalidInput)?;
        let batch = device.read_standby_feedback(end)?;
        let valid_until = batch
            .started_at
            .checked_add(body.max_feedback_age)
            .ok_or(io::ErrorKind::InvalidInput)?;
        if Instant::now() >= end || batch.started_at < started {
            return Err(io::ErrorKind::TimedOut.into());
        }
        body.samples(
            &self.joints,
            &batch,
            false,
            Some(started),
            FeedbackRequirement::TorqueOff,
            |_| true,
        )?;
        if self.gate.lock().unwrap().standby_revision() != Some(revision) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(StandbyBatch {
            revision,
            valid_until,
            batch: Arc::new(batch),
        })
    }

    fn standby_sample(&self, stream_started: Instant) -> Option<StandbyBatch> {
        let gate = self.gate.lock().unwrap();
        let revision = gate.standby_revision()?;
        let sample = self.feed.standby.lock().unwrap();
        sample
            .as_ref()
            .filter(|sample| {
                sample.revision == revision
                    && sample.batch.started_at >= stream_started
                    && Instant::now() < sample.valid_until
            })
            .cloned()
    }

    /// Withdraw an endpoint's permit and wake idle observation sessions.
    pub fn revoke_observation(&self, permit: &ObservationPermit) {
        permit.revoke();
        for reader in &self.feed.readers {
            let _queue = reader.queue.lock().unwrap();
            reader.readable.notify_all();
        }
    }

    /// Serve one connection on an assembly-owned observation socket. Each
    /// admitted reader has its own permit, bounded queue and sequence coverage.
    pub fn serve_observations(
        &self,
        mut socket: UnixStream,
        permit: &ObservationPermit,
    ) -> io::Result<()> {
        let standby = permit.standby_feedback;
        let mask = (u8::from(permit.feedback) * FEEDBACK)
            | (u8::from(permit.receipts) * RECEIPTS)
            | (u8::from(permit.body_feedback) * BODY_FEEDBACK)
            | (u8::from(standby) * STANDBY_FEEDBACK);
        if mask == 0 || permit.check_period.is_zero() {
            return Err(invalid("invalid observation configuration"));
        }
        if peer_uid(&socket)? != permit.uid
            || permit.binding != self.binding.config.identity
            || !*permit.active.lock().unwrap()
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let body = if permit.body_feedback {
            Some(
                self.body_observations
                    .as_ref()
                    .ok_or_else(|| invalid("the Body did not open a body observation stream"))?,
            )
        } else {
            None
        };
        socket.set_nonblocking(true)?;
        let (reader, mut queue) = self
            .feed
            .readers
            .iter()
            .find_map(|reader| {
                if (reader.state.load(Ordering::Acquire) as u8) != 0 {
                    return None;
                }
                let queue = reader.queue.lock().unwrap();
                queue.is_none().then_some((reader, queue))
            })
            .ok_or(io::ErrorKind::AlreadyExists)?;
        let prev_epoch = (reader.state.load(Ordering::Acquire) >> 8) as u16;
        let epoch = u64::from(prev_epoch.wrapping_add(1).max(1));
        let next_sequence = reader.next.load(Ordering::Acquire) & SEQ_MASK;
        reader
            .next
            .store((epoch << 48) | next_sequence, Ordering::Release);
        let limit = permit.capacity.get();
        let mut events = VecDeque::new();
        events.try_reserve_exact(limit).map_err(io::Error::other)?;
        *queue = Some(Queue { limit, events });
        reader
            .state
            .store((epoch << 8) | u64::from(mask), Ordering::Release);
        drop(queue);

        let mut writer = ObservationWriter {
            socket: &mut socket,
            permit,
        };
        let result = (|| {
            let stream_started = Instant::now();
            send_observation(
                &mut writer,
                &Observation::Started {
                    binding: self.binding.config.identity.clone(),
                    started_at: self.stamp(stream_started)?,
                    next_sequence,
                },
            )?;
            let mut last_body_check: Option<Instant> = None;
            // The outer option distinguishes an initial read from a withdrawal.
            let mut previous_body = None;
            let mut body_pending = false;
            let mut previous_standby = None;
            let mut standby_pending = false;
            loop {
                let now = Instant::now();
                if !*permit.active.lock().unwrap() {
                    return Ok(());
                }
                match writer.socket.read(&mut [0]) {
                    Ok(0) => return Ok(()),
                    Ok(_) => return Err(invalid("unexpected input on observation socket")),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
                if let Some(source) = body
                    && last_body_check.is_none_or(|last| {
                        now.saturating_duration_since(last) >= permit.check_period
                    })
                {
                    last_body_check = Some(now);
                    if !body_pending && let Ok(sample) = source.observation() {
                        let latest = Some(sample.map(|(sample, _)| sample.last_observed));
                        if latest != previous_body {
                            body_pending = reader.post(BODY_FEEDBACK, || Some(Event::Body));
                        }
                    }
                }
                if standby && !standby_pending {
                    let latest = Some(
                        self.standby_sample(stream_started)
                            .map(|value| value.batch.finished_at),
                    );
                    if latest != previous_standby {
                        standby_pending = reader.post(STANDBY_FEEDBACK, || Some(Event::Standby));
                    }
                }
                let wait = last_body_check.map_or(permit.check_period, |last| {
                    permit.check_period.saturating_sub(last.elapsed())
                });
                let next = {
                    let queue = reader.queue.lock().unwrap();
                    let (mut queue, _) = reader
                        .readable
                        .wait_timeout_while(queue, wait, |queue| {
                            queue.as_ref().unwrap().events.is_empty()
                                && *permit.active.lock().unwrap()
                        })
                        .unwrap();
                    queue.as_mut().unwrap().events.pop_front()
                };
                let Some((sequence, event)) = next else {
                    continue;
                };
                let frame = if matches!(event, Event::Body) {
                    body_pending = false;
                    let current = body.expect("qualified body source").observation();
                    previous_body = current
                        .as_ref()
                        .ok()
                        .map(|sample| sample.map(|(sample, _)| sample.last_observed));
                    self.body_observation(sequence, current.unwrap_or(None))?
                } else if matches!(event, Event::Standby) {
                    standby_pending = false;
                    let sample = self.standby_sample(stream_started);
                    previous_standby = Some(sample.as_ref().map(|sample| sample.batch.finished_at));
                    self.standby_observation(sequence, sample)?
                } else {
                    self.observation(sequence, event)?
                };
                send_observation(&mut writer, &frame)?;
            }
        })();
        let mut queue = reader.queue.lock().unwrap();
        let closed_state = reader.state.load(Ordering::Acquire) & !0xff;
        reader.state.store(closed_state, Ordering::Release);
        let old = queue.take();
        drop(queue);
        drop(old);
        result
    }

    fn observation(&self, sequence: u64, event: Event) -> io::Result<Observation> {
        match event {
            Event::Feedback(source, batch) => {
                let samples = self.joint_observations(&batch)?;
                let started_at = self.stamp(batch.started_at)?;
                let finished_at = self.stamp(batch.finished_at)?;
                let synchronized = batch.synchronized;
                Ok(match source {
                    FeedbackSource::Transaction(transaction) => Observation::Feedback {
                        sequence,
                        transaction,
                        samples,
                        synchronized,
                        started_at,
                        finished_at,
                    },
                    FeedbackSource::Teaching {
                        grant,
                        sample_index,
                    } => Observation::TeachingFeedback {
                        sequence,
                        binding: self.binding.config.identity.clone(),
                        grant,
                        sample_index,
                        samples,
                        synchronized,
                        started_at,
                        finished_at,
                    },
                })
            }
            Event::Standby => unreachable!("standby events require a fresh view at send time"),
            event => self.other_observation(sequence, event),
        }
    }

    fn joint_observations(
        &self,
        batch: &joint::Batch,
    ) -> io::Result<Vec<(u8, Option<String>, JointObservation)>> {
        let mut samples = Vec::with_capacity(batch.samples.len());
        for (index, (id, data)) in batch.samples.iter().enumerate() {
            let joint = batch
                .binding
                .joints
                .get(index)
                .filter(|joint| joint.id == *id)
                .or_else(|| batch.binding.joints.iter().find(|joint| joint.id == *id))
                .map(|joint| joint.name.clone());
            let value = match data {
                Ok(f) => JointObservation::Measured {
                    first_observed_at: self.stamp(f.first_observed_at)?,
                    last_observed_at: self.stamp(f.last_observed_at)?,
                    position_rad: f.position_rad,
                    velocity_rad_per_s: f.velocity_rad_per_s,
                    torque_enabled: f.torque_enabled,
                    torque_verified_at: f
                        .torque_verified_at
                        .map(|at| self.stamp(at))
                        .transpose()?,
                    alarm: f.alarm,
                    current_a: f.current_a,
                    voltage_v: f.voltage_v,
                    temperature_c: f.temperature_c,
                    status_flags: f.status_flags,
                },
                Err(f) => JointObservation::Fault {
                    kind: format!("{:?}", f.kind),
                    detail: f.detail.clone(),
                },
            };
            samples.push((*id, joint, value));
        }
        Ok(samples)
    }

    fn standby_observation(
        &self,
        sequence: u64,
        sample: Option<StandbyBatch>,
    ) -> io::Result<Observation> {
        let sample = sample
            .map(|sample| {
                Ok::<_, io::Error>(StandbyFeedbackSample {
                    started_at: self.stamp(sample.batch.started_at)?,
                    finished_at: self.stamp(sample.batch.finished_at)?,
                    valid_until: self.stamp(sample.valid_until)?,
                    synchronized: sample.batch.synchronized,
                    samples: self.joint_observations(&sample.batch)?,
                })
            })
            .transpose()?;
        Ok(Observation::StandbyFeedback {
            sequence,
            binding: self.binding.config.identity.clone(),
            sample,
        })
    }

    fn other_observation(&self, sequence: u64, event: Event) -> io::Result<Observation> {
        match event {
            Event::Feedback(..) | Event::Standby => {
                unreachable!("joint feedback is handled separately")
            }
            Event::Gimbal {
                grant,
                status,
                body_joints_supported,
                body_source,
            } => {
                let estimate = status.attitude.map(|attitude| GimbalEstimate {
                    yaw_deg: attitude.yaw_deg,
                    pitch_deg: attitude.pitch_deg,
                    yaw_rate_deg_per_s: attitude.yaw_rate_deg_per_s,
                    // CalibrationAlignment omits explicit command-center reference.
                    pitch_reference: match attitude.pitch_reference {
                        PitchReference::CalibrationAlignment => None,
                        PitchReference::CommandCenter => Some(GimbalPitchReference::CommandCenter),
                    },
                });
                let body_joints = status
                    .body_joints
                    .filter(|joints| Instant::now() < joints.source_valid_until)
                    .filter(|_| {
                        body_source
                            .as_ref()
                            .is_some_and(GimbalBodyReadback::current)
                    })
                    .map(|joints| {
                        Ok::<_, io::Error>(GimbalBodyJoints {
                            roll_deg: joints.roll_deg,
                            roll_rate_deg_per_s: joints.roll_rate_deg_per_s,
                            yaw_target_deg: joints.yaw_target_deg,
                            pitch_target_deg: joints.pitch_target_deg,
                            roll_target_deg: joints.roll_target_deg,
                            valid_until: self.stamp(joints.source_valid_until)?,
                        })
                    })
                    .transpose()?;
                Ok(Observation::GimbalFeedback {
                    sequence,
                    grant,
                    device_generation: status.generation.get(),
                    device_frame_sequence: status.frame_sequence,
                    observed_at: self.stamp(status.received_at)?,
                    state: status.state,
                    active_axis: status.active_axis,
                    calibrated_mask: status.calibrated_mask,
                    fault: status.fault,
                    uptime_ms: status.uptime_ms,
                    last_request_sequence: status.last_request_sequence,
                    estimate,
                    body_joints_supported,
                    body_joints,
                })
            }
            Event::Body => unreachable!("body observations are sampled at send time"),
            Event::TeachingEnded {
                grant,
                ended_at,
                required_samples,
            } => Ok(Observation::TeachingEnded {
                sequence,
                binding: self.binding.config.identity.clone(),
                grant,
                ended_at: self.stamp(ended_at)?,
                required_samples,
            }),
            Event::Receipt(receipt) => Ok(Observation::Receipt {
                sequence,
                source: receipt.source.clone(),
                operation: receipt.operation,
                outcome: receipt.outcome.clone(),
                reported_at: self.stamp(receipt.reported_at)?,
            }),
        }
    }

    fn body_observation(
        &self,
        sequence: u64,
        sample: Option<(BodyObservation, Instant)>,
    ) -> io::Result<Observation> {
        let sample = sample
            .map(|(sample, valid_until)| {
                Ok::<_, io::Error>(BodyFeedbackSample {
                    first_observed_at: self.stamp(sample.first_observed)?,
                    last_observed_at: self.stamp(sample.last_observed)?,
                    valid_until: self.stamp(valid_until)?,
                    angular_velocity_rad_per_s: sample.angular_velocity_rad_per_s,
                    projected_gravity: sample.projected_gravity,
                    orientation_wxyz: sample.orientation_wxyz,
                })
            })
            .transpose()?;
        Ok(Observation::BodyFeedback {
            sequence,
            binding: self.binding.config.identity.clone(),
            sample,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_robot_control_sdk::OperationKind;

    #[test]
    fn a_queued_body_notification_does_not_retain_a_withdrawn_sample() {
        let source = BodySource {
            source: Arc::new(BodyFeedback::new(0.01).unwrap()),
            max_age: Duration::from_secs(1),
            max_span: Duration::from_millis(50),
        };
        let now = Instant::now();
        source
            .source
            .publish(Some(BodyObservation {
                first_observed: now,
                last_observed: now,
                angular_velocity_rad_per_s: [0.2, 0.0, 0.0],
                projected_gravity: [0.0, 0.0, -1.0],
                orientation_wxyz: None,
            }))
            .unwrap();
        let reader = Reader::default();
        reader.next.store(1u64 << 48, Ordering::Release);
        reader.state.store(
            (1u64 << 8) | u64::from(RECEIPTS | BODY_FEEDBACK),
            Ordering::Release,
        );
        *reader.queue.lock().unwrap() = Some(Queue {
            limit: 2,
            events: VecDeque::with_capacity(2),
        });
        assert!(
            reader.post(RECEIPTS, || Some(Event::Receipt(Arc::new(Receipt {
                source: "original".into(),
                operation: Operation {
                    kind: OperationKind::Acquire,
                    number: 1
                },
                reported_at: now,
                outcome: Outcome::Pending,
            }))))
        );
        let (_, valid_until) = source.observation().unwrap().unwrap();
        assert!(reader.post(BODY_FEEDBACK, || Some(Event::Body)));
        source.source.publish(None).unwrap();
        let mut queue = reader.queue.lock().unwrap();
        let events = &mut queue.as_mut().unwrap().events;
        assert!(matches!(events.pop_front(), Some((0, Event::Receipt(_)))));
        assert!(matches!(events.pop_front(), Some((1, Event::Body))));
        assert!(Instant::now() < valid_until);
        assert!(source.observation().unwrap().is_none());
    }
}
