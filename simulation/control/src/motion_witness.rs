// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::motion_wire::{MotionMeasurement, MotionWindowId};
use onboard_robot_control_sdk::monotonic_ns;
use parking_lot::Mutex;
use prost::Message;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{io, sync::Arc, time::Instant};

use crate::plant::Sample;

pub(crate) const CHUNK: u32 = 16;
pub(crate) const STOP_SAMPLES: usize = 256;

#[derive(Message)]
pub(crate) struct RequestFrame {
    #[prost(uint32, tag = "1")]
    pub version: u32,
    #[prost(message, optional, tag = "2")]
    pub window: Option<MotionWindowId>,
    #[prost(oneof = "MotionMeasurement", tags = "3, 5")]
    pub measurement: Option<MotionMeasurement>,
    #[prost(uint64, tag = "4")]
    pub deadline_ms: u64,
    #[prost(bytes = "vec", optional, tag = "6")]
    pub witness: Option<Vec<u8>>,
}

#[derive(Message)]
pub(crate) struct ReplyFrame {
    #[prost(bytes = "vec", tag = "6")]
    pub witness: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    pub run_binding: String,
    pub scene_sha256: String,
    pub clock_epoch: String,
    pub time_namespace: u64,
    pub action: Action,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Action {
    Ready,
    Prefix { grid: Grid, slot: u32 },
    Terminal { grid: Grid, adopted_slots: u32 },
    Stop { generation: u64, offset: usize },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Grid {
    pub generation: u64,
    pub first_request: u64,
    pub started_ns: u64,
    pub period_ns: u64,
    pub slots: u32,
}

struct Stop {
    generation: u64,
    started_ns: u64,
    torque_off_ns: u64,
    deadline_ns: u64,
}

#[derive(Clone)]
struct PassiveSample {
    sample: Arc<Sample>,
    used_for_stop: bool,
}

pub(crate) struct StopCapture {
    frames: Mutex<StopFrames>,
}

struct StopFrames {
    stop: Option<Stop>,
    samples: Vec<PassiveSample>,
}

impl Default for StopCapture {
    fn default() -> Self {
        Self {
            frames: Mutex::new(StopFrames {
                stop: None,
                samples: Vec::with_capacity(STOP_SAMPLES),
            }),
        }
    }
}

impl StopCapture {
    pub fn start(&self, generation: u64, started_ns: u64, torque_off_ns: u64, deadline_ns: u64) {
        let mut frames = self.frames.lock();
        frames.samples.clear();
        frames.stop = Some(Stop {
            generation,
            started_ns,
            torque_off_ns,
            deadline_ns,
        });
    }

    pub fn record(&self, generation: u64, sample: &Arc<Sample>) {
        let mut frames = self.frames.lock();
        if frames
            .stop
            .as_ref()
            .is_some_and(|stop| stop.generation == generation)
            && frames.samples.len() < STOP_SAMPLES
        {
            frames.samples.push(PassiveSample {
                sample: Arc::clone(sample),
                used_for_stop: false,
            });
        }
    }

    pub fn mark_stop_read(&self, sample: &Arc<Sample>) {
        let mut frames = self.frames.lock();
        let Some(index) = frames
            .samples
            .first()
            .and_then(|first| sample.pose.step.checked_sub(first.sample.pose.step))
            .and_then(|offset| usize::try_from(offset).ok())
        else {
            return;
        };
        if let Some(frame) = frames.samples.get_mut(index)
            && Arc::ptr_eq(&frame.sample, sample)
        {
            frame.used_for_stop = true;
        }
    }

    pub fn page(&self, generation: u64, offset: usize, joints: &[String]) -> io::Result<Value> {
        let (started, off, deadline, last, next, truncated, page) = {
            let frames = self.frames.lock();
            let stop = frames
                .stop
                .as_ref()
                .filter(|stop| stop.generation == generation)
                .ok_or_else(|| invalid("No passive samples for this generation"))?;
            if offset > frames.samples.len() {
                return Err(invalid(
                    "The stop observation offset is outside the capture",
                ));
            }
            let end = frames.samples.len().min(offset + CHUNK as usize);
            (
                stop.started_ns,
                stop.torque_off_ns,
                stop.deadline_ns,
                frames.samples.last().map(|frame| frame.sample.ns),
                (end < frames.samples.len()).then_some(end),
                frames.samples.len() == STOP_SAMPLES,
                frames.samples[offset..end].to_vec(),
            )
        };
        let samples: Vec<_> = page
            .into_iter()
            .map(|frame| {
                let sample = frame.sample;
                let axes: Vec<_> = joints
                    .iter()
                    .zip(&sample.enabled)
                    .zip(&sample.velocities)
                    .map(|((joint, enabled), velocity)| {
                        json!({
                            "joint": joint, "torque_off": !enabled, "velocity_rad_per_s": velocity,
                        })
                    })
                    .collect();
                json!({
                    "step": sample.pose.step, "first_observed_ns": sample.ns.to_string(),
                    "last_observed_ns": sample.ns.to_string(), "used_for_stop": frame.used_for_stop,
                    "axes": axes,
                })
            })
            .collect();
        Ok(json!({
            "generation": generation.to_string(), "protection_started_ns": started.to_string(),
            "torque_off_ns": off.to_string(), "protection_deadline_ns": deadline.to_string(),
            "observed_through_ns": last.map(|ns| ns.to_string()), "samples": samples,
            "next": next, "truncated": truncated,
        }))
    }
}

pub(crate) fn deadline_ns(deadline: Instant) -> Option<u64> {
    // Both clocks use CLOCK_MONOTONIC on Linux. Reading the scalar first
    // makes the conversion conservative even if preempted between reads.
    let anchor_ns = monotonic_ns();
    let anchor = Instant::now();
    if let Some(remaining) = deadline.checked_duration_since(anchor) {
        anchor_ns.checked_add(u64::try_from(remaining.as_nanos()).ok()?)
    } else {
        let elapsed = anchor.duration_since(deadline);
        anchor_ns.checked_sub(u64::try_from(elapsed.as_nanos()).ok()?)
    }
}

pub(crate) fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
