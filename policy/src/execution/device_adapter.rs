// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Zero-allocation HAL [`DeviceState`] -> SDK observation adapters shared by `robot-core` and
//! simulation companions (`BodyObservation` and [`DeviceJointFeedbackView`]).

use onboard_hardware_sdk::hal_rt::{DeviceState, MAX_BODY_JOINTS};
use onboard_robot_control_sdk::{BodyObservation, JointFeedback, Sample};

/// Builds a stack [`BodyObservation`] from the latest HAL [`DeviceState`] (zero allocations).
pub fn body_observation_from_device(device: &DeviceState) -> BodyObservation {
    BodyObservation {
        angular_velocity_rad_per_s: [
            f64::from(device.imu.angular_velocity_rad_per_s[0]),
            f64::from(device.imu.angular_velocity_rad_per_s[1]),
            f64::from(device.imu.angular_velocity_rad_per_s[2]),
        ],
        projected_gravity: [
            f64::from(device.imu.projected_gravity[0]),
            f64::from(device.imu.projected_gravity[1]),
            f64::from(device.imu.projected_gravity[2]),
        ],
        orientation_wxyz: Some([
            f64::from(device.imu.orientation_xyzw[3]),
            f64::from(device.imu.orientation_xyzw[0]),
            f64::from(device.imu.orientation_xyzw[1]),
            f64::from(device.imu.orientation_xyzw[2]),
        ]),
        first_observed_ns: device.imu.sample_start_ns,
        last_observed_ns: device.imu.sample_end_ns,
    }
}

/// Zero-allocation stack view adapting HAL [`DeviceState`] body feedback to SDK [`JointFeedback`].
#[derive(Clone, Copy)]
pub struct DeviceJointFeedbackView<'a, S: AsRef<str> = String> {
    names: &'a [S],
    device: &'a DeviceState,
    count: usize,
}

impl<'a, S: AsRef<str>> DeviceJointFeedbackView<'a, S> {
    /// Creates a stack view covering `count` body joints named by `names` in HAL assembly order.
    pub const fn new(names: &'a [S], device: &'a DeviceState, count: usize) -> Self {
        Self {
            names,
            device,
            count,
        }
    }
}

impl<'a, S: AsRef<str>> JointFeedback for DeviceJointFeedbackView<'a, S> {
    fn joint_count(&self) -> usize {
        self.count
    }

    fn sample(&self, index: usize) -> Option<Sample<'_>> {
        if index >= self.count || index >= self.names.len() || index >= MAX_BODY_JOINTS {
            return None;
        }
        if ((self.device.body.valid_mask >> index) & 1) == 0
            || ((self.device.body.position_invalid_mask >> index) & 1) != 0
        {
            return None;
        }
        Some(Sample {
            joint: self.names[index].as_ref(),
            position_rad: f64::from(self.device.body.position_rad[index]),
            velocity_rad_per_s: Some(f64::from(self.device.body.velocity_rad_per_s[index])),
            first_observed_ns: self.device.body.sample_ns,
            last_observed_ns: self.device.body.sample_ns,
        })
    }
}
