// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_hardware_sdk::{Adoption, Transmission, joint::Receipt as JointReceipt};
use onboard_robot_control_sdk::BootTime;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::PathBuf,
};

use crate::plant::{Plant, Sample};

pub const CAPACITY: usize = 4096;

pub struct SubstepTrace {
    path: PathBuf,
    binding: String,
    scene_sha256: String,
    initial_pose_sha256: String,
    axes: Vec<(u8, String)>,
    confirmed: Vec<Confirmation>,
}

#[derive(Serialize)]
struct Confirmation {
    generation: u64,
    request: u64,
    adopted_at: BootTime,
    feedback: Feedback,
}

#[derive(Serialize)]
struct Feedback {
    step: u64,
    sampled_ns: u64,
    angular_velocity_rad_s: [f64; 3],
    projected_gravity: [f64; 3],
    encoder_position_rad: [f64; 23],
    encoder_velocity_rad_s: [f64; 23],
}

#[derive(Serialize)]
struct Report<'a> {
    schema_version: u8,
    binding: String,
    control_sha256: String,
    scene_sha256: String,
    initial_pose_sha256: String,
    body_axes: Vec<(u8, String)>,
    confirmed: Vec<Confirmation>,
    physical: &'a RawValue,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PhysicalShape<'a> {
    capacity: usize,
    #[serde(rename = "overflow")]
    _overflow: bool,
    #[serde(borrow)]
    cycles: Vec<&'a RawValue>,
    #[serde(borrow, default)]
    handoff_steps: Vec<&'a RawValue>,
}

fn physical_payload(json: &str) -> io::Result<&RawValue> {
    let physical: &RawValue = serde_json::from_str(json).map_err(io::Error::other)?;
    // Serde structs can also accept sequences. The published payload is an object.
    if !physical.get().starts_with('{') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "The MuJoCo substep trace must be a JSON object",
        ));
    }
    let shape: PhysicalShape<'_> =
        serde_json::from_str(physical.get()).map_err(io::Error::other)?;
    if shape.capacity != CAPACITY
        || shape.cycles.len() > shape.capacity
        || shape.handoff_steps.len() > shape.capacity
        || shape
            .cycles
            .iter()
            .chain(&shape.handoff_steps)
            .any(|cycle| !cycle.get().starts_with('{'))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid MuJoCo substep trace layout",
        ));
    }
    Ok(physical)
}

impl SubstepTrace {
    pub fn new(
        path: PathBuf,
        binding: String,
        scene_sha256: String,
        initial_pose_sha256: String,
        axes: Vec<(u8, String)>,
    ) -> io::Result<Self> {
        if !path.is_absolute() || path.symlink_metadata().is_ok() || axes.len() != 23 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The substep trace requires an unused absolute file path and 23 body axes",
            ));
        }
        Ok(Self {
            path,
            binding,
            scene_sha256,
            initial_pose_sha256,
            axes,
            confirmed: Vec::with_capacity(CAPACITY),
        })
    }

    pub fn confirm(&mut self, receipt: &JointReceipt, adopted_at: BootTime, sample: &Sample) {
        if self.confirmed.len() == CAPACITY || receipt.axes.len() != self.axes.len() {
            return;
        }
        let observed = receipt.axes[0].observed_at;
        if !receipt.axes.iter().zip(&self.axes).all(|(axis, (id, _))| {
            axis.id == *id
                && axis.transmission == Transmission::Sent
                && axis.adoption == Adoption::Adopted
                && axis.observed_at == observed
        }) {
            return;
        }
        let (positions, velocities) = sample.joint_feedback();
        let (Some(positions), Some(velocities)) = (positions.get(..23), velocities.get(..23))
        else {
            return;
        };
        self.confirmed.push(Confirmation {
            generation: receipt.transaction.generation.get(),
            request: receipt.transaction.request.get(),
            adopted_at,
            feedback: Feedback {
                step: sample.pose.step,
                sampled_ns: sample.ns,
                angular_velocity_rad_s: sample.angular_velocity,
                projected_gravity: sample.gravity,
                encoder_position_rad: positions.try_into().expect("23 body axes"),
                encoder_velocity_rad_s: velocities.try_into().expect("23 body axes"),
            },
        });
    }

    pub fn finish(self, plant: &Plant) -> io::Result<()> {
        let physical_json = plant.target_trace_json()?;
        // Preserve the original decimal tokens from the physics owner.
        let physical = physical_payload(&physical_json)?;
        let executable = fs::read("/proc/self/exe")?;
        let report_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(self.path)?;
        let mut output = BufWriter::new(report_file);
        let report = Report {
            schema_version: 1,
            binding: self.binding,
            control_sha256: format!("{:x}", Sha256::digest(executable)),
            scene_sha256: self.scene_sha256,
            initial_pose_sha256: self.initial_pose_sha256,
            body_axes: self.axes,
            confirmed: self.confirmed,
            physical,
        };
        serde_json::to_writer(&mut output, &report).map_err(io::Error::other)?;
        output.flush()
    }
}
