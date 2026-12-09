// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Frozen v1 local motion-evidence Protobuf wire contract served by simulation Control.

use prost::{Message, Oneof};
use std::io::{self, Read, Write};

pub const VERSION: u32 = 1;
const MAX_FRAME_BYTES: usize = 1024 * 1024;

#[derive(Clone, PartialEq, Eq, Message)]
pub struct Binding {
    #[prost(string, tag = "1")]
    pub id: String,
    #[prost(uint64, tag = "2")]
    pub generation: u64,
    #[prost(string, tag = "3")]
    pub role: String,
    #[prost(string, tag = "4")]
    pub object: String,
    #[prost(string, tag = "5")]
    pub evidence_source: String,
    #[prost(uint64, tag = "6")]
    pub scope_version: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Message)]
pub struct WalkTarget {
    #[prost(sint32, tag = "1")]
    pub forward_mm_per_s: i32,
    #[prost(sint32, tag = "2")]
    pub lateral_mm_per_s: i32,
    #[prost(sint32, tag = "3")]
    pub yaw_mrad_per_s: i32,
}

#[derive(Clone, PartialEq, Message)]
pub struct WalkPlan {
    #[prost(message, optional, tag = "1")]
    pub target: Option<WalkTarget>,
    #[prost(uint64, tag = "2")]
    pub period_ms: u64,
    #[prost(uint32, tag = "3")]
    pub hold_slots: u32,
    #[prost(uint32, tag = "4")]
    pub walk_slots: u32,
    #[prost(uint32, tag = "5")]
    pub stop_slots: u32,
    #[prost(uint32, tag = "6")]
    pub settling_slots: u32,
}

#[derive(Clone, PartialEq, Eq, Message)]
pub struct EvidenceRef {
    #[prost(string, tag = "1")]
    pub id: String,
    #[prost(message, optional, tag = "2")]
    pub binding: Option<Binding>,
    #[prost(uint64, tag = "3")]
    pub sampled_at_ms: u64,
    #[prost(uint64, tag = "4")]
    pub valid_until_ms: u64,
    #[prost(string, tag = "5")]
    pub clock_epoch: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct WalkMotionSample {
    #[prost(uint64, tag = "1")]
    pub sampled_at_ns: u64,
    #[prost(double, tag = "2")]
    pub forward_position_mm: f64,
    #[prost(double, tag = "3")]
    pub planar_speed_mm_per_s: f64,
}

#[derive(Clone, PartialEq, Message)]
pub struct WalkMotion {
    #[prost(message, optional, tag = "1")]
    pub reference: Option<EvidenceRef>,
    #[prost(message, repeated, tag = "2")]
    pub samples: Vec<WalkMotionSample>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TerminalPosture {
    #[prost(message, optional, tag = "1")]
    pub reference: Option<EvidenceRef>,
    #[prost(uint64, tag = "2")]
    pub sampled_at_ns: u64,
    #[prost(uint64, tag = "3")]
    pub physics_step: u64,
    #[prost(double, optional, tag = "4")]
    pub body_height_m: Option<f64>,
    #[prost(double, repeated, tag = "5")]
    pub projected_gravity: Vec<f64>,
}

#[derive(Clone, PartialEq, Message)]
pub struct MotionBasis {
    #[prost(string, tag = "1")]
    pub machine: String,
    #[prost(string, tag = "2")]
    pub reference_frame: String,
    #[prost(string, tag = "3")]
    pub reference_point: String,
    #[prost(string, tag = "4")]
    pub calibration_version: String,
    #[prost(bytes = "vec", tag = "5")]
    pub calibration_sha256: Vec<u8>,
}

#[derive(Clone, PartialEq, Message)]
pub struct MotionWindowId {
    #[prost(string, tag = "1")]
    pub run_binding: String,
    #[prost(message, optional, tag = "2")]
    pub binding: Option<Binding>,
    #[prost(uint64, tag = "3")]
    pub execution_id: u64,
    #[prost(uint64, tag = "4")]
    pub revision: u64,
    #[prost(uint64, tag = "5")]
    pub grant: u64,
    #[prost(uint64, tag = "6")]
    pub device_generation: u64,
    #[prost(uint64, tag = "7")]
    pub first_slot_request: u64,
    #[prost(string, tag = "8")]
    pub clock_epoch: String,
    #[prost(uint64, tag = "9")]
    pub started_at_ns: u64,
    #[prost(uint64, tag = "10")]
    pub period_ns: u64,
    #[prost(uint32, tag = "11")]
    pub slots: u32,
}

#[derive(Clone, PartialEq, Oneof)]
pub enum MotionMeasurement {
    #[prost(message, tag = "3")]
    Walk(WalkPlan),
    #[prost(message, tag = "5")]
    TerminalPosture(TerminalPostureRequest),
}

#[derive(Clone, Copy, PartialEq, Message)]
pub struct TerminalPostureRequest {}

#[derive(Clone, PartialEq, Message)]
pub struct MotionReply {
    #[prost(uint32, tag = "1")]
    pub version: u32,
    #[prost(message, optional, tag = "2")]
    pub window: Option<MotionWindowId>,
    #[prost(message, optional, tag = "3")]
    pub basis: Option<MotionBasis>,
    #[prost(oneof = "MotionEvidence", tags = "4, 5")]
    pub evidence: Option<MotionEvidence>,
}

#[derive(Clone, PartialEq, Oneof)]
pub enum MotionEvidence {
    #[prost(message, tag = "4")]
    Walk(WalkMotion),
    #[prost(message, tag = "5")]
    TerminalPosture(TerminalPosture),
}

pub fn write_frame<M: Message>(mut stream: impl Write, message: &M) -> io::Result<()> {
    let size = message.encoded_len();
    if size == 0 || size > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid frame length",
        ));
    }
    let mut frame = Vec::with_capacity(size + 4);
    frame.extend_from_slice(&(size as u32).to_be_bytes());
    message.encode(&mut frame).map_err(io::Error::other)?;
    stream.write_all(&frame)
}

pub fn read_frame<M: Message + Default>(mut stream: impl Read) -> io::Result<M> {
    let mut header = [0u8; 4];
    read_exact_interruptible(&mut stream, &mut header)?;
    let size = u32::from_be_bytes(header) as usize;
    if size == 0 || size > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid frame length",
        ));
    }
    let mut body = vec![0u8; size];
    read_exact_interruptible(&mut stream, &mut body)?;
    M::decode(body.as_slice()).map_err(io::Error::other)
}

fn read_exact_interruptible(stream: &mut impl Read, mut buffer: &mut [u8]) -> io::Result<()> {
    while !buffer.is_empty() {
        match stream.read(buffer) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => buffer = &mut buffer[read..],
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_roundtrip_and_v1_walk_target_wire_layout() {
        let target = WalkTarget {
            forward_mm_per_s: 100,
            lateral_mm_per_s: -20,
            yaw_mrad_per_s: 10,
        };
        assert_eq!(
            target.encode_to_vec(),
            [0x08, 0xc8, 0x01, 0x10, 0x27, 0x18, 0x14]
        );

        let reply = MotionReply {
            version: VERSION,
            window: Some(MotionWindowId {
                run_binding: "sim/1".into(),
                binding: Some(Binding {
                    id: "body".into(),
                    generation: 1,
                    role: "locomotion".into(),
                    object: "robot".into(),
                    evidence_source: "mujoco".into(),
                    scope_version: 1,
                }),
                execution_id: 7,
                revision: 1,
                grant: 2,
                device_generation: 3,
                first_slot_request: 4,
                clock_epoch: "boot-1".into(),
                started_at_ns: 100,
                period_ns: 20_000_000,
                slots: 10,
            }),
            basis: Some(MotionBasis {
                machine: "sim".into(),
                reference_frame: "world".into(),
                reference_point: "base".into(),
                calibration_version: "1".into(),
                calibration_sha256: vec![0xaa; 32],
            }),
            evidence: Some(MotionEvidence::TerminalPosture(TerminalPosture {
                reference: Some(EvidenceRef {
                    id: "mujoco:boot-1:3:4:10".into(),
                    binding: None,
                    sampled_at_ms: 50,
                    valid_until_ms: 150,
                    clock_epoch: "boot-1".into(),
                }),
                sampled_at_ns: 200,
                physics_step: 42,
                body_height_m: Some(0.62),
                projected_gravity: vec![0.0, 0.0, -1.0],
            })),
        };
        let mut wire = Vec::new();
        write_frame(&mut wire, &reply).unwrap();
        let len = u32::from_be_bytes(wire[..4].try_into().unwrap()) as usize;
        assert_eq!(len, wire.len() - 4);
        let decoded: MotionReply = read_frame(wire.as_slice()).unwrap();
        assert_eq!(decoded, reply);
    }

    #[test]
    fn zero_length_and_oversized_frames_are_rejected() {
        let zero = 0u32.to_be_bytes();
        assert_eq!(
            read_frame::<MotionReply>(zero.as_slice())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        let huge = ((MAX_FRAME_BYTES + 1) as u32).to_be_bytes();
        assert_eq!(
            read_frame::<MotionReply>(huge.as_slice())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }
}
