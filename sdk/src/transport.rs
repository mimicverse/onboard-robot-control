// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Bounded length-prefixed `control.sock` framing and `SO_PEERCRED` verification.

#[cfg(feature = "json-rpc")]
use crate::protocol::{
    CONTROL_PROTOCOL_VERSION, ControlRequest, ControlResponse, MAX_CONTROL_FRAME_BYTES,
};
use onboard_hardware_sdk::transport::{is_forbidden_unix_socket_path, peer_credentials_from_fd};
#[cfg(feature = "json-rpc")]
use serde::{Serialize, de::DeserializeOwned};
#[cfg(feature = "json-rpc")]
use std::io::{Read, Write};
use std::{io, os::unix::net::UnixStream, path::Path, time::Duration};

/// Fixed wire header size for `control.sock` JSON frames (`magic[2] + version[2] + len[4]`).
#[cfg(feature = "json-rpc")]
pub const CONTROL_FRAME_HEADER_BYTES: usize = 8;

/// Wire magic bytes for `control.sock` JSON frames.
#[cfg(feature = "json-rpc")]
pub const CONTROL_FRAME_MAGIC: [u8; 2] = *b"RC";

/// Verified UNIX peer identity read from kernel `SO_PEERCRED` (re-exported SSOT from HWI).
pub use onboard_hardware_sdk::transport::PeerCredentials as PeerIdentity;

/// Reads kernel-verified `SO_PEERCRED` from a connected `UnixStream` via the shared HWI SSOT.
pub fn peer_identity(stream: &UnixStream) -> io::Result<PeerIdentity> {
    peer_credentials_from_fd(stream)
}

fn reject_dev_socket_path(path: &Path) -> io::Result<()> {
    if is_forbidden_unix_socket_path(&path.to_string_lossy()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "control.sock forbids /dev/* paths",
        ));
    }
    Ok(())
}

/// Connects to `control.sock` with `/dev/*` path rejection, explicit bounded read/write timeouts,
/// and optional kernel `SO_PEERCRED` peer UID verification, returning the verified `UnixStream`.
pub fn connect_verified_stream(
    path: &Path,
    expected_uid: Option<u32>,
    timeout: Duration,
) -> io::Result<UnixStream> {
    reject_dev_socket_path(path)?;
    let stream = UnixStream::connect(path)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    if let Some(uid) = expected_uid {
        let cred = peer_identity(&stream)?;
        if cred.uid != uid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "control.sock peer UID {} does not match expected core UID {uid}",
                    cred.uid
                ),
            ));
        }
    }
    Ok(stream)
}

/// Encodes one versioned, bounded JSON frame into caller-owned reusable `scratch` without
/// performing any I/O (shared SSOT used by both blocking clients and non-blocking servers).
#[cfg(feature = "json-rpc")]
pub fn encode_json_frame_into<T: Serialize>(scratch: &mut Vec<u8>, value: &T) -> io::Result<()> {
    scratch.clear();
    scratch.extend_from_slice(&[0u8; CONTROL_FRAME_HEADER_BYTES]);
    serde_json::to_writer(&mut *scratch, value)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
    let payload_len = scratch.len().saturating_sub(CONTROL_FRAME_HEADER_BYTES);
    if payload_len == 0 || payload_len > MAX_CONTROL_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "control.sock frame exceeds MAX_CONTROL_FRAME_BYTES",
        ));
    }
    let len_u32 = u32::try_from(payload_len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame length overflow"))?;
    scratch[0..2].copy_from_slice(&CONTROL_FRAME_MAGIC);
    scratch[2..4].copy_from_slice(&CONTROL_PROTOCOL_VERSION.to_le_bytes());
    scratch[4..8].copy_from_slice(&len_u32.to_le_bytes());
    Ok(())
}

/// Validates a fixed `control.sock` frame header and returns its bounded payload byte length.
#[cfg(feature = "json-rpc")]
pub fn decode_frame_header(header: &[u8; CONTROL_FRAME_HEADER_BYTES]) -> io::Result<usize> {
    if header[0..2] != CONTROL_FRAME_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control.sock invalid frame magic",
        ));
    }
    let version = u16::from_le_bytes([header[2], header[3]]);
    if version != CONTROL_PROTOCOL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("incompatible control.sock protocol version {version}"),
        ));
    }
    let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if len == 0 || len > MAX_CONTROL_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control.sock frame length out of bounds",
        ));
    }
    Ok(len)
}

/// Writes one versioned, bounded JSON frame into caller-owned reusable `scratch` and flushes it
/// to `writer` in a single `write_all` call (zero per-call `BufWriter` or payload allocation in
/// steady state).
#[cfg(feature = "json-rpc")]
pub fn write_json_frame_with_buf<W: Write, T: Serialize>(
    writer: &mut W,
    scratch: &mut Vec<u8>,
    value: &T,
) -> io::Result<()> {
    encode_json_frame_into(scratch, value)?;
    writer.write_all(scratch)?;
    writer.flush()
}

/// Writes one versioned, bounded JSON frame to `writer`.
#[cfg(feature = "json-rpc")]
pub fn write_frame<T: Serialize, W: Write>(writer: &mut W, value: &T) -> io::Result<()> {
    let mut scratch = Vec::with_capacity(256);
    write_json_frame_with_buf(writer, &mut scratch, value)
}

/// Reads one versioned, bounded JSON frame from `reader` into caller-owned reusable `scratch`,
/// rejecting incompatible protocol versions and out-of-bounds frame sizes.
#[cfg(feature = "json-rpc")]
pub fn read_json_frame_with_buf<R: Read, T: DeserializeOwned>(
    reader: &mut R,
    scratch: &mut Vec<u8>,
) -> io::Result<T> {
    let mut header = [0u8; CONTROL_FRAME_HEADER_BYTES];
    reader.read_exact(&mut header)?;
    let len = decode_frame_header(&header)?;
    scratch.resize(len, 0);
    reader.read_exact(scratch)?;
    serde_json::from_slice(scratch).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

/// Reads one versioned, bounded JSON frame from `reader`, rejecting incompatible versions.
#[cfg(feature = "json-rpc")]
pub fn read_frame<T: DeserializeOwned, R: Read>(reader: &mut R) -> io::Result<T> {
    let mut scratch = Vec::new();
    read_json_frame_with_buf(reader, &mut scratch)
}

/// Thin synchronous JSON-RPC client for `control.sock` with reusable steady-state frame buffers.
#[cfg(feature = "json-rpc")]
pub struct ControlClient {
    stream: UnixStream,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
}

#[cfg(feature = "json-rpc")]
impl ControlClient {
    pub fn connect(path: &Path) -> io::Result<Self> {
        reject_dev_socket_path(path)?;
        Ok(Self::from_stream(UnixStream::connect(path)?))
    }

    pub fn from_stream(stream: UnixStream) -> Self {
        Self {
            stream,
            tx_buf: Vec::with_capacity(512),
            rx_buf: Vec::with_capacity(512),
        }
    }

    pub fn call(&mut self, request: &ControlRequest) -> io::Result<ControlResponse> {
        write_json_frame_with_buf(&mut self.stream, &mut self.tx_buf, request)?;
        read_json_frame_with_buf(&mut self.stream, &mut self.rx_buf)
    }

    pub fn send(&mut self, request: &ControlRequest) -> io::Result<()> {
        write_json_frame_with_buf(&mut self.stream, &mut self.tx_buf, request)
    }

    pub fn recv(&mut self) -> io::Result<ControlResponse> {
        read_json_frame_with_buf(&mut self.stream, &mut self.rx_buf)
    }
}
