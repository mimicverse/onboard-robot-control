// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::protocol::{
    ExecutionBinding, Management, ManagementReport, Observation, Outcome, Request,
};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    io::{self, Read, Write},
    os::unix::net::UnixStream,
    path::Path,
};

const VERSION: u8 = 1;
/// Wire limit for one locally framed request or reply, including its version byte.
const MAX_FRAME: usize = 1 << 20;
/// The maximum JSON payload of one SDK request, excluding its wire version byte.
pub const MAX_REQUEST_JSON_BYTES: usize = MAX_FRAME - 1;

fn encode<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    let payload = serde_json::to_vec(value)?;
    if payload.len() >= MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "frame exceeds wire limit",
        ));
    }
    Ok(payload)
}

fn write_payload(socket: &mut impl Write, payload: &[u8]) -> io::Result<()> {
    let size = payload.len() + 1;
    socket.write_all(&(size as u32).to_be_bytes())?;
    socket.write_all(&[VERSION])?;
    socket.write_all(payload)
}

fn send<T: Serialize>(socket: &mut impl Write, value: &T) -> io::Result<()> {
    write_payload(socket, &encode(value)?)
}

fn read_frame<T: DeserializeOwned>(socket: &mut impl Read) -> io::Result<Option<T>> {
    let mut size = [0; 4];
    let received = loop {
        match socket.read(&mut size) {
            Ok(0) => return Ok(None),
            Ok(count) => break count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    };
    socket.read_exact(&mut size[received..])?;
    let size = u32::from_be_bytes(size) as usize;
    if !(2..=MAX_FRAME).contains(&size) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid frame length",
        ));
    }
    let mut version = [0];
    socket.read_exact(&mut version)?;
    if version[0] != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported wire version",
        ));
    }
    let mut body = vec![0; size - 1];
    socket.read_exact(&mut body)?;
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn receive<T: DeserializeOwned>(socket: &mut impl Read) -> io::Result<T> {
    read_frame(socket)?.ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
}

/// A validated request ready to send on a caller-owned control connection.
pub struct RequestFrame(Vec<u8>);

impl RequestFrame {
    /// Encode and check the wire size before entering the caller's send boundary.
    pub fn encode(request: &Request) -> io::Result<Self> {
        encode(request).map(Self)
    }

    /// Write one complete request. The writer supplies its local I/O deadline.
    /// Close the connection after a write error, which can leave a partial frame.
    pub fn write_to(self, writer: &mut impl Write) -> io::Result<()> {
        write_payload(writer, &self.0)
    }
}

/// Read the reply to the outstanding request using the caller's deadline.
/// Close the connection after a read error.
pub fn read_outcome(reader: &mut impl Read) -> io::Result<Outcome> {
    receive(reader)
}

/// Read one framed request on a provider-owned, authenticated connection.
pub fn read_request(reader: &mut impl Read) -> io::Result<Request> {
    receive(reader)
}

/// Write one outcome using the provider's I/O boundary. An error may leave a partial frame.
pub fn write_outcome(writer: &mut impl Write, outcome: &Outcome) -> io::Result<()> {
    send(writer, outcome)
}

/// Read an observation using the caller's deadline and cancellation if needed.
/// Only EOF before the frame starts returns `None`. Other read errors can
/// leave the frame incomplete. A terminal cancellation must use an error
/// other than `Interrupted`, which is retried like an interrupted syscall.
pub fn read_observation(reader: &mut impl Read) -> io::Result<Option<Observation>> {
    read_frame(reader)
}

/// Process one request on a connection whose peer has already been authenticated by the service.
pub fn respond(
    socket: &mut UnixStream,
    dispatch: impl FnOnce(Request) -> io::Result<Outcome>,
) -> io::Result<()> {
    let request = read_request(socket)?;
    write_outcome(socket, &dispatch(request)?)
}

/// Bind and acknowledge the execution bootstrap for an authenticated Skill Runtime.
pub fn accept_execution_binding<T>(
    socket: &mut UnixStream,
    bind: impl FnOnce(ExecutionBinding) -> io::Result<T>,
) -> io::Result<T> {
    let session = bind(receive(socket)?)?;
    send(socket, &())?;
    Ok(session)
}

/// Process a request from the authenticated local service supervisor.
pub fn respond_management(
    socket: &mut UnixStream,
    dispatch: impl FnOnce(Management) -> io::Result<ManagementReport>,
) -> io::Result<()> {
    let request = receive(socket)?;
    send(socket, &dispatch(request)?)
}

/// Send one frame on an observation connection already authorized by the provider.
pub fn send_observation(socket: &mut impl Write, frame: &Observation) -> io::Result<()> {
    send(socket, frame)
}

pub struct Client(UnixStream);

/// Use an already connected socket issued to this execution by its trusted host.
impl From<UnixStream> for Client {
    fn from(socket: UnixStream) -> Self {
        Self(socket)
    }
}

impl Client {
    pub fn connect(endpoint: &Path) -> io::Result<Self> {
        UnixStream::connect(endpoint).map(Self::from)
    }
    /// Bind an already connected socket to the original execution context.
    /// Callers may install their local I/O budget before the handshake.
    pub fn bind_execution(
        mut socket: UnixStream,
        execution: &ExecutionBinding,
    ) -> io::Result<Self> {
        send(&mut socket, execution)?;
        receive::<()>(&mut socket)?;
        Ok(socket.into())
    }
    pub fn call(&mut self, request: &Request) -> io::Result<Outcome> {
        self.send_request(request)?;
        self.read_outcome()
    }
    pub fn send_request(&mut self, request: &Request) -> io::Result<()> {
        RequestFrame::encode(request)?.write_to(&mut self.0)
    }
    pub fn read_outcome(&mut self) -> io::Result<Outcome> {
        read_outcome(&mut self.0)
    }
    pub fn set_read_timeout(&self, timeout: Option<std::time::Duration>) -> io::Result<()> {
        self.0.set_read_timeout(timeout)
    }
    pub fn set_write_timeout(&self, timeout: Option<std::time::Duration>) -> io::Result<()> {
        self.0.set_write_timeout(timeout)
    }
    pub fn into_stream(self) -> UnixStream {
        self.0
    }
    pub fn manage(&mut self, request: Management) -> io::Result<ManagementReport> {
        send(&mut self.0, &request)?;
        receive(&mut self.0)
    }

    /// Read a frame from the observation endpoint. EOF leaves the tail unknown.
    pub fn next_observation(&mut self) -> io::Result<Observation> {
        receive(&mut self.0)
    }
}
