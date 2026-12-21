// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! `hal_rt` v1 `Hello` handshake verification over the shared [`SeqPacketStream`] transport.

pub use onboard_hardware_sdk::hal_rt::HelloSessionBinding as HalSessionBinding;
pub use onboard_hardware_sdk::transport::{SeqPacketListener, SeqPacketStream};
use onboard_hardware_sdk::{
    hal_rt::{HAL_RT_PROTOCOL_VERSION, HalRtChannel, HalRtFrame, HelloReq, HelloResp, PeerRole},
    transport::{FramedTransport, PeerCredentialTransport},
};
use std::{
    io,
    path::Path,
    thread,
    time::{Duration, Instant},
};

/// Bound handshake digests required to open a `ControlCore` session with the HAL daemon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HalHandshakeIdentity {
    pub client_boot_id: u128,
    pub requested_capabilities: u64,
    pub platform_digest: [u8; 32],
    pub approval_digest: [u8; 32],
    pub catalog_generation: u64,
}

impl HalHandshakeIdentity {
    /// Builds the wire [`HelloReq`] bound to this `ControlCore` handshake identity.
    pub const fn to_hello_req(&self) -> HelloReq {
        HelloReq {
            protocol_version: HAL_RT_PROTOCOL_VERSION,
            role: PeerRole::ControlCore,
            client_boot_id: self.client_boot_id,
            requested_capabilities: self.requested_capabilities,
            platform_digest: self.platform_digest,
            approval_digest: self.approval_digest,
            catalog_generation: self.catalog_generation,
        }
    }
}

/// Connects to `hal-rt.sock` and verifies kernel `SO_PEERCRED` peer UID fail-closed via
/// [`PeerCredentialTransport::verify_peer_uid`] before exchanging any domain handshake.
pub fn connect_hal_verified(path: &Path, expected_hal_uid: u32) -> io::Result<SeqPacketStream> {
    let stream = SeqPacketStream::connect(path)?;
    let _ = stream.verify_peer_uid(expected_hal_uid)?;
    Ok(stream)
}

/// Connects to `hal-rt.sock` with bounded retry on cold-startup `NotFound` (`ENOENT`) and
/// `ConnectionRefused` (`ECONNREFUSED`), failing immediately on any non-transient error
/// (e.g. `PermissionDenied` from `/dev/*` or `SO_PEERCRED` UID mismatch).
pub fn connect_hal_verified_with_retry(
    path: &Path,
    expected_hal_uid: u32,
    timeout: Duration,
    backoff: Duration,
    should_abort: impl Fn() -> bool,
) -> io::Result<SeqPacketStream> {
    let deadline = Instant::now() + timeout;
    loop {
        match connect_hal_verified(path, expected_hal_uid) {
            Ok(stream) => return Ok(stream),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                ) && !should_abort() =>
            {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(err);
                }
                thread::sleep(backoff.min(remaining));
            }
            Err(err) => return Err(err),
        }
    }
}

/// Sends `HelloReq` and returns the raw `HelloResp` before acceptance verification so callers
/// can inspect `HelloResp.outcome` when negotiating optional capabilities.
pub fn perform_hal_hello_raw<T: FramedTransport>(
    channel: &mut HalRtChannel<T>,
    identity: &HalHandshakeIdentity,
) -> io::Result<HelloResp> {
    let req = identity.to_hello_req();
    channel.send_frame(&HalRtFrame::HelloReq(req))?;
    match channel.recv_frame()? {
        HalRtFrame::HelloResp(resp) => Ok(resp),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected handshake response from HAL daemon",
        )),
    }
}

/// Executes the strict `v0.6.0` `Hello` handshake over any [`HalRtChannel`], binding all
/// release and hardware digests to the returned `connection_epoch`.
pub fn perform_hal_hello<T: FramedTransport>(
    channel: &mut HalRtChannel<T>,
    identity: &HalHandshakeIdentity,
) -> io::Result<HalSessionBinding> {
    let resp = perform_hal_hello_raw(channel, identity)?;
    verify_hello_resp(identity, &resp)
}

/// Verifies that `HelloResp` strictly correlates with `identity` via [`HelloResp::verify_against`],
/// enforcing every bound release/hardware digest and bidirectional `HAL_CAP_SIMULATION` isolation.
pub fn verify_hello_resp(
    identity: &HalHandshakeIdentity,
    resp: &HelloResp,
) -> io::Result<HalSessionBinding> {
    let req = identity.to_hello_req();
    let session = resp.verify_against(&req).map_err(|reason| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "HAL handshake rejected ({reason}; outcome={:?})",
                resp.outcome
            ),
        )
    })?;
    Ok(*session)
}
