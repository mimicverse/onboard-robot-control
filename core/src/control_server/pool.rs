// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Lean non-blocking multi-socket `poll` server pool for `control.sock`.
//!
//! Serves `robot-app`'s persistent `core`, `safety_core`, and `sampler` connections concurrently
//! without head-of-line blocking: read-only `GetSnapshot` / `GetPlatformInfo` answer immediately
//! off-RT while RT commands serialize cleanly through [`RtSharedBridge`].

use super::{
    ControlPeerPolicy, DEFAULT_CONTROL_FRAME_DEADLINE, DEFAULT_CONTROL_IDLE_TIMEOUT,
    MAX_CONTROL_CLIENTS, trim_scratch_buf,
};
use crate::{
    command_prep::{ControlQuery, NormalizedControlRequest, RtCommandReply},
    rt_bridge::{BridgeSlotCmd, CancelPendingOutcome, RtSharedBridge},
};
use onboard_robot_control_sdk::{
    CONTROL_FRAME_HEADER_BYTES, ControlErrorCode, ControlRequest, ControlResponse,
    decode_frame_header, encode_json_frame_into, peer_identity,
};
use std::{
    io::{self, Read as _, Write as _},
    os::unix::{
        io::{AsRawFd, RawFd},
        net::{UnixListener, UnixStream},
    },
    time::{Duration, Instant},
};

const INCREMENTAL_READ_CHUNK: usize = 4096;

#[allow(clippy::large_enum_variant)]
enum ClientState {
    ReadingHeader {
        header: [u8; CONTROL_FRAME_HEADER_BYTES],
        read: usize,
        started_at: Option<Instant>,
    },
    ReadingPayload {
        expected_len: usize,
        read: usize,
        started_at: Instant,
    },
    QueuedForRt {
        cmd: BridgeSlotCmd,
        deadline: Instant,
    },
    AwaitingRtReply {
        cmd_seq: u64,
        is_clear_estop: bool,
        deadline: Instant,
    },
    AwaitingClearConfirm {
        before_clear_ack_seq: u64,
        before_estop_epoch: u64,
        deadline: Instant,
    },
    WritingReply {
        written: usize,
        started_at: Instant,
    },
}

impl ClientState {
    fn initial() -> Self {
        Self::ReadingHeader {
            header: [0u8; CONTROL_FRAME_HEADER_BYTES],
            read: 0,
            started_at: None,
        }
    }

    fn io_frame_started_at(&self) -> Option<Instant> {
        match self {
            Self::ReadingHeader { started_at, .. } => *started_at,
            Self::ReadingPayload { started_at, .. } | Self::WritingReply { started_at, .. } => {
                Some(*started_at)
            }
            Self::QueuedForRt { .. }
            | Self::AwaitingRtReply { .. }
            | Self::AwaitingClearConfirm { .. } => None,
        }
    }

    fn is_idle_between_rpcs(&self) -> bool {
        matches!(
            self,
            Self::ReadingHeader {
                read: 0,
                started_at: None,
                ..
            }
        )
    }
}

enum StepOutcome {
    Pending,
    CompletedRpc,
    Close,
}

struct PersistentControlClient {
    stream: UnixStream,
    last_activity: Instant,
    state: ClientState,
    rx_buf: Vec<u8>,
    tx_buf: Vec<u8>,
}

impl PersistentControlClient {
    fn new(stream: UnixStream, now: Instant) -> Self {
        Self {
            stream,
            last_activity: now,
            state: ClientState::initial(),
            rx_buf: Vec::new(),
            tx_buf: Vec::new(),
        }
    }

    fn is_frame_expired(&self, frame_deadline: Duration, now: Instant) -> bool {
        self.state
            .io_frame_started_at()
            .is_some_and(|t0| now.saturating_duration_since(t0) >= frame_deadline)
    }

    fn begin_writing_reply(&mut self, resp: &ControlResponse, now: Instant) -> bool {
        if encode_json_frame_into(&mut self.tx_buf, resp).is_err() {
            return false;
        }
        self.state = ClientState::WritingReply {
            written: 0,
            started_at: now,
        };
        true
    }

    fn try_flush_reply(&mut self, frame_deadline: Duration, now: Instant) -> StepOutcome {
        let ClientState::WritingReply {
            written,
            started_at,
        } = &mut self.state
        else {
            return StepOutcome::Pending;
        };
        let write_start = *started_at;
        while *written < self.tx_buf.len() {
            if now.saturating_duration_since(write_start) >= frame_deadline {
                return StepOutcome::Close;
            }
            match self.stream.write(&self.tx_buf[*written..]) {
                Ok(0) => return StepOutcome::Close,
                Ok(n) => *written += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return StepOutcome::Pending,
                Err(_) => return StepOutcome::Close,
            }
        }
        trim_scratch_buf(&mut self.tx_buf);
        self.state = ClientState::initial();
        self.last_activity = now;
        StepOutcome::CompletedRpc
    }

    fn dispatch_decoded_request(
        &mut self,
        req: ControlRequest,
        bridge: &RtSharedBridge,
        clear_in_flight: bool,
        now: Instant,
    ) -> bool {
        let deadline = now + bridge.command_roundtrip_timeout();
        match bridge.normalize_request_off_rt(req) {
            Ok(NormalizedControlRequest::Query(ControlQuery::GetSnapshot)) => {
                let resp = ControlResponse::Snapshot(Box::new(bridge.latest_snapshot()));
                self.begin_writing_reply(&resp, now)
            }
            Ok(NormalizedControlRequest::Query(ControlQuery::GetPlatformInfo)) => {
                let resp = ControlResponse::PlatformInfo(Box::new(bridge.platform_info()));
                self.begin_writing_reply(&resp, now)
            }
            Ok(NormalizedControlRequest::Slot(cmd)) => {
                if matches!(cmd, BridgeSlotCmd::ClearEStop { .. }) && clear_in_flight {
                    let resp = ControlResponse::Rejected {
                        code: ControlErrorCode::SafetyInhibited,
                        message: "E-Stop clear already in flight; wait for confirmation".to_owned(),
                        current_generation: bridge.current_generation(),
                    };
                    return self.begin_writing_reply(&resp, now);
                }
                self.state = ClientState::QueuedForRt { cmd, deadline };
                true
            }
            Err(err) => {
                let resp = ControlResponse::Rejected {
                    code: err.code,
                    message: err.message,
                    current_generation: bridge.current_generation(),
                };
                self.begin_writing_reply(&resp, now)
            }
        }
    }

    fn step_io_nonblocking(
        &mut self,
        bridge: &RtSharedBridge,
        clear_in_flight: bool,
        frame_deadline: Duration,
        now: Instant,
    ) -> StepOutcome {
        if self.is_frame_expired(frame_deadline, now) {
            return StepOutcome::Close;
        }
        loop {
            match &mut self.state {
                ClientState::ReadingHeader {
                    header,
                    read,
                    started_at,
                } => {
                    while *read < CONTROL_FRAME_HEADER_BYTES {
                        match self.stream.read(&mut header[*read..]) {
                            Ok(0) => return StepOutcome::Close,
                            Ok(n) => {
                                if started_at.is_none() {
                                    *started_at = Some(now);
                                }
                                *read += n;
                                if started_at.is_some_and(|t0| {
                                    now.saturating_duration_since(t0) >= frame_deadline
                                }) {
                                    return StepOutcome::Close;
                                }
                            }
                            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                                return StepOutcome::Pending;
                            }
                            Err(_) => return StepOutcome::Close,
                        }
                    }
                    let Ok(expected_len) = decode_frame_header(header) else {
                        return StepOutcome::Close;
                    };
                    let frame_start = started_at.unwrap_or(now);
                    self.rx_buf.clear();
                    self.state = ClientState::ReadingPayload {
                        expected_len,
                        read: 0,
                        started_at: frame_start,
                    };
                }
                ClientState::ReadingPayload {
                    expected_len,
                    read,
                    started_at,
                } => {
                    let expected = *expected_len;
                    let frame_start = *started_at;
                    while *read < expected {
                        if now.saturating_duration_since(frame_start) >= frame_deadline {
                            return StepOutcome::Close;
                        }
                        let target = (*read + INCREMENTAL_READ_CHUNK).min(expected);
                        if self.rx_buf.len() < target {
                            self.rx_buf.resize(target, 0);
                        }
                        match self.stream.read(&mut self.rx_buf[*read..target]) {
                            Ok(0) => return StepOutcome::Close,
                            Ok(n) => *read += n,
                            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                                return StepOutcome::Pending;
                            }
                            Err(_) => return StepOutcome::Close,
                        }
                    }
                    let Ok(req) =
                        serde_json::from_slice::<ControlRequest>(&self.rx_buf[..expected])
                    else {
                        return StepOutcome::Close;
                    };
                    trim_scratch_buf(&mut self.rx_buf);
                    if !self.dispatch_decoded_request(req, bridge, clear_in_flight, now) {
                        return StepOutcome::Close;
                    }
                }
                ClientState::WritingReply { .. } => {
                    return self.try_flush_reply(frame_deadline, now);
                }
                ClientState::QueuedForRt { .. }
                | ClientState::AwaitingRtReply { .. }
                | ClientState::AwaitingClearConfirm { .. } => {
                    return StepOutcome::Pending;
                }
            }
        }
    }

    fn begin_rejected_reply(
        &mut self,
        code: ControlErrorCode,
        message: &str,
        current_generation: u64,
        now: Instant,
    ) -> bool {
        let resp = ControlResponse::Rejected {
            code,
            message: message.to_owned(),
            current_generation,
        };
        self.begin_writing_reply(&resp, now)
    }

    fn advance_awaiting_reply(
        &mut self,
        cmd_seq: u64,
        deadline: Instant,
        bridge: &RtSharedBridge,
        now: Instant,
    ) -> bool {
        if let Some(reply) = bridge.try_take_reply_nonblocking_off_rt(cmd_seq) {
            return apply_rt_reply(self, reply, bridge, deadline, now);
        }
        if bridge.is_rt_alive() && now < deadline {
            return true;
        }
        match bridge.cancel_pending_off_rt(cmd_seq) {
            CancelPendingOutcome::Completed(reply) => {
                apply_rt_reply(self, reply, bridge, deadline, now)
            }
            CancelPendingOutcome::CancelledBeforeClaim => {
                let (code, msg) = if !bridge.is_rt_alive() {
                    (
                        ControlErrorCode::InternalError,
                        "real-time loop is no longer running",
                    )
                } else {
                    (ControlErrorCode::Timeout, "real-time command timed out")
                };
                self.begin_rejected_reply(code, msg, bridge.current_generation(), now)
            }
            CancelPendingOutcome::ClaimedByRt => {
                let msg = if !bridge.is_rt_alive() {
                    "real-time loop exited while executing command; physical outcome unknown"
                } else {
                    "real-time command timed out while executing; physical outcome unknown"
                };
                self.begin_rejected_reply(
                    ControlErrorCode::Indeterminate,
                    msg,
                    bridge.current_generation(),
                    now,
                )
            }
        }
    }

    fn advance_clear_confirmation(
        &mut self,
        before_clear_ack_seq: u64,
        before_estop_epoch: u64,
        deadline: Instant,
        bridge: &RtSharedBridge,
        now: Instant,
    ) -> bool {
        let snap = bridge.latest_snapshot();
        let confirmed = snap.safety.clear_ack_seq > before_clear_ack_seq
            || snap.safety.estop_epoch > before_estop_epoch
            || (!snap.safety.estop_latched && snap.safety.allows_energization());
        if confirmed {
            let resp = ControlResponse::Snapshot(Box::new(snap));
            return self.begin_writing_reply(&resp, now);
        }
        if bridge.is_rt_alive() && now < deadline {
            return true;
        }
        let msg = if !bridge.is_rt_alive() {
            "real-time loop exited after dispatching E-Stop clear; physical outcome unknown"
        } else {
            "HAL E-Stop clear confirmation timed out; physical outcome unknown"
        };
        self.begin_rejected_reply(
            ControlErrorCode::Indeterminate,
            msg,
            bridge.current_generation(),
            now,
        )
    }

    fn release_resources(&mut self, bridge: &RtSharedBridge) {
        if let ClientState::AwaitingRtReply { cmd_seq, .. } = self.state {
            let _ = bridge.cancel_pending_off_rt(cmd_seq);
        }
        self.state = ClientState::initial();
    }
}

/// Bounded set of non-blocking persistent `control.sock` streams multiplexed by `control-ipc`.
pub struct ControlServerPool {
    policy: ControlPeerPolicy,
    frame_deadline: Duration,
    idle_timeout: Duration,
    max_clients: usize,
    clients: Vec<PersistentControlClient>,
    reject_tx_buf: Vec<u8>,
}

impl ControlServerPool {
    pub fn new(
        policy: ControlPeerPolicy,
        frame_deadline: Duration,
        idle_timeout: Duration,
        max_clients: usize,
    ) -> Self {
        let clamped_max = max_clients.clamp(1, MAX_CONTROL_CLIENTS);
        Self {
            policy,
            frame_deadline,
            idle_timeout,
            max_clients: clamped_max,
            clients: Vec::with_capacity(clamped_max),
            reject_tx_buf: Vec::with_capacity(256),
        }
    }

    pub fn with_defaults(policy: ControlPeerPolicy) -> Self {
        Self::new(
            policy,
            DEFAULT_CONTROL_FRAME_DEADLINE,
            DEFAULT_CONTROL_IDLE_TIMEOUT,
            MAX_CONTROL_CLIENTS,
        )
    }

    pub fn client_count(&self) -> usize {
        self.clients.len()
    }

    fn has_inflight_clear_estop(&self) -> bool {
        self.clients.iter().any(|c| {
            matches!(
                c.state,
                ClientState::QueuedForRt {
                    cmd: BridgeSlotCmd::ClearEStop { .. },
                    ..
                } | ClientState::AwaitingRtReply {
                    is_clear_estop: true,
                    ..
                } | ClientState::AwaitingClearConfirm { .. }
            )
        })
    }

    pub fn client_wants_read(&self, idx: usize) -> bool {
        self.clients.get(idx).is_some_and(|c| {
            matches!(
                c.state,
                ClientState::ReadingHeader { .. } | ClientState::ReadingPayload { .. }
            )
        })
    }

    pub fn client_wants_write(&self, idx: usize) -> bool {
        self.clients
            .get(idx)
            .is_some_and(|c| matches!(c.state, ClientState::WritingReply { .. }))
    }

    pub fn client_raw_fds(&self, out: &mut [RawFd]) -> usize {
        let count = self.clients.len().min(out.len());
        for (dst, client) in out[..count].iter_mut().zip(&self.clients[..count]) {
            *dst = client.stream.as_raw_fd();
        }
        count
    }

    fn write_unauthorized_nonblocking(
        &mut self,
        stream: &mut UnixStream,
        uid: u32,
        current_generation: u64,
    ) {
        let resp = ControlResponse::Rejected {
            code: ControlErrorCode::UnauthorizedRole,
            message: format!("unauthorized peer UID {uid}"),
            current_generation,
        };
        if encode_json_frame_into(&mut self.reject_tx_buf, &resp).is_ok() {
            let mut written = 0usize;
            while written < self.reject_tx_buf.len() {
                match stream.write(&self.reject_tx_buf[written..]) {
                    Ok(0) => break,
                    Ok(n) => written += n,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        trim_scratch_buf(&mut self.reject_tx_buf);
    }

    fn remove_clients_by_mask(&mut self, remove_mask: u32, bridge: &RtSharedBridge) {
        if remove_mask == 0 {
            return;
        }
        let mut idx = 0usize;
        self.clients.retain_mut(|client| {
            let keep = (remove_mask & (1u32 << idx)) == 0;
            idx += 1;
            if !keep {
                client.release_resources(bridge);
            }
            keep
        });
    }

    pub fn accept_pending(
        &mut self,
        listener: &UnixListener,
        bridge: &RtSharedBridge,
        now: Instant,
    ) -> usize {
        let mut accepted = 0usize;
        for _ in 0..self.max_clients {
            let mut stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(_) => break,
            };
            if stream.set_nonblocking(true).is_err() {
                continue;
            }
            let Ok(cred) = peer_identity(&stream) else {
                continue;
            };
            if !self.policy.is_authorized(cred) {
                self.write_unauthorized_nonblocking(
                    &mut stream,
                    cred.uid,
                    bridge.current_generation(),
                );
                continue;
            }
            let _ = self.sweep_idle(now);
            if self.clients.len() >= self.max_clients {
                continue;
            }
            self.clients.push(PersistentControlClient::new(stream, now));
            accepted += 1;
        }
        accepted
    }

    fn try_submit_next(&mut self, remove_mask: u32, bridge: &RtSharedBridge) {
        let rt_busy = self
            .clients
            .iter()
            .any(|c| matches!(c.state, ClientState::AwaitingRtReply { .. }));
        if rt_busy {
            return;
        }
        let _ = bridge.reclaim_completed_off_rt();
        let next_idx = self
            .clients
            .iter()
            .enumerate()
            .find(|(idx, c)| {
                (remove_mask & (1u32 << idx)) == 0
                    && matches!(
                        c.state,
                        ClientState::QueuedForRt {
                            cmd: BridgeSlotCmd::EmergencyStop { .. },
                            ..
                        }
                    )
            })
            .or_else(|| {
                self.clients.iter().enumerate().find(|(idx, c)| {
                    (remove_mask & (1u32 << idx)) == 0
                        && matches!(c.state, ClientState::QueuedForRt { .. })
                })
            })
            .map(|(idx, _)| idx);

        let Some(idx) = next_idx else {
            return;
        };
        let client = &mut self.clients[idx];
        let ClientState::QueuedForRt { cmd, deadline } =
            std::mem::replace(&mut client.state, ClientState::initial())
        else {
            return;
        };
        let is_clear_estop = matches!(cmd, BridgeSlotCmd::ClearEStop { .. });
        match bridge.try_submit_nonblocking_off_rt(cmd) {
            Ok(cmd_seq) => {
                client.state = ClientState::AwaitingRtReply {
                    cmd_seq,
                    is_clear_estop,
                    deadline,
                };
            }
            Err(returned_cmd) => {
                client.state = ClientState::QueuedForRt {
                    cmd: returned_cmd,
                    deadline,
                };
            }
        }
    }

    /// Advances all pending non-blocking RT RPCs, submits queued commands when the RT mailbox is
    /// empty (preferring `EmergencyStop` if queued), enforces deadlines, and flushes replies.
    pub fn advance_pending_rpcs(&mut self, bridge: &RtSharedBridge, now: Instant) -> usize {
        let mut remove_mask = 0u32;
        let mut served = 0usize;
        let frame_deadline = self.frame_deadline;

        for (idx, client) in self.clients.iter_mut().enumerate() {
            let ok = match client.state {
                ClientState::AwaitingRtReply {
                    cmd_seq, deadline, ..
                } => client.advance_awaiting_reply(cmd_seq, deadline, bridge, now),
                ClientState::AwaitingClearConfirm {
                    before_clear_ack_seq,
                    before_estop_epoch,
                    deadline,
                } => client.advance_clear_confirmation(
                    before_clear_ack_seq,
                    before_estop_epoch,
                    deadline,
                    bridge,
                    now,
                ),
                _ => true,
            };
            if !ok {
                remove_mask |= 1u32 << idx;
            }
        }

        for (idx, client) in self.clients.iter_mut().enumerate() {
            if let ClientState::QueuedForRt { deadline, .. } = client.state
                && (now >= deadline || !bridge.is_rt_alive())
            {
                let (code, msg) = if !bridge.is_rt_alive() {
                    (
                        ControlErrorCode::InternalError,
                        "real-time loop is no longer running",
                    )
                } else {
                    (
                        ControlErrorCode::Timeout,
                        "real-time command queue timed out",
                    )
                };
                if !client.begin_rejected_reply(code, msg, bridge.current_generation(), now) {
                    remove_mask |= 1u32 << idx;
                }
            }
        }

        self.try_submit_next(remove_mask, bridge);

        for (idx, client) in self.clients.iter_mut().enumerate() {
            if (remove_mask & (1u32 << idx)) != 0 {
                continue;
            }
            if matches!(client.state, ClientState::WritingReply { .. }) {
                match client.try_flush_reply(frame_deadline, now) {
                    StepOutcome::CompletedRpc => served += 1,
                    StepOutcome::Pending => {}
                    StepOutcome::Close => remove_mask |= 1u32 << idx,
                }
            }
        }

        self.remove_clients_by_mask(remove_mask, bridge);
        served
    }

    pub fn service_ready_mask(
        &mut self,
        ready_mask: u32,
        invalid_mask: u32,
        bridge: &RtSharedBridge,
        now: Instant,
    ) -> usize {
        let mut remove_mask = invalid_mask;
        let mut served = 0usize;
        let frame_deadline = self.frame_deadline;

        for idx in 0..self.clients.len() {
            let bit = 1u32 << idx;
            if (remove_mask & bit) != 0 || (ready_mask & bit) == 0 {
                continue;
            }
            let clear_in_flight = self.has_inflight_clear_estop();
            match self.clients[idx].step_io_nonblocking(
                bridge,
                clear_in_flight,
                frame_deadline,
                now,
            ) {
                StepOutcome::CompletedRpc => served += 1,
                StepOutcome::Pending => {}
                StepOutcome::Close => remove_mask |= bit,
            }
        }

        self.remove_clients_by_mask(remove_mask, bridge);
        served += self.advance_pending_rpcs(bridge, now);
        let _ = self.sweep_idle(now);
        served
    }

    pub fn sweep_idle(&mut self, now: Instant) -> usize {
        let before = self.clients.len();
        let idle_timeout = self.idle_timeout;
        let frame_deadline = self.frame_deadline;
        self.clients.retain(|c| {
            let idle_expired = c.state.is_idle_between_rpcs()
                && now.saturating_duration_since(c.last_activity) >= idle_timeout;
            !idle_expired && !c.is_frame_expired(frame_deadline, now)
        });
        before.saturating_sub(self.clients.len())
    }
}

/// Unified RT reply handler shared by both normal polling and deadline reaping so `ClearEStop`
/// ALWAYS enters `AwaitingClearConfirm` with the exact post-drain RT baseline and never bypasses
/// HAL confirmation.
fn apply_rt_reply(
    client: &mut PersistentControlClient,
    reply: RtCommandReply,
    bridge: &RtSharedBridge,
    deadline: Instant,
    now: Instant,
) -> bool {
    if let RtCommandReply::ClearDispatched {
        before_clear_ack_seq,
        before_estop_epoch,
        ..
    } = reply
    {
        client.state = ClientState::AwaitingClearConfirm {
            before_clear_ack_seq,
            before_estop_epoch,
            deadline,
        };
        return true;
    }
    let resp = if matches!(reply, RtCommandReply::RejectedEntryPose { .. }) {
        let info = bridge.platform_info();
        reply.into_control_response_with_joints(&info.body_joints)
    } else {
        reply.into_control_response()
    };
    client.begin_writing_reply(&resp, now)
}

#[cfg(test)]
#[path = "pool_tests.rs"]
mod tests;
