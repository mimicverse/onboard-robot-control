// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    BodyMode, BodyScope, Core, DeviceBinding, ModeScope, ReferenceInput, SessionSource,
    binding::invalid,
    device::Device,
    grant::{Gate, OperationInFlight},
    operation_wait::Readback,
    record::Entry,
};
use onboard_robot_control_sdk::{
    self as api, BootTime, Command, DeviceTransaction, ExecutionBinding, Management,
    ManagementReport, Operation, OperationKind, Outcome, Request, WaitCondition, monotonic_ns,
};
use std::{
    io,
    os::{fd::AsRawFd, unix::net::UnixStream},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub struct Connection<'a> {
    pub(super) id: u64,
    pub(super) socket: &'a UnixStream,
}

impl Connection<'_> {
    pub(super) fn peer(socket: &UnixStream) -> libc::pollfd {
        libc::pollfd {
            fd: socket.as_raw_fd(),
            events: libc::POLLRDHUP,
            revents: 0,
        }
    }

    pub(super) fn require_open(socket: &UnixStream) -> io::Result<()> {
        let mut peer = Self::peer(socket);
        loop {
            // SAFETY: The borrowed stream keeps the descriptor open and poll does
            // not wait when the timeout is zero.
            if unsafe { libc::poll(&mut peer, 1, 0) } >= 0 {
                break;
            }
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                return Err(error);
            }
        }
        if peer.revents != 0 {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionAborted,
                "control peer closed before device dispatch",
            ));
        }
        Ok(())
    }
}

impl<B: Device> Core<B> {
    /// Serve one accepted Unix connection. Assembly may run sessions concurrently.
    pub fn serve(
        self: &Arc<Self>,
        socket: UnixStream,
        execution: Option<ExecutionBinding>,
    ) -> io::Result<()> {
        let source = self
            .binding
            .session(&self.boot, peer_uid(&socket)?, execution)?;
        self.serve_session(socket, source, false)
    }

    /// Authenticate a trusted Skill Runtime on its dedicated local socket.
    pub fn serve_execution(
        self: &Arc<Self>,
        mut socket: UnixStream,
        bootstrap_timeout: Duration,
    ) -> io::Result<()> {
        let uid = peer_uid(&socket)?;
        self.binding.config.skill_principal(uid)?;
        socket.set_read_timeout(Some(bootstrap_timeout))?;
        socket.set_write_timeout(Some(bootstrap_timeout))?;
        let source = api::accept_execution_binding(&mut socket, |execution| {
            self.binding.session(&self.boot, uid, Some(execution))
        })?;
        socket.set_read_timeout(None)?;
        socket.set_write_timeout(None)?;
        self.serve_session(socket, source, true)
    }

    fn serve_session(
        self: &Arc<Self>,
        mut socket: UnixStream,
        mut source: SessionSource,
        skill: bool,
    ) -> io::Result<()> {
        let mut request = match api::read_request(&mut socket) {
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            result => result?,
        };
        // An execution bootstrap followed directly by Wait can never own a grant.
        if skill
            && let Request::Wait {
                operation,
                condition,
                until,
            } = request
        {
            return self.wait_operation(&socket, &source, operation, condition, until);
        }
        let connection = self
            .next_connection
            .fetch_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |v| v.checked_add(1),
            )
            .map_err(|_| io::Error::other("connection identity exhausted"))?;
        let result = loop {
            let reply = self.dispatch(
                &mut source,
                Connection {
                    id: connection,
                    socket: &socket,
                },
                request,
            );
            if let Err(e) = reply.and_then(|outcome| api::write_outcome(&mut socket, &outcome)) {
                break e;
            }
            request = match api::read_request(&mut socket) {
                Ok(request) => request,
                Err(error) => break error,
            };
        };
        let own = self
            .gate
            .lock()
            .unwrap()
            .phase
            .owner()
            .filter(|o| o.connection == Some(connection))
            .cloned();
        if let Some(owner) = own {
            // The Body grant observer owns an actual peer shutdown. Local
            // session errors while the peer is still open close here.
            let observed_by_grant = matches!(self.binding.config.device, DeviceBinding::Body(_))
                && owner.expiration.is_some()
                && Connection::require_open(&socket)
                    .is_err_and(|error| error.kind() == io::ErrorKind::ConnectionAborted);
            if !observed_by_grant {
                self.close(&owner, None)?;
            }
        }
        if result.kind() == io::ErrorKind::UnexpectedEof {
            Ok(())
        } else {
            Err(result)
        }
    }

    fn wait_operation(
        &self,
        socket: &UnixStream,
        source: &SessionSource,
        operation: Operation,
        condition: WaitCondition,
        mut until: BootTime,
    ) -> io::Result<()> {
        if source.historical {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        if !matches!(
            (operation.kind, condition),
            (
                OperationKind::Acquire,
                WaitCondition::Handback | WaitCondition::AcquireSettled
            ) | (
                OperationKind::Submit,
                WaitCondition::Receipt
                    | WaitCondition::WalkFinished
                    | WaitCondition::TransitionFinished
            ) | (OperationKind::Release, WaitCondition::Receipt)
        ) {
            return Err(invalid(
                "wait condition does not apply to the original operation",
            ));
        }
        if let Some(source_until) = source.until {
            until.ns = until.ns.min(source_until);
        }
        let end = self.deadline(&until)?;
        socket.set_nonblocking(true)?;
        let mut readback = Readback::register(socket, &self.record.waiters, end)?;
        readback.check_active()?;
        loop {
            if let Some((_, outcome)) =
                self.record
                    .lookup(&source.identity, operation, None, Some(&readback))?
                && wait_satisfied(condition, &outcome)
            {
                readback.check_active()?;
                return api::write_outcome(&mut readback, &outcome);
            }
            readback.wait_for_change()?;
        }
    }

    /// Handle a single supervisor request. Only the configured local UID can seal admission.
    pub fn serve_management(
        &self,
        mut socket: UnixStream,
        uid: u32,
        revoke_observation: impl FnOnce(&Path) -> io::Result<()>,
    ) -> io::Result<()> {
        if peer_uid(&socket)? != uid {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        api::respond_management(&mut socket, |request| {
            let state = match request {
                Management::Status => return Ok(self.management_status()),
                Management::Drain => self.drain()?,
                Management::RevokeObservation { endpoint } => {
                    revoke_observation(&endpoint)?;
                    self.managed_state()
                }
            };
            Ok(ManagementReport {
                binding: self.binding.config.identity.clone(),
                state,
                body_feedback_available: None,
            })
        })
    }

    pub(super) fn management_status(&self) -> ManagementReport {
        let body_feedback_available = self
            .gimbal_attitude
            .as_ref()
            .map(|sample| sample().is_some())
            .or_else(|| self.body_feedback_available());
        ManagementReport {
            binding: self.binding.config.identity.clone(),
            state: self.managed_state(),
            body_feedback_available,
        }
    }

    /// Read the current body evidence against every bound Walk and Transition mode.
    /// No body input returns `None`. Unavailable evidence or publication contention
    /// returns `Some(false)` and can be rechecked within the caller's deadline.
    pub fn body_feedback_available(&self) -> Option<bool> {
        let mut inputs = self
            .binding
            .config
            .modes
            .iter()
            .filter_map(|mode| mode.body())
            .peekable();
        if inputs.peek().is_some() {
            return Some(inputs.all(|(body, age, span)| body.available(age, span)));
        }
        self.body_observations
            .as_ref()
            .map(crate::observation::BodySource::available)
    }

    fn dispatch(
        self: &Arc<Self>,
        source: &mut SessionSource,
        connection: Connection<'_>,
        req: Request,
    ) -> io::Result<Outcome> {
        let _operation = if matches!(
            &req,
            Request::Acquire { .. }
                | Request::AcquireManualLocomotion { .. }
                | Request::AcquireManualLocomotionHandoff { .. }
                | Request::Submit { .. }
                | Request::Release { .. }
        ) {
            self.gate.lock().unwrap().operations += 1;
            Some(OperationInFlight(&self.gate))
        } else {
            None
        };
        match req {
            Request::ResetSimulation(ref reset) => self
                .reset_idle_simulation(source, reset)
                .map(Outcome::SimulationReset),
            Request::QuerySimulationReset {
                ref binding,
                number,
            } => self
                .query_idle_reset(source, binding, number)
                .map(Outcome::SimulationReset),
            Request::Query(op) => Ok(self.query(source, op)?.unwrap_or(Outcome::NotFound)),
            Request::Wait { .. } => Ok(Outcome::Denied(
                "wait requires a fresh Skill readback connection".into(),
            )),
            Request::QueryLocomotion { number } => self.query_locomotion(source, number),
            Request::QueryAcquire { number } => self.handle_query_acquire(source, number),
            _ if source.historical => Ok(Outcome::Denied(
                "historical execution session only permits original queries".into(),
            )),
            Request::RenewManualLocomotion { grant, claim } => {
                Ok(self.handle_renew_manual(source, connection, grant, &claim))
            }
            Request::Release { number, ref target } => {
                if let api::ReleaseTarget::CancelLocomotion(grant) = target
                    && (!source.skill
                        || !matches!(
                            self.record.grant_request(&source.identity, *grant)?,
                            Some(
                                Request::AcquireManualLocomotion { .. }
                                    | Request::AcquireManualLocomotionHandoff { .. }
                            )
                        ))
                {
                    return Ok(Outcome::Denied(
                        "cancel requires the original manual Skill grant".into(),
                    ));
                }
                self.release(source, connection.socket, number, target, &req)
            }
            Request::QueryMode { binding, mode } => {
                Ok(self.handle_query_mode(source, &binding, &mode))
            }
            req @ (Request::Acquire { .. }
            | Request::AcquireManualLocomotion { .. }
            | Request::AcquireManualLocomotionHandoff { .. }) => {
                let op = Operation {
                    kind: OperationKind::Acquire,
                    number: match &req {
                        Request::Acquire { number, .. }
                        | Request::AcquireManualLocomotion { number, .. }
                        | Request::AcquireManualLocomotionHandoff { number, .. } => *number,
                        _ => return Err(invalid("expected acquire request")),
                    },
                };
                match self.record.register(&source.identity, op, &req)? {
                    Entry::Known(result) => self.visible_grant(&source.identity, *result),
                    Entry::New(id) => self.acquire(source, connection, id, req),
                }
            }
            Request::Submit {
                number,
                grant,
                command,
                until,
            } => self.handle_submit(source, connection, number, grant, command, until),
        }
    }

    fn handle_query_acquire(&self, source: &SessionSource, number: u64) -> io::Result<Outcome> {
        let observed_ns = monotonic_ns();
        Ok(self
            .query(
                source,
                Operation {
                    kind: OperationKind::Acquire,
                    number,
                },
            )?
            .unwrap_or_else(|| Outcome::AcquireAbsent {
                observed_at: BootTime {
                    boot: self.boot.clone(),
                    ns: observed_ns,
                },
            }))
    }

    fn handle_renew_manual(
        &self,
        source: &mut SessionSource,
        connection: Connection<'_>,
        grant: u64,
        claim: &ExecutionBinding,
    ) -> Outcome {
        let result = (|| {
            let refreshed = self.binding.session(
                &self.boot,
                peer_uid(connection.socket)?,
                Some(claim.clone()),
            )?;
            if !source.skill
                || !refreshed.skill
                || refreshed.historical
                || refreshed.identity != source.identity
                || refreshed.modes != source.modes
            {
                return Err(invalid(
                    "manual renewal requires the original Skill execution and scope",
                ));
            }
            Connection::require_open(connection.socket)?;
            self.renew_manual_authority(source, connection.id, grant, &claim.until)
        })();
        match result {
            Ok(authorized_until) => {
                source.until = Some(authorized_until.ns);
                Outcome::ManualLocomotionRenewed {
                    grant,
                    authorized_until,
                }
            }
            Err(error) => Outcome::Denied(error.to_string()),
        }
    }

    fn handle_query_mode(&self, source: &SessionSource, binding: &str, mode: &str) -> Outcome {
        let now = monotonic_ns();
        if binding != self.binding.config.identity
            || !source.modes.contains(mode)
            || source.until.is_some_and(|until| now >= until)
        {
            return Outcome::NotFound;
        }
        let Some(selected) = self
            .binding
            .config
            .modes
            .iter()
            .find(|entry| entry.name == mode)
        else {
            return Outcome::NotFound;
        };
        let grant_until = || {
            let cutoff = self.binding.grant_cutoff(source, now);
            (cutoff > now).then(|| BootTime {
                boot: self.boot.clone(),
                ns: cutoff,
            })
        };
        let teaching = match (&selected.scope, selected.tracking()) {
            (
                ModeScope::Body(BodyMode {
                    scope: BodyScope::Teaching { .. },
                    ..
                }),
                _,
            ) => Some(api::TeachingMode::Capture),
            (
                ModeScope::Body(BodyMode {
                    scope: BodyScope::Body,
                    ..
                }),
                Some(tracking),
            ) if matches!(&tracking.policy.input, ReferenceInput::Playback(_)) => {
                Some(api::TeachingMode::Playback)
            }
            _ => None,
        };
        Outcome::Mode {
            binding: binding.to_owned(),
            mode: mode.to_owned(),
            model_sha256: selected
                .tracking()
                .and_then(|tracking| tracking.policy.evaluator.model_sha256())
                .map(str::to_owned),
            joint_control: matches!(
                &selected.scope,
                ModeScope::Body(BodyMode {
                    scope: BodyScope::Joint,
                    ..
                })
            )
            .then(|| api::JointControl {
                limits: self
                    .binding
                    .config
                    .body()
                    .joints
                    .iter()
                    .map(|(joint, range)| api::JointLimit {
                        joint: joint.clone(),
                        min_rad: range.min_rad,
                        max_rad: range.max_rad,
                    })
                    .collect(),
                grant_until: grant_until(),
            }),
            gimbal_control: if let (ModeScope::Gimbal(mode), DeviceBinding::Gimbal { resource }) =
                (&selected.scope, &self.binding.config.device)
            {
                Some(api::GimbalControl {
                    resource: resource.clone(),
                    yaw_deg: mode.yaw_deg,
                    pitch_deg: mode.pitch_deg,
                    roll_deg: mode.body_joints.as_ref().map(|body| body.roll_deg),
                    grant_until: grant_until(),
                })
            } else {
                None
            },
            walk_control: selected.tracking().and_then(|tracking| {
                let ReferenceInput::Walk(walk) = &tracking.policy.input else {
                    return None;
                };
                let limits = |range: &std::ops::RangeInclusive<f64>| [*range.start(), *range.end()];
                Some(api::WalkControl {
                    forward_m_per_s: limits(&walk.forward_m_per_s),
                    lateral_m_per_s: limits(&walk.lateral_m_per_s),
                    yaw_rad_per_s: limits(&walk.yaw_rad_per_s),
                })
            }),
            teaching_control: teaching.map(|kind| {
                Box::new(api::TeachingControl {
                    kind,
                    resources: self.binding.config.body().joints.keys().cloned().collect(),
                    grant_until: grant_until(),
                })
            }),
        }
    }

    fn handle_submit(
        self: &Arc<Self>,
        source: &SessionSource,
        connection: Connection<'_>,
        number: u64,
        grant: u64,
        command: Command,
        until: BootTime,
    ) -> io::Result<Outcome> {
        let scheduled = matches!(
            &command,
            Command::Reference { .. }
                | Command::Playback { .. }
                | Command::Walk { .. }
                | Command::WalkPlan { .. }
                | Command::Transition { .. }
                | Command::SelectTransition { .. }
                | Command::WalkVelocity { .. }
        );
        let req = Request::Submit {
            number,
            grant,
            command,
            until,
        };
        let op = Operation {
            kind: OperationKind::Submit,
            number,
        };
        let id = match self.record.register(&source.identity, op, &req)? {
            Entry::Known(result) => return self.visible_grant(&source.identity, *result),
            Entry::New(id) => id,
        };
        if scheduled {
            return B::schedule(self, source, connection.id, id, req);
        }
        let Request::Submit {
            grant,
            command,
            until,
            ..
        } = req
        else {
            return Err(invalid("expected submit request"));
        };
        let result = B::submit(self, source, connection, id, grant, command, until)?;
        self.record.save_submission(id, &result, true)?;
        Ok(result)
    }

    fn query_locomotion(&self, source: &SessionSource, number: u64) -> io::Result<Outcome> {
        let operation = Operation {
            kind: OperationKind::Acquire,
            number,
        };
        let Some((grant, outcome)) = self.record.find(&source.identity, operation, None)? else {
            return Ok(Outcome::NotFound);
        };
        if !matches!(
            self.record.grant_request(&source.identity, grant)?,
            Some(
                Request::AcquireManualLocomotion { .. }
                    | Request::AcquireManualLocomotionHandoff { .. }
            )
        ) {
            return Ok(Outcome::NotFound);
        }
        let outcome = self.visible_grant(&source.identity, outcome)?;
        let Outcome::ManualLocomotionGranted {
            device_generation,
            mode,
            ..
        } = outcome
        else {
            return Ok(outcome);
        };
        let (admitting, sample, authority) = {
            let gate = self.gate.lock().unwrap();
            let Gate::Open(owner) = &gate.phase else {
                return Ok(Outcome::Pending);
            };
            if owner.grant != grant
                || owner.source != source.identity
                || owner.device != Some(device_generation)
            {
                return Ok(Outcome::Pending);
            }
            let Some(sample) = owner.scheduler.as_ref().and_then(|s| s.manual_sample()) else {
                return Ok(Outcome::Pending);
            };
            let Some(authority) = owner.authorized_until().filter(|end| *end > monotonic_ns())
            else {
                return Ok(Outcome::Pending);
            };
            (
                gate.admitting && gate.powered_handoff.is_none(),
                sample,
                authority,
            )
        };
        let powered_handoff_ready =
            self.powered_handoff_ready(admitting, sample.phase, device_generation);
        Ok(Outcome::ManualLocomotionStatus(Box::new(
            api::ManualLocomotionStatus {
                grant,
                device_generation,
                mode,
                phase: sample.phase,
                powered_handoff_ready,
                last_adoption: sample
                    .adoption
                    .map(|adoption| self.manual_adoption(adoption))
                    .transpose()?,
                observed_at: self.stamp(Instant::now())?,
                authorized_until: BootTime {
                    boot: self.boot.clone(),
                    ns: authority,
                },
            },
        )))
    }

    pub(super) fn manual_adoption(
        &self,
        adoption: crate::tracking::ManualAdoption,
    ) -> io::Result<api::ManualMotionAdoption> {
        Ok(api::ManualMotionAdoption {
            number: adoption.number,
            transaction: adoption.transaction,
            adopted_at: self.stamp(adoption.adopted_at)?,
            commanded_velocity: adoption.commanded_velocity,
        })
    }

    fn query(&self, source: &SessionSource, op: Operation) -> io::Result<Option<Outcome>> {
        // Sample the reservation and the ledger together so Pending cannot
        // disappear between the read and the lookup of an uncommitted Release.
        let releasing = (op.kind == OperationKind::Release).then(|| self.releasing.lock().unwrap());
        let Some((id, result)) = self.record.find(&source.identity, op, None)? else {
            return Ok(releasing
                .as_ref()
                .and_then(|pending| pending.get(&(source.identity.clone(), op.number)))
                .is_some_and(|target| !self.bounded_simulation_release(source, target))
                .then_some(Outcome::Pending));
        };
        drop(releasing);
        if let OperationKind::Slot(offset) = op.kind {
            let (grant, first, slots) = match result {
                Outcome::Scheduled {
                    grant,
                    first,
                    slots,
                }
                | Outcome::ReferenceUnconfirmed {
                    grant,
                    first,
                    slots,
                } => (grant, first, slots),
                Outcome::WalkPlanScheduled(grid)
                | Outcome::WalkPlanUnconfirmed(grid)
                | Outcome::WalkPlanFinished { grid, .. } => (grid.grant, grid.first, grid.slots),
                _ => return Ok(None),
            };
            if offset >= slots {
                return Ok(None);
            }
            if let Some(out) = self.record.slot(grant, id, offset)? {
                return Ok(Some(out));
            }
            let tx = DeviceTransaction {
                generation: first.generation,
                request: first.request + u64::from(offset),
            };
            if !source.historical
                && let Some(request) = self.record.grant_request(&source.identity, grant)?
                && let Some((binding, mode, resources, _)) = crate::grant::acquisition(&request)
                && let Some((_, scope)) = self.binding.config.scope_mode(binding, mode, resources)
            {
                return Ok(Some(self.unknown(tx, &scope)));
            }
            return Ok(Some(Outcome::SlotUnconfirmed { transaction: tx }));
        }
        self.visible_grant(&source.identity, result).map(Some)
    }
}

fn wait_satisfied(condition: WaitCondition, outcome: &Outcome) -> bool {
    if matches!(outcome, Outcome::Pending) {
        return false;
    }
    match condition {
        WaitCondition::Receipt => !matches!(outcome, Outcome::ReferenceUnconfirmed { .. }),
        WaitCondition::WalkFinished => !matches!(
            outcome,
            Outcome::ReferenceUnconfirmed { .. } | Outcome::WalkPlanScheduled(_)
        ),
        WaitCondition::TransitionFinished => matches!(
            outcome,
            Outcome::ManualTransitionFinished { .. }
                | Outcome::ManualMotionInterrupted { .. }
                | Outcome::ManualMotionEnded { .. }
                | Outcome::ManualMotionUnconfirmed { .. }
                | Outcome::Denied(_)
        ),
        WaitCondition::Handback => matches!(
            outcome,
            Outcome::Closed {
                handed_back: true,
                ..
            } | Outcome::Denied(_)
        ),
        WaitCondition::AcquireSettled => !matches!(outcome, Outcome::ReferenceUnconfirmed { .. }),
    }
}

pub(super) fn peer_uid(socket: &UnixStream) -> io::Result<u32> {
    let credentials = rustix::net::sockopt::socket_peercred(socket).map_err(io::Error::from)?;
    Ok(credentials.uid.as_raw())
}
