// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    Core, DeviceProjections, GimbalMode, ModeScope, SessionSource,
    body::BodyFrame,
    device::{Acquired, Device, StopMode, hw_tx, map_adoption, map_transmission},
    grant::{Gate, Owner, SubmissionAuthority, dispatch_gate},
    invalid,
    policy::Tracking,
    read_boot_id,
    session::Connection,
};
use onboard_hardware_sdk::{
    self as hw,
    gimbal::{BodyControl, BodyJointTarget, BodySample, Command as DeviceCommand, Control, Fence},
};
use onboard_robot_control_sdk::{
    Adoption, BootTime, Command, DeviceTransaction, GimbalCommand, GimbalJointTarget, Outcome,
    Request, Transmission,
};
use std::{
    io,
    path::Path,
    sync::{
        Arc, MutexGuard, TryLockError,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// Wraps the single HWI gimbal owner for the shared Core authority.
pub struct GimbalDevice<G: Control> {
    backend: G,
    recovery_generation: Option<hw::Generation>,
    body: Option<GimbalBody<G>>,
    sent_sample: Option<(u64, u64)>,
    binding_source: Option<u64>,
}

pub(super) type GimbalAttitudeSource = Arc<dyn Fn() -> Option<BodySample> + Send + Sync>;
type SendBodySample<G> = fn(&mut G, hw::Generation, BodySample, Instant) -> io::Result<()>;

/// A read-only sample from the assembly's attitude provider, sent by the same
/// gimbal owner that handles commands, acknowledgments and STOP.
pub struct GimbalBody<G> {
    sample: GimbalAttitudeSource,
    publish: SendBodySample<G>,
    feedback_revision: Arc<AtomicU64>,
}

impl<G: BodyControl> GimbalBody<G> {
    pub fn new(sample: impl Fn() -> Option<BodySample> + Send + Sync + 'static) -> Self {
        Self {
            sample: Arc::new(sample),
            publish: G::publish_body_sample,
            feedback_revision: Arc::default(),
        }
    }
}

#[derive(Clone)]
pub(super) struct GimbalBodyReadback {
    sample: GimbalAttitudeSource,
    source: u64,
    revision: Arc<AtomicU64>,
    observed_revision: u64,
}

impl GimbalBodyReadback {
    pub(super) fn current(&self) -> bool {
        let current = || self.revision.load(Ordering::Acquire) == self.observed_revision;
        current()
            && (self.sample)().is_some_and(|sample| sample.source_generation == self.source)
            && current()
    }
}

impl<G: Control> GimbalDevice<G> {
    fn body_sample(&self) -> Option<BodySample> {
        self.body.as_ref().and_then(|body| (body.sample)())
    }

    fn refresh_body(&mut self, generation: u64, end: Instant) -> io::Result<()> {
        let sample = self.body_sample();
        if let Some(source) = self.binding_source
            && sample.is_none_or(|sample| sample.source_generation != source)
        {
            return Err(invalid(
                "gimbal bound attitude source is unavailable or changed",
            ));
        }
        if let (Some(body), Some(sample)) = (&self.body, sample) {
            let stamp = (sample.source_generation, sample.source_time_ns);
            if self.sent_sample != Some(stamp) {
                (body.publish)(&mut self.backend, hw::Generation(generation), sample, end)?;
                self.sent_sample = Some(stamp);
            }
        }
        Ok(())
    }

    fn withdraw_body_feedback(&self) {
        if let Some(body) = &self.body {
            body.feedback_revision.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn body_readback(&self) -> Option<GimbalBodyReadback> {
        let body = self.body.as_ref()?;
        let source = self.binding_source?;
        Some(GimbalBodyReadback {
            sample: Arc::clone(&body.sample),
            source,
            revision: Arc::clone(&body.feedback_revision),
            observed_revision: body.feedback_revision.load(Ordering::Acquire),
        })
    }
}

fn unknown_submission(transaction: DeviceTransaction) -> Outcome {
    Outcome::GimbalSubmitted {
        transaction,
        transmission: Transmission::PartialOrUnknown,
        adoption: Adoption::Unknown,
        observed: None,
        evidence: "dispatch intent recorded; original gimbal receipt unavailable".into(),
    }
}

fn validate_service_window(
    binding: &crate::RunBinding,
    service_window: Duration,
) -> io::Result<()> {
    if binding.config.modes.iter().any(|mode| {
        matches!(&mode.scope, ModeScope::Gimbal(mode)
            if mode.service_period.saturating_add(mode.status_budget) >= service_window)
    }) {
        return Err(invalid(
            "gimbal period and status budget exceed the hardware service window",
        ));
    }
    Ok(())
}

#[cfg(feature = "simulation")]
pub fn validate_gimbal_service_timing(
    binding: &crate::RunBinding,
    timing: onboard_hardware_sdk::gimbal::ServiceTiming,
) -> io::Result<()> {
    validate_service_window(binding, timing.service_window)?;
    if binding.config.modes.iter().any(|mode| {
        matches!(&mode.scope, ModeScope::Gimbal(mode)
            if mode.command_budget <= timing.motion_start_margin)
    }) {
        return Err(invalid(
            "gimbal command budget cannot cover the negotiated watchdog and adoption",
        ));
    }
    Ok(())
}

impl<G: Control + Send + 'static> Core<GimbalDevice<G>>
where
    G::Fence: 'static,
{
    /// Install an already verified device identity. The backend only negotiates on Acquire.
    pub fn open_gimbal_with_body(
        binding: crate::RunBinding,
        record_path: &Path,
        prepare: impl FnOnce() -> io::Result<(G, Option<GimbalBody<G>>)>,
    ) -> io::Result<Arc<Self>> {
        let boot = read_boot_id()?;
        binding.validate_config()?;
        if !matches!(&binding.config.device, crate::DeviceBinding::Gimbal { .. }) {
            return Err(invalid("gimbal host requires a gimbal run binding"));
        }
        let (backend, body) = prepare()?;
        let attitude = body.as_ref().map(|body| Arc::clone(&body.sample));
        let device = GimbalDevice {
            backend,
            recovery_generation: None,
            body,
            sent_sample: None,
            binding_source: None,
        };
        validate_service_window(&binding, device.backend.service_timing().service_window)?;
        Self::open_device(
            binding,
            device,
            (),
            DeviceProjections {
                stop_read: (),
                body_handback: None,
                body_actuation: crate::actuation::ActuationSlot::none(),
                body_cancel_reset: crate::simulation::CancelResetSlot::none(),
                body_dynamics: crate::simulation::DynamicsSlot::none(),
                body_observations: None,
                gimbal_attitude: attitude,
            },
            Vec::new(),
            boot,
            record_path,
        )
    }

    fn gimbal_mode(&self, index: usize) -> &GimbalMode {
        let ModeScope::Gimbal(mode) = &self.binding.config.modes[index].scope else {
            unreachable!("validated gimbal scope");
        };
        mode
    }
}

impl<G: Control + Send + 'static> Device for GimbalDevice<G>
where
    G::Fence: 'static,
{
    type Revocation = ();
    type StopRead = ();
    const RECOVER_WITHOUT_GENERATION: bool = true;

    fn verify_standby(_core: &Core<Self>, _end: Instant) -> io::Result<()> {
        // Assembly qualified the device identity without taking the writer.
        Ok(())
    }

    fn prepare<'a>(
        _core: &'a Core<Self>,
        _device: &mut Self,
        _owner: &Owner,
        _end: Instant,
    ) -> io::Result<(Vec<Tracking>, Option<BodyFrame<'a>>)> {
        Ok((Vec::new(), None))
    }

    fn acquire(
        core: &Core<Self>,
        device: &mut Self,
        owner: &Owner,
        end: Instant,
    ) -> io::Result<Acquired> {
        let generation = device.backend.acquire(end)?;
        device.withdraw_body_feedback();
        device.sent_sample = None;
        device.binding_source = None;
        let fence = device.backend.fence(generation).ok();
        let mode = core.gimbal_mode(owner.mode);
        let qualified = device.backend.capabilities().is_some()
            && mode.command_budget > device.backend.service_timing().motion_start_margin;
        let qualification_error = if fence.is_none() {
            Some("gimbal admission fence unavailable")
        } else if !qualified {
            Some("gimbal command budget cannot cover the negotiated watchdog and adoption")
        } else {
            None
        };
        Ok(Acquired {
            generation: generation.get(),
            fence: fence.map(|fence| Arc::new(move || fence.close()) as crate::device::Fence),
            qualification_error,
        })
    }

    fn schedule(
        core: &Core<Self>,
        _source: &SessionSource,
        _connection: u64,
        id: u64,
        _request: Request,
    ) -> io::Result<Outcome> {
        let outcome = Outcome::Denied("gimbal scope cannot schedule a body reference".into());
        core.record.save_submission(id, &outcome, true)?;
        Ok(outcome)
    }

    fn track(_core: Arc<Core<Self>>, _owner: Owner, _tracker: Vec<Tracking>) {
        unreachable!("gimbal scope has no body scheduler")
    }

    fn service(core: &Arc<Core<Self>>, owner: Owner, end: Instant) {
        let worker = Arc::clone(core);
        core.spawn_worker(move || {
            let core = worker;
            let mode = core.gimbal_mode(owner.mode);
            let generation = owner.device.unwrap();
            let mut tick = Instant::now();
            while tick < end {
                let wait = tick.saturating_duration_since(Instant::now());
                if !wait.is_zero() {
                    if owner.expiration.as_ref().is_some_and(|timer| timer.cancelled()) {
                        return;
                    }
                    thread::park_timeout(wait);
                    continue;
                }
                let Some(status_end) = tick.checked_add(mode.status_budget) else {
                    break;
                };
                let Some(next) = tick.checked_add(mode.service_period) else {
                    break;
                };
                tick = next;
                let Ok(mut device) = core.ordinary.try_lock() else {
                    continue;
                };
                match core.gate.try_lock() {
                    Ok(gate)
                        if gate.admitting
                            && matches!(&gate.phase, Gate::Open(live) if live.same_generation(&owner)) =>
                        {}
                    Err(TryLockError::WouldBlock) => continue,
                    _ => return,
                }
                let heartbeat = device.backend.service_timing().renewal;
                let now = Instant::now();
                if now >= end || heartbeat.is_some_and(|window| now >= window.send_before) {
                    break;
                }
                if now >= status_end {
                    continue;
                }
                let deadline = heartbeat.map_or(status_end.min(end), |heartbeat| {
                    status_end.min(end).min(heartbeat.send_before)
                });
                let supports_body = mode.body_joints.is_some()
                    && device.body.is_some()
                    && device
                        .backend
                        .capabilities()
                        .as_ref()
                        .is_some_and(|hello| hello.supports_body_joints());
                if supports_body {
                    match device.refresh_body(generation, deadline) {
                        Ok(()) => {}
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                        Err(error)
                            if device.binding_source.is_none()
                                && error.kind() == io::ErrorKind::TimedOut => {}
                        Err(error) => {
                            eprintln!(
                                "gimbal service loop exiting on body refresh (grant {}): {error}",
                                owner.grant
                            );
                            device.withdraw_body_feedback();
                            break;
                        }
                    }
                }
                // A subsequent grant cannot negotiate while this device owner
                // is held. No Gate lock is held over serial I/O.
                let feedback = device.backend.read(deadline);
                let body_source = match &feedback {
                    Ok(status)
                        if status.generation.get() == generation && status.body_joints.is_some() =>
                    {
                        device.body_readback()
                    }
                    Err(error) if error.kind() == io::ErrorKind::TimedOut => None,
                    _ => {
                        device.withdraw_body_feedback();
                        None
                    }
                };
                // A previous command's deadline can schedule a wakeup. Only
                // the timing from the current device owner can qualify closure.
                if let Some(heartbeat) = device.backend.service_timing().renewal {
                    let now = Instant::now();
                    let wake = if now < heartbeat.due {
                        heartbeat.due
                    } else {
                        heartbeat.send_before.max(now)
                    };
                    tick = tick.min(wake);
                }
                drop(device);
                match feedback {
                    Ok(status) if status.generation.get() == generation => {
                        if let Ok(gate) = core.gate.try_lock()
                            && matches!(&gate.phase, Gate::Open(live) if live.same_generation(&owner))
                        {
                            core.feed.gimbal(
                                owner.grant,
                                status,
                                mode.body_joints.is_some().then_some(supports_body),
                                body_source,
                            );
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::TimedOut => {}
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => return,
                    Err(error) => {
                        eprintln!(
                            "gimbal service loop exiting on read (grant {}): {error}",
                            owner.grant
                        );
                        break;
                    }
                    Ok(_) => {
                        eprintln!(
                            "gimbal service loop exiting on generation mismatch (grant {})",
                            owner.grant
                        );
                        break;
                    }
                }
            }
            let _ = core.close(&owner, None);
        });
    }

    fn submit(
        core: &Core<Self>,
        source: &SessionSource,
        connection: Connection<'_>,
        id: u64,
        grant: u64,
        command: Command,
        until: BootTime,
    ) -> io::Result<Outcome> {
        let prepared =
            match validate_gimbal_command(core, source, connection, grant, command, until) {
                Ok(prepared) => prepared,
                Err(error) => return Ok(Outcome::Denied(error.to_string())),
            };
        let transaction = DeviceTransaction {
            generation: prepared.owner.generation,
            request: id,
        };
        core.record
            .save_submission(id, &unknown_submission(transaction), false)?;
        let stop = matches!(prepared.command, GimbalCommand::Stop);
        let wait_end = if stop {
            prepared.end
        } else {
            let status_budget = core.gimbal_mode(prepared.owner.mode).status_budget;
            let wait = status_budget
                .saturating_mul(2)
                .max(Duration::from_millis(50));
            Instant::now()
                .checked_add(wait)
                .map_or(prepared.end, |limit| limit.min(prepared.end))
        };
        let mut device = match lock_gimbal_device(core, stop, wait_end) {
            Ok(device) => device,
            Err(reason) => return Ok(Outcome::Denied(reason.into())),
        };
        let command =
            match resolve_device_command(&device, prepared.command, prepared.max_report_age) {
                Ok(command) => command,
                Err(reason) => return Ok(Outcome::Denied(reason.into())),
            };
        let tx = hw_tx(transaction);
        let timing = device.backend.service_timing();
        let admission_end = timing
            .renewal
            .filter(|_| !stop)
            .map_or(prepared.end, |window| {
                window
                    .send_before
                    .checked_sub(timing.service_window)
                    .unwrap_or(window.send_before)
                    .min(prepared.end)
            });
        let expected_source = match command {
            DeviceCommand::BindBody { source_generation } => Some(source_generation),
            DeviceCommand::BodyJoint { .. } => device.binding_source,
            _ => None,
        };
        let body_source = expected_source.and_then(|source| {
            device
                .body
                .as_ref()
                .map(|body| (Arc::clone(&body.sample), source))
        });
        let result = device
            .backend
            .submit_guarded(tx, command, prepared.end, || {
                let gate = dispatch_gate(&core.gate, grant, tx.generation.get(), admission_end)?;
                if let Some((sample, source)) = body_source
                    && sample().is_none_or(|sample| sample.source_generation != source)
                {
                    return Err(invalid(
                        "gimbal attitude source withdrew before command admission",
                    ));
                }
                Ok(gate)
            });
        let mut receipt = match result {
            Ok(receipt) => receipt,
            Err(error) if error.kind() != io::ErrorKind::AlreadyExists => {
                let Some(receipt) = device.backend.query(tx) else {
                    return Ok(Outcome::Denied(error.to_string()));
                };
                receipt.clone()
            }
            Err(error) => return Ok(Outcome::Denied(error.to_string())),
        };
        if receipt.transaction != tx {
            return Ok(unknown_submission(transaction));
        }
        let binding = update_binding_after_submit(&mut device, command, &receipt);
        drop(device);
        if let Some(source_generation) = binding {
            poll_bind_adoption(
                core,
                &prepared.owner,
                tx,
                source_generation,
                prepared.end,
                &mut receipt,
            );
        }
        if matches!(
            command,
            DeviceCommand::BindBody { .. } | DeviceCommand::BodyJoint { .. }
        ) && receipt.adoption == hw::Adoption::Unknown
        {
            close_live_gimbal_grant(core, grant, connection.id, tx.generation.get());
        }
        Ok(Outcome::GimbalSubmitted {
            transaction,
            transmission: map_transmission(receipt.transmission),
            adoption: map_adoption(receipt.adoption),
            observed: Some(core.stamp(receipt.observed_at)?),
            evidence: receipt.evidence,
        })
    }

    fn stop(
        core: &Core<Self>,
        owner: &Owner,
        end: Instant,
        fenced: &mut bool,
        mode: StopMode,
    ) -> io::Result<&'static str> {
        let recover = matches!(mode, StopMode::Recover);
        if let Some(fence) = &owner.fence
            && !*fenced
        {
            fence()?;
            *fenced = true;
        }
        // Only this scope's ordinary device owner can still be running. Its
        // interrupted call releases the lock without waiting for a receipt.
        let mut device = core.lock_ordinary_until(
            end,
            "gimbal stop deadline expired waiting for the device owner",
            "gimbal owner failed",
        )?;
        device.withdraw_body_feedback();
        if owner.connection.is_some()
            && let Some(original_generation) = owner.device
            && device.recovery_generation.is_none()
            && device.backend.capabilities().is_some()
        {
            match device
                .backend
                .revoke(hw::Generation(original_generation), end)
            {
                Ok(()) => {
                    *fenced = true;
                    return Ok("gimbal acknowledged the scoped STOP and confirmed stopped status");
                }
                Err(error) if !recover || device.backend.capabilities().is_some() => {
                    return Err(error);
                }
                Err(_) => {}
            }
        }
        if !recover {
            return Err(invalid(
                "missing gimbal session requires authorized release before negotiation",
            ));
        }
        {
            let gate = core
                .gate
                .try_lock()
                .map_err(|_| io::ErrorKind::WouldBlock)?;
            let current = match &gate.phase {
                Gate::Closing {
                    owner,
                    successor: None,
                    ..
                } => Some(owner),
                Gate::AwaitingHandoff {
                    owner,
                    evidence,
                    successor: None,
                    ..
                } if !matches!(
                    &**evidence,
                    Outcome::Closed {
                        handed_back: true,
                        ..
                    }
                ) =>
                {
                    Some(owner)
                }
                _ => None,
            };
            if !current.is_some_and(|current| current.same_generation(owner)) {
                return Err(io::ErrorKind::PermissionDenied.into());
            }
        }
        let generation = match device
            .recovery_generation
            .filter(|_| device.backend.capabilities().is_some())
        {
            Some(generation) => generation,
            None => {
                let generation = device.backend.acquire(end)?;
                device.recovery_generation = Some(generation);
                generation
            }
        };
        device.backend.fence(generation)?.close()?;
        *fenced = true;
        device.backend.revoke(generation, end)?;
        device.recovery_generation = None;
        Ok("fresh recovery handshake and scoped STOP confirmed on the bound gimbal")
    }
}

struct PreparedGimbalCommand {
    owner: SubmissionAuthority,
    end: Instant,
    command: GimbalCommand,
    max_report_age: Option<Duration>,
}

fn validate_gimbal_command<G: Control + Send + 'static>(
    core: &Core<GimbalDevice<G>>,
    source: &SessionSource,
    connection: Connection<'_>,
    grant: u64,
    command: Command,
    until: BootTime,
) -> io::Result<PreparedGimbalCommand>
where
    G::Fence: 'static,
{
    let owner = core.active(source, connection.id, grant)?;
    let requested = core.deadline(&until)?;
    if owner.until.is_some_and(|end| until.ns > end) {
        return Err(invalid("command outlives grant"));
    }
    let mode = core.gimbal_mode(owner.mode);
    let allowed = |[min, max]: [f32; 2], value: f32| (min..=max).contains(&value);
    let body = mode.body_joints.as_ref();
    let command = match command {
        Command::Gimbal(command)
            if match command {
                GimbalCommand::Stop | GimbalCommand::Calibrate | GimbalCommand::Home => true,
                GimbalCommand::Relative { yaw_deg, pitch_deg } => {
                    allowed(mode.yaw_deg, yaw_deg) && allowed(mode.pitch_deg, pitch_deg)
                }
                GimbalCommand::BindBody => body.is_some(),
                GimbalCommand::BodyJoint { target } => body.is_some_and(|body| match target {
                    GimbalJointTarget::Yaw(degrees) => allowed(mode.yaw_deg, degrees),
                    GimbalJointTarget::Pitch(degrees) => allowed(mode.pitch_deg, degrees),
                    GimbalJointTarget::Roll(degrees) => allowed(body.roll_deg, degrees),
                }),
            } =>
        {
            command
        }
        _ => return Err(invalid("invalid or out-of-range gimbal command")),
    };
    let end = Instant::now()
        .checked_add(mode.command_budget)
        .ok_or_else(|| invalid("invalid configured gimbal command budget"))?
        .min(requested);
    Ok(PreparedGimbalCommand {
        owner,
        end,
        command,
        max_report_age: body.map(|body| body.max_report_age),
    })
}

fn lock_gimbal_device<G: Control + Send + 'static>(
    core: &Core<GimbalDevice<G>>,
    stop: bool,
    end: Instant,
) -> Result<MutexGuard<'_, GimbalDevice<G>>, &'static str>
where
    G::Fence: 'static,
{
    let timeout_message = if stop {
        "gimbal STOP deadline expired waiting for the device owner"
    } else {
        "gimbal device owner is busy"
    };
    core.lock_ordinary_until(end, timeout_message, "gimbal device owner is busy")
        .map_err(|error| match error.kind() {
            io::ErrorKind::TimedOut => timeout_message,
            _ => "gimbal device owner is busy",
        })
}

fn resolve_device_command<G: Control>(
    device: &GimbalDevice<G>,
    command: GimbalCommand,
    max_report_age: Option<Duration>,
) -> Result<DeviceCommand, &'static str> {
    match command {
        GimbalCommand::Stop => Ok(DeviceCommand::Stop),
        GimbalCommand::Calibrate => Ok(DeviceCommand::Calibrate),
        GimbalCommand::Home => Ok(DeviceCommand::Home),
        GimbalCommand::Relative { yaw_deg, pitch_deg } if device.binding_source.is_none() => {
            Ok(DeviceCommand::Relative { yaw_deg, pitch_deg })
        }
        GimbalCommand::BindBody if device.binding_source.is_none() => {
            let sample = device
                .body_sample()
                .ok_or("gimbal attitude source is unavailable")?;
            if !device
                .backend
                .capabilities()
                .as_ref()
                .is_some_and(|caps| caps.supports_body_joints())
                || device
                    .sent_sample
                    .is_none_or(|(source, _)| source != sample.source_generation)
            {
                return Err("gimbal body joints or same-source samples are unavailable");
            }
            Ok(DeviceCommand::BindBody {
                source_generation: sample.source_generation,
            })
        }
        GimbalCommand::BodyJoint { target } if device.binding_source.is_some() => {
            if device
                .body_sample()
                .is_none_or(|sample| Some(sample.source_generation) != device.binding_source)
            {
                return Err("gimbal bound attitude source is unavailable or changed");
            }
            let target = match target {
                GimbalJointTarget::Yaw(degrees) => BodyJointTarget::Yaw(degrees),
                GimbalJointTarget::Pitch(degrees) => BodyJointTarget::Pitch(degrees),
                GimbalJointTarget::Roll(degrees) => BodyJointTarget::Roll(degrees),
            };
            Ok(DeviceCommand::BodyJoint {
                target,
                max_report_age: max_report_age.expect("authorized body axis"),
            })
        }
        _ => Err("gimbal command requires a different body binding state"),
    }
}

fn update_binding_after_submit<G: Control>(
    device: &mut GimbalDevice<G>,
    command: DeviceCommand,
    receipt: &hw::Receipt,
) -> Option<u64> {
    match command {
        DeviceCommand::BindBody { source_generation }
            if receipt.transmission == hw::Transmission::Sent
                && matches!(
                    receipt.adoption,
                    hw::Adoption::Unknown | hw::Adoption::Adopted
                ) =>
        {
            device.binding_source = Some(source_generation);
            Some(source_generation)
        }
        DeviceCommand::Stop | DeviceCommand::Calibrate
            if receipt.transmission == hw::Transmission::Sent =>
        {
            device.withdraw_body_feedback();
            device.binding_source = None;
            None
        }
        _ => None,
    }
}

fn poll_bind_adoption<G: Control + Send + 'static>(
    core: &Core<GimbalDevice<G>>,
    owner: &SubmissionAuthority,
    tx: hw::Transaction,
    source_generation: u64,
    end: Instant,
    receipt: &mut hw::Receipt,
) where
    G::Fence: 'static,
{
    while receipt.adoption == hw::Adoption::Unknown {
        if Instant::now() >= end || owner.expiration.cancelled() {
            break;
        }
        if let Ok(mut device) = core.ordinary.try_lock() {
            if device.binding_source != Some(source_generation)
                || device
                    .body_sample()
                    .is_none_or(|sample| sample.source_generation != source_generation)
            {
                break;
            }
            if let Some(updated) = device.backend.query(tx) {
                *receipt = updated.clone();
                if receipt.adoption == hw::Adoption::NotAdopted {
                    device.withdraw_body_feedback();
                    device.binding_source = None;
                }
            }
        }
        if receipt.adoption == hw::Adoption::Unknown {
            thread::park_timeout(
                Duration::from_millis(1).min(end.saturating_duration_since(Instant::now())),
            );
        }
    }
}

fn close_live_gimbal_grant<G: Control + Send + 'static>(
    core: &Core<GimbalDevice<G>>,
    grant: u64,
    connection_id: u64,
    generation: u64,
) where
    G::Fence: 'static,
{
    let live = {
        let gate = core.gate.lock().unwrap();
        match &gate.phase {
            Gate::Open(current)
                if current.grant == grant
                    && current.connection == Some(connection_id)
                    && current.device == Some(generation) =>
            {
                Some(current.clone())
            }
            _ => None,
        }
    };
    if let Some(live) = live {
        let _ = core.close(&live, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DeviceBinding, Mode, RunBinding, RunConfig, Source, SourceRole};
    use onboard_hardware_sdk::gimbal::{GimbalCapabilities, GimbalStatus, ServiceTiming};
    use onboard_hardware_sdk::{CommandBackend, HardwareBackend};
    use std::collections::{BTreeMap, BTreeSet};

    #[derive(Clone)]
    struct StubFence;

    impl Fence for StubFence {
        fn close(&self) -> io::Result<()> {
            Ok(())
        }
    }

    struct StubGimbal;

    impl HardwareBackend for StubGimbal {
        type Capabilities = Option<Arc<GimbalCapabilities>>;
        type Observation = GimbalStatus;

        fn capabilities(&self) -> &Self::Capabilities {
            &None
        }

        fn read(&mut self, _deadline: Instant) -> io::Result<Self::Observation> {
            Err(io::Error::new(io::ErrorKind::TimedOut, "stub"))
        }
    }

    impl CommandBackend for StubGimbal {
        type Command = DeviceCommand;
        type Receipt = hw::Receipt;

        fn acquire(&mut self, _deadline: Instant) -> io::Result<hw::Generation> {
            Ok(hw::Generation(1))
        }

        fn submit(
            &mut self,
            _transaction: hw::Transaction,
            _command: Self::Command,
            _deadline: Instant,
        ) -> io::Result<Self::Receipt> {
            Err(io::Error::other("stub"))
        }

        fn query(&mut self, _transaction: hw::Transaction) -> Option<&Self::Receipt> {
            None
        }

        fn revoke(&mut self, _generation: hw::Generation, _deadline: Instant) -> io::Result<()> {
            Ok(())
        }
    }

    impl Control for StubGimbal {
        type Fence = StubFence;

        fn service_timing(&self) -> ServiceTiming {
            ServiceTiming {
                service_window: Duration::from_millis(25),
                motion_start_margin: Duration::from_millis(5),
                renewal: None,
            }
        }

        fn fence(&self, _generation: hw::Generation) -> io::Result<Self::Fence> {
            Ok(StubFence)
        }

        fn submit_guarded<G>(
            &mut self,
            _transaction: hw::Transaction,
            _command: Self::Command,
            _deadline: Instant,
            _guard: impl FnOnce() -> io::Result<G>,
        ) -> io::Result<hw::Receipt> {
            Err(io::Error::other("stub"))
        }
    }

    fn open_test_gimbal_core(
        tag: &str,
    ) -> (Arc<Core<GimbalDevice<StubGimbal>>>, std::path::PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("gimbal-lock-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let record = dir.join("control.sqlite");
        let mut sources = BTreeMap::new();
        sources.insert(
            (1000, SourceRole::Independent),
            Source {
                identity: "console".into(),
                generation: 1,
                role: SourceRole::Independent,
                modes: BTreeSet::from(["discrete".to_owned()]),
            },
        );
        let binding = RunBinding {
            config: RunConfig {
                identity: "test-gimbal".into(),
                device: DeviceBinding::Gimbal {
                    resource: "gimbal-0".into(),
                },
                sources,
                modes: vec![Mode {
                    name: "discrete".into(),
                    priority: 1,
                    preempts: BTreeSet::new(),
                    scope: ModeScope::Gimbal(GimbalMode {
                        yaw_deg: [-30.0, 30.0],
                        pitch_deg: [-15.0, 20.0],
                        body_joints: None,
                        service_period: Duration::from_millis(12),
                        status_budget: Duration::from_millis(10),
                        command_budget: Duration::from_secs(120),
                    }),
                }],
                observation_readers: 1,
                max_grant: Duration::from_secs(3600),
                protection_budget: Duration::from_secs(1),
            },
            valid_for: Duration::from_secs(3600),
            reclaim_after: Duration::from_secs(3600),
        };
        let core =
            Core::open_gimbal_with_body(binding, &record, || Ok((StubGimbal, None))).unwrap();
        (core, dir)
    }

    #[test]
    fn lock_gimbal_device_waits_for_release_and_distinguishes_stop_timeout() {
        let (core, dir) = open_test_gimbal_core("lock");
        let holder = core.ordinary.lock().unwrap();
        let non_stop = lock_gimbal_device(&core, false, Instant::now() + Duration::from_millis(5));
        assert_eq!(non_stop.err(), Some("gimbal device owner is busy"));
        let stop = lock_gimbal_device(&core, true, Instant::now() + Duration::from_millis(5));
        assert_eq!(
            stop.err(),
            Some("gimbal STOP deadline expired waiting for the device owner")
        );
        let core_bg = Arc::clone(&core);
        let waiter = thread::spawn(move || {
            lock_gimbal_device(&core_bg, false, Instant::now() + Duration::from_millis(250)).is_ok()
        });
        thread::sleep(Duration::from_millis(15));
        drop(holder);
        assert!(waiter.join().unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
