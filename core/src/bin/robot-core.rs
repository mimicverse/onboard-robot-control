// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! `robot-core` — Pure 50 Hz hard real-time safety and policy kernel daemon (`v0.6.0`).
//!
//! Strict two-thread isolation:
//! - **`rt-50hz` thread**: Exclusively runs `hal_rt` `SOCK_SEQPACKET` + `RobotKernel::tick_rt` +
//!   preloaded warmed `InferenceWorker` + non-blocking fixed-slot bridge publication (ZERO control
//!   socket I/O, ZERO JSON codecs, ZERO disk I/O, ZERO `ClearEStop` waits).
//! - **`control-ipc` thread**: Exclusively handles `control.sock` JSON-RPC (`SO_PEERCRED`),
//!   off-RT command preparation, and `ClearEStop` confirmation waiting.

use onboard_hardware_sdk::{
    hal_rt::{
        DeviceState, HAL_CAP_BODY_JOINTS, HAL_CAP_GIMBAL, HAL_CAP_IMU, HAL_CAP_PRESSURE,
        HAL_CAP_SIMULATION, HAL_CAP_TOUCH, HalRtChannel, HalRtFrame, HelloOutcome,
    },
    release::ActiveRelease,
};
use onboard_robot_control_core::{
    ControlPeerPolicy, ControlServerPool, CoreConfig, HalHandshakeIdentity, HalSessionBinding,
    KernelIdentity, MAX_CONTROL_CLIENTS, PolicyPreloadOptions, PreloadRequest, RobotKernel,
    RtSharedBridge, SeqPacketStream, TargetDomain, ValidatedBaseConfig, bind_control_socket,
    cold_check_config, connect_hal_verified_with_retry, load_and_validate_base_config,
    perform_hal_hello_raw, preload_policies, unlink_control_socket_if_owned, verify_hello_resp,
};
use onboard_robot_control_policy::{
    RT_LOOP_FIFO_PRIORITY, RtPriorityOutcome, boost_current_thread_rt_priority,
};
use onboard_robot_control_sdk::{TerminationReason, monotonic_ns};
use std::{
    env, fs, io,
    os::unix::{
        fs::MetadataExt,
        io::{AsRawFd, RawFd},
        net::UnixListener,
    },
    path::PathBuf,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Maximum CSPRNG draws allowed to obtain a non-zero 128-bit `core_instance_id`.
const MAX_INSTANCE_ID_DRAWS: usize = 4;
/// Minimum poll timeout (ms) for idle RT and control IPC waits.
const MIN_POLL_TIMEOUT_MS: libc::c_int = 1;
/// Upper bound on idle control IPC poll timeout (ms) to keep shutdown/idle sweeps responsive.
const MAX_CONTROL_IPC_POLL_TIMEOUT_MS: libc::c_int = 5;
/// Divider deriving idle control IPC poll timeout from one control period.
const CONTROL_IPC_POLL_PERIOD_DIVISOR: u64 = 4;
/// Control-period multiplier bounding initial HAL `DeviceState` seed wait.
const INITIAL_STATE_SEED_PERIOD_MULT: u64 = 5;
const MIN_INITIAL_STATE_SEED_WAIT: Duration = Duration::from_millis(50);
const MAX_INITIAL_STATE_SEED_WAIT: Duration = Duration::from_millis(500);
/// Poll sleep step while waiting on non-blocking HAL socket for initial `DeviceState` seed.
const INITIAL_STATE_SEED_POLL_SLEEP: Duration = Duration::from_millis(1);
/// Maximum wait for HAL socket readiness (`ENOENT` / `ECONNREFUSED`) during cold daemon startup.
const HAL_CONNECT_RETRY_TIMEOUT: Duration = Duration::from_secs(5);
/// Backoff interval between cold-startup HAL socket connect retries.
const HAL_CONNECT_RETRY_BACKOFF: Duration = Duration::from_millis(100);

fn rt_idle_poll_timeout_ms(period_ns: u64) -> libc::c_int {
    let ms = (period_ns / 1_000_000).clamp(MIN_POLL_TIMEOUT_MS as u64, libc::c_int::MAX as u64);
    ms as libc::c_int
}

fn control_ipc_poll_timeout_ms(period_ns: u64) -> libc::c_int {
    let ms = (period_ns / 1_000_000 / CONTROL_IPC_POLL_PERIOD_DIVISOR).clamp(
        MIN_POLL_TIMEOUT_MS as u64,
        MAX_CONTROL_IPC_POLL_TIMEOUT_MS as u64,
    );
    ms as libc::c_int
}

fn initial_state_seed_wait(period_ns: u64) -> Duration {
    Duration::from_nanos(period_ns.saturating_mul(INITIAL_STATE_SEED_PERIOD_MULT))
        .clamp(MIN_INITIAL_STATE_SEED_WAIT, MAX_INITIAL_STATE_SEED_WAIT)
}

extern "C" fn handle_shutdown_signal(_sig: libc::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    let handler = handle_shutdown_signal as *const () as libc::sighandler_t;
    // SAFETY: `handle_shutdown_signal` only performs an async-signal-safe atomic store.
    unsafe {
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }
}

const USAGE: &str = "\
Usage: robot-core --config <path> [OPTIONS]

Options:
  --config <path>   Path to robot-core JSON configuration file (required)
  --check-config    Validate configuration and policy contracts, then exit
  --mlockall        Lock process memory into RAM for hard real-time operation
  -h, --help        Print this help message and exit";

struct CliArgs {
    config: PathBuf,
    check_config: bool,
    mlockall: bool,
}

enum CliAction {
    Help,
    Run(CliArgs),
}

fn parse_args() -> Result<CliAction, String> {
    let mut args = env::args().skip(1);
    let mut config: Option<PathBuf> = None;
    let mut check_config = false;
    let mut mlockall = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" => {
                let Some(path) = args.next() else {
                    return Err("--config requires a file path".into());
                };
                config = Some(PathBuf::from(path));
            }
            "--check-config" => check_config = true,
            "--mlockall" => mlockall = true,
            "--help" | "-h" => return Ok(CliAction::Help),
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    let config = config.ok_or_else(|| "missing required flag: --config <path>".to_owned())?;
    Ok(CliAction::Run(CliArgs {
        config,
        check_config,
        mlockall,
    }))
}

fn fill_os_random(buf: &mut [u8]) -> io::Result<()> {
    let mut offset = 0usize;
    while offset < buf.len() {
        // SAFETY: `buf[offset..]` is a valid writable byte slice for the duration of
        // `libc::getrandom`, which writes at most `buf.len() - offset` bytes.
        let rc = unsafe {
            libc::getrandom(
                buf[offset..].as_mut_ptr().cast::<libc::c_void>(),
                buf.len() - offset,
                0,
            )
        };
        if rc > 0 {
            offset += rc as usize;
            continue;
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
    Ok(())
}

/// Generates a fresh per-process 128-bit CSPRNG `core_instance_id` via OS `getrandom(2)`,
/// failing closed on error or zero draw.
fn generate_core_instance_id() -> io::Result<u128> {
    let mut buf = [0u8; 16];
    for _ in 0..MAX_INSTANCE_ID_DRAWS {
        fill_os_random(&mut buf)?;
        let id = u128::from_be_bytes(buf);
        if id != 0 {
            return Ok(id);
        }
    }
    Err(io::Error::other(
        "failed to generate non-zero 128-bit core_instance_id from OS CSPRNG",
    ))
}

fn lock_memory_if_requested(enable: bool) -> io::Result<()> {
    if !enable {
        return Ok(());
    }
    // SAFETY: `libc::mlockall` with standard POSIX flags `MCL_CURRENT | MCL_FUTURE` has no
    // memory-aliasing preconditions and simply requests page locking from the kernel.
    let rc = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn wait_for_rt_events(hal_fd: RawFd, wakeup_fd: Option<RawFd>, poll_timeout_ms: libc::c_int) {
    let mut fds = [
        libc::pollfd {
            fd: hal_fd,
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: wakeup_fd.unwrap_or(-1),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    let nfds: libc::nfds_t = if wakeup_fd.is_some() { 2 } else { 1 };
    // SAFETY: `fds` is a valid stack array containing at least `nfds` initialized `libc::pollfd`
    // entries; `libc::poll` reads `fd`/`events` and writes only `revents` within that slice.
    let _ = unsafe { libc::poll(fds.as_mut_ptr(), nfds, poll_timeout_ms) };
}

/// Dedicated 50 Hz hard real-time thread: ONLY HAL `SOCK_SEQPACKET` + `RobotKernel`
/// + warmed `InferenceWorker` + non-blocking fixed-slot bridge publication.
fn run_rt_thread(
    mut hal: HalRtChannel<SeqPacketStream>,
    mut kernel: RobotKernel,
    bridge: Arc<RtSharedBridge>,
    period_ns: u64,
    mut last_ticked_slot: u64,
    mut seen_first_state: bool,
    prio_tx: SyncSender<RtPriorityOutcome>,
) -> io::Result<()> {
    let rt_prio = boost_current_thread_rt_priority(RT_LOOP_FIFO_PRIORITY);
    let _ = prio_tx.send(rt_prio);
    // Drop startup channel sender before entering the 50 Hz RT loop.
    drop(prio_tx);
    let hal_fd = hal.transport().as_raw_fd();
    let wakeup_fd = bridge.wakeup_raw_fd();
    let poll_timeout_ms = rt_idle_poll_timeout_ms(period_ns);
    let mut run_result = Ok(());
    while !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
        // Drain bridge wakeup eventfd BEFORE polling mailbox so any concurrent submission
        // re-arms the eventfd and immediately breaks out of `wait_for_rt_events`.
        bridge.drain_rt_wakeup_rt();
        let mut did_work = false;

        // 1. Drain ALL currently queued HAL frames into a stack Option<DeviceState>.
        //    Every intermediate frame passes through `observe_safety_only_rt` so ZERO E-Stop or
        //    safety-fault transitions are missed; `tick_rt` runs ONCE on the latest queued state.
        let mut hal_fatal = None;
        let mut latest_state: Option<DeviceState> = None;
        let mut slow_updated = false;
        loop {
            match hal.recv_frame() {
                Ok(HalRtFrame::DeviceState(state)) => {
                    did_work = true;
                    if !kernel.matches_hal_epoch(&state) {
                        kernel.revoke_all_on_fault_rt(TerminationReason::SafetyFault);
                        bridge.publish_snapshot_rt(*kernel.rt_snapshot());
                        latest_state = None;
                        hal_fatal = Some(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "HAL DeviceState epoch mismatch with handshake binding",
                        ));
                        break;
                    }
                    if let Some(prev) = latest_state.replace(state) {
                        kernel.observe_safety_only_rt(&prev, monotonic_ns());
                    }
                }
                Ok(HalRtFrame::SlowSensors(slow)) => {
                    did_work = true;
                    kernel.observe_slow_sensors_rt(&slow);
                    slow_updated = true;
                }
                Ok(_) => {
                    did_work = true;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    hal_fatal = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = hal_fatal {
            if let Some(state) = latest_state {
                kernel.observe_device_state_rt(&state);
                bridge.publish_snapshot_rt(*kernel.rt_snapshot());
            } else if slow_updated {
                bridge.publish_snapshot_rt(*kernel.rt_snapshot());
            }
            if !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
                run_result = Err(err);
            }
            break;
        }
        if let Some(state) = latest_state {
            let now_ns = monotonic_ns();
            if !seen_first_state || state.slot > last_ticked_slot {
                last_ticked_slot = state.slot;
                seen_first_state = true;
                let out = kernel.tick_rt(&state, now_ns, &mut hal);
                if let Some(err) = out.worker_error {
                    bridge.record_worker_error_rt(state.slot, err, out.worker_miss_diag);
                }
            } else {
                kernel.observe_duplicate_or_regressed_slot_rt(&state, now_ns);
            }
            bridge.publish_snapshot_rt(*kernel.rt_snapshot());
        } else if slow_updated {
            bridge.publish_snapshot_rt(*kernel.rt_snapshot());
        }

        // 2. Non-blockingly poll one pending pre-prepared single-flight command.
        if bridge.poll_and_handle_command_rt(&mut kernel, &mut hal) {
            did_work = true;
        }

        if !did_work && !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            wait_for_rt_events(hal_fd, wakeup_fd, poll_timeout_ms);
        }
    }
    bridge.mark_rt_exited();
    drop(kernel);
    run_result
}

fn connect_and_handshake_hal(
    cfg: &CoreConfig,
    hal_uid: u32,
    active_release: &ActiveRelease,
    boot_id: u128,
) -> io::Result<(HalRtChannel<SeqPacketStream>, HalSessionBinding)> {
    // Compute required HAL capabilities dynamically from target domain, policies, and gimbal.
    let mut requested_capabilities = HAL_CAP_BODY_JOINTS;
    if !cfg.policies.is_empty() {
        requested_capabilities |= HAL_CAP_IMU;
    }
    if cfg.enable_gimbal {
        requested_capabilities |= HAL_CAP_GIMBAL;
    }
    if cfg.target_domain == TargetDomain::Simulation {
        requested_capabilities |= HAL_CAP_SIMULATION;
    }

    // Verify HAL server peer UID via SO_PEERCRED before exchanging handshake frames, retrying
    // transient cold-startup ENOENT/ECONNREFUSED up to `HAL_CONNECT_RETRY_TIMEOUT`.
    // Regardless of target domain, probe optional slow sensors (pressure/touch) and fall back
    // cleanly on `REJECT_CAPABILITY_MISSING` to support pressure+touch, pressure-only, touch-only,
    // or neither based purely on HAL capability advertisement.
    let make_identity = |caps: u64| HalHandshakeIdentity {
        client_boot_id: boot_id,
        requested_capabilities: caps,
        platform_digest: active_release.platform_digest,
        approval_digest: active_release.approval_digest,
        catalog_generation: active_release.catalog_generation,
    };
    let connect_deadline = Instant::now() + HAL_CONNECT_RETRY_TIMEOUT;
    let candidates = [
        requested_capabilities | HAL_CAP_PRESSURE | HAL_CAP_TOUCH,
        requested_capabilities | HAL_CAP_PRESSURE,
        requested_capabilities | HAL_CAP_TOUCH,
        requested_capabilities,
    ];
    for (idx, &caps) in candidates.iter().enumerate() {
        let identity = make_identity(caps);
        let remaining = connect_deadline.saturating_duration_since(Instant::now());
        let transport = connect_hal_verified_with_retry(
            &cfg.hal_rt_socket,
            hal_uid,
            remaining,
            HAL_CONNECT_RETRY_BACKOFF,
            || SHUTDOWN_REQUESTED.load(Ordering::Relaxed),
        )?;
        let mut hal = HalRtChannel::new(transport);
        let resp = perform_hal_hello_raw(&mut hal, &identity)?;
        match verify_hello_resp(&identity, &resp) {
            Ok(binding) => {
                hal.transport_mut().set_nonblocking(true)?;
                return Ok((hal, binding));
            }
            Err(_)
                if idx + 1 < candidates.len()
                    && resp.outcome == HelloOutcome::REJECT_CAPABILITY_MISSING =>
            {
                drop(hal);
            }
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::PermissionDenied,
        "HAL handshake failed across all capability probe candidates",
    ))
}

fn seed_initial_device_state(
    hal: &mut HalRtChannel<SeqPacketStream>,
    kernel: &mut RobotKernel,
    period_ns: u64,
) -> io::Result<(u64, bool)> {
    // Seed initial DeviceState from HAL (bounded period-derived wait) before exposing control.sock.
    let seed_deadline = Instant::now() + initial_state_seed_wait(period_ns);
    while !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) && Instant::now() < seed_deadline {
        match hal.recv_frame() {
            Ok(HalRtFrame::DeviceState(state)) => {
                if !kernel.matches_hal_epoch(&state) {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "HAL initial DeviceState epoch mismatch with handshake binding",
                    ));
                }
                kernel.observe_device_state_rt(&state);
                return Ok((state.slot, true));
            }
            Ok(HalRtFrame::SlowSensors(slow)) => {
                kernel.observe_slow_sensors_rt(&slow);
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(INITIAL_STATE_SEED_POLL_SLEEP);
            }
            Err(err) => return Err(err),
        }
    }
    Ok((0, false))
}

fn run_control_ipc_loop(
    listener: &UnixListener,
    peer_policy: ControlPeerPolicy,
    bridge: &RtSharedBridge,
    period_ns: u64,
) {
    let listener_fd = listener.as_raw_fd();
    let ipc_wakeup_fd = bridge.ipc_wakeup_raw_fd();
    let poll_timeout_ms = control_ipc_poll_timeout_ms(period_ns);
    let mut pool = ControlServerPool::with_defaults(peer_policy);
    let mut pfds = [libc::pollfd {
        fd: -1,
        events: libc::POLLIN,
        revents: 0,
    }; MAX_CONTROL_CLIENTS + 2];
    let mut client_fds = [-1 as RawFd; MAX_CONTROL_CLIENTS];

    while !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) && bridge.is_rt_alive() {
        // Never unconditionally reclaim replies here; only `ControlServerPool`
        // may reclaim orphaned replies when no client is awaiting an RT reply (`!rt_busy`).
        if let Some(rep) = bridge.poll_worker_error_off_rt() {
            eprintln!(
                "robot-core: policy inference revoked at slot {} (policy_idx={}): error={:?} failure={} (wakeup={}us eval={}us total={}us budget={}us)",
                rep.slot,
                rep.diag.policy_idx,
                rep.error,
                rep.diag.failure_kind.as_str(),
                rep.diag.wakeup_us,
                rep.diag.eval_us,
                rep.diag.total_us,
                rep.diag.budget_us
            );
        }

        let client_count = pool.client_raw_fds(&mut client_fds);
        pfds[0] = libc::pollfd {
            fd: listener_fd,
            events: libc::POLLIN,
            revents: 0,
        };
        pfds[1] = libc::pollfd {
            fd: ipc_wakeup_fd.unwrap_or(-1),
            events: if ipc_wakeup_fd.is_some() {
                libc::POLLIN
            } else {
                0
            },
            revents: 0,
        };
        for i in 0..client_count {
            let events = if pool.client_wants_write(i) {
                libc::POLLOUT
            } else if pool.client_wants_read(i) {
                libc::POLLIN
            } else {
                0
            };
            pfds[i + 2] = libc::pollfd {
                fd: client_fds[i],
                events,
                revents: 0,
            };
        }
        let nfds = (client_count + 2) as libc::nfds_t;
        // SAFETY: `pfds` is a stack array of `MAX_CONTROL_CLIENTS + 2 >= nfds` initialized
        // `libc::pollfd` entries; `libc::poll` reads `fd`/`events` and writes only `revents`.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), nfds, poll_timeout_ms) };
        let now = Instant::now();
        if rc > 0 {
            if (pfds[1].revents & libc::POLLIN) != 0 {
                bridge.drain_ipc_wakeup_off_rt();
            }
            let mut ready_mask = 0u32;
            let mut invalid_mask = 0u32;
            for i in 0..client_count {
                let rev = pfds[i + 2].revents;
                let hung_up_while_waiting = (rev & (libc::POLLHUP | libc::POLLERR)) != 0
                    && !pool.client_wants_read(i)
                    && !pool.client_wants_write(i);
                if (rev & libc::POLLNVAL) != 0 || hung_up_while_waiting {
                    invalid_mask |= 1u32 << i;
                } else if (rev & (libc::POLLIN | libc::POLLOUT | libc::POLLHUP | libc::POLLERR))
                    != 0
                {
                    ready_mask |= 1u32 << i;
                }
            }
            if ready_mask != 0 || invalid_mask != 0 {
                let _ = pool.service_ready_mask(ready_mask, invalid_mask, bridge, now);
            }
            if (pfds[0].revents & libc::POLLIN) != 0 {
                let _ = pool.accept_pending(listener, bridge, now);
            }
        }
        let _ = pool.advance_pending_rpcs(bridge, now);
        let _ = pool.sweep_idle(now);
    }
}

fn run_daemon(cli: CliArgs) -> io::Result<()> {
    if cli.check_config {
        let (_, _, report) = cold_check_config(&cli.config)?;
        let json = serde_json::to_string_pretty(&report).map_err(io::Error::other)?;
        println!("{json}");
        return Ok(());
    }
    let ValidatedBaseConfig {
        config: cfg,
        resolved_app_uid,
        resolved_hal_uid,
        active_release,
        digests,
        body_limits_rad: body_limits,
        gimbal_joints,
        gimbal_limits_rad,
    } = load_and_validate_base_config(&cli.config)?;

    install_signal_handlers();
    lock_memory_if_requested(cli.mlockall)?;

    // Single-pass streaming preload & warmup: reuses already-verified body & gimbal limits off-RT.
    let onboard_robot_control_core::PreloadOutcome {
        catalog,
        prep_table: policy_table,
    } = preload_policies(PreloadRequest {
        entries: &cfg.policies,
        joint_names: &cfg.joint_names,
        active_release: &active_release,
        config_approval_digest: digests.approval_digest_sha256,
        options: PolicyPreloadOptions {
            ort_library_path: cfg.ort_library_path.as_deref(),
            timing: cfg.timing,
            base_dir: None,
            target_domain: cfg.target_domain,
            body_limits_rad: &body_limits,
            gimbal_joints: &gimbal_joints,
            gimbal_limits_rad: &gimbal_limits_rad,
        },
    })?;

    // Fresh per-process 128-bit CSPRNG instance ID (never reuses OS boot_id across restarts).
    let boot_id = generate_core_instance_id()?;
    let (mut hal, binding) =
        connect_and_handshake_hal(&cfg, resolved_hal_uid, &active_release, boot_id)?;

    let mut kernel = RobotKernel::new(
        KernelIdentity {
            boot_id,
            hal_boot_id: binding.hal_boot_id,
            active_release,
            connection_epoch: binding.connection_epoch,
            hal_capabilities: binding.capabilities,
            joint_names: cfg.joint_names.clone(),
            topology_sha256: digests.topology_sha256,
            calibration_sha256: digests.calibration_sha256,
            resolved_limits_sha256: digests.resolved_limits_sha256,
            body_limits_rad: body_limits,
        },
        catalog,
        cfg.timing,
    )?;

    let period_ns = cfg.timing.period_ns;
    let (last_ticked_slot, seen_first_state) =
        seed_initial_device_state(&mut hal, &mut kernel, period_ns)?;

    let platform_info = kernel.build_platform_info();
    let worker_rt_prio = kernel.worker_rt_priority();
    let bridge = Arc::new(RtSharedBridge::try_with_platform_info(
        *kernel.rt_snapshot(),
        policy_table,
        platform_info,
    )?);
    let (rt_prio_tx, rt_prio_rx) = mpsc::sync_channel::<RtPriorityOutcome>(1);
    let rt_bridge = Arc::clone(&bridge);
    let rt_handle = thread::Builder::new()
        .name("rt-50hz".to_owned())
        .spawn(move || {
            run_rt_thread(
                hal,
                kernel,
                rt_bridge,
                period_ns,
                last_ticked_slot,
                seen_first_state,
                rt_prio_tx,
            )
        })?;

    // Capture and verify real-time thread scheduling & eventfd readiness BEFORE binding control.sock.
    let rt_prio = match rt_prio_rx.recv() {
        Ok(outcome) => outcome,
        Err(_) => {
            SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
            bridge.notify_rt_wakeup();
            let _ = rt_handle.join();
            return Err(io::Error::other(
                "rt-50hz thread exited before reporting RT scheduling outcome",
            ));
        }
    };
    drop(rt_prio_rx);

    let eventfd_ready = bridge.wakeup_raw_fd().is_some() && bridge.ipc_wakeup_raw_fd().is_some();
    let worker_prio_label = match worker_rt_prio {
        Some(p) => format!("{p:?}"),
        None => "not_spawned".to_owned(),
    };
    eprintln!(
        "robot-core: startup domain={:?} rt-50hz={rt_prio:?} ort-worker={worker_prio_label} mlockall={} eventfd={} hal_caps=0x{:x}",
        cfg.target_domain, cli.mlockall, eventfd_ready, binding.capabilities
    );

    let rt_fifo_ok = rt_prio.is_sched_fifo();
    let worker_fifo_ok = worker_rt_prio.is_none_or(RtPriorityOutcome::is_sched_fifo);
    if !rt_fifo_ok || !worker_fifo_ok {
        if cfg.enforces_rt_scheduling() {
            SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
            bridge.notify_rt_wakeup();
            let _ = rt_handle.join();
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "required SCHED_FIFO real-time scheduling not attained (domain={:?}, require_rt_scheduling={}, rt-50hz={rt_prio:?}, ort-worker={worker_prio_label})",
                    cfg.target_domain, cfg.require_rt_scheduling
                ),
            ));
        }
        eprintln!(
            "robot-core: warning: running without SCHED_FIFO in {:?} mode (rt-50hz={rt_prio:?}, ort-worker={worker_prio_label})",
            cfg.target_domain
        );
    }

    // Non-RT Control/IPC thread: binds control.sock & serves all JSON-RPC traffic.
    let listener = bind_control_socket(&cfg.control_socket)?;
    let sock_meta = fs::symlink_metadata(&cfg.control_socket)?;
    let bound_dev_ino = (sock_meta.dev(), sock_meta.ino());
    listener.set_nonblocking(true)?;
    let peer_policy = ControlPeerPolicy {
        app_uid: resolved_app_uid,
    };
    run_control_ipc_loop(&listener, peer_policy, &bridge, period_ns);

    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
    bridge.notify_rt_wakeup();
    drop(listener);
    let _ = unlink_control_socket_if_owned(&cfg.control_socket, bound_dev_ino);

    match rt_handle.join() {
        Ok(res) => res,
        Err(_) => Err(io::Error::other("rt-50hz thread panicked")),
    }
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(CliAction::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(CliAction::Run(c)) => c,
        Err(msg) => {
            eprintln!("robot-core: {msg}");
            return ExitCode::from(2);
        }
    };
    match run_daemon(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("robot-core: {err}");
            ExitCode::FAILURE
        }
    }
}
