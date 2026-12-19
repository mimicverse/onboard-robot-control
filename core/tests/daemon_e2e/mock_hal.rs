// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! In-process `AF_UNIX + SOCK_SEQPACKET` mock HAL server mimicking `sim-hald` for `daemon_e2e`.

use onboard_hardware_sdk::{
    hal_rt::{
        ActuationFrame, ActuationMode, DeviceEpoch, DeviceGuardSnapshot, DeviceState,
        GimbalCmdKind, GimbalCmdOutcome, GimbalFeedback, GimbalFrame, GimbalRunState,
        HAL_CAP_BODY_JOINTS, HAL_CAP_GIMBAL, HAL_CAP_IMU, HAL_CAP_SIMULATION,
        HAL_RT_PROTOCOL_VERSION, HalRtChannel, HalRtFrame, HelloOutcome, HelloResp,
        HelloSessionBinding, MAX_BODY_JOINTS, MAX_GIMBAL_AXES, OutputEvidence, RejectCode,
        VALID_BODY_JOINT_MASK,
    },
    release::ActiveRelease,
};
use onboard_robot_control_sdk::{SeqPacketListener, monotonic_ns};
use std::{
    io,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub const MOCK_HAL_BOOT_ID: u128 = 0xAA00_1122;

pub struct SharedHalState {
    pub release: ActiveRelease,
    pub connection_epoch: u64,
    pub slot: u64,
    pub estop_epoch: u64,
    pub estop_latched: bool,
    pub output_inhibited: bool,
    pub torque_on_mask: u32,
    pub output_generation: u64,
    pub latched_valid_until_ns: u64,
    pub positions: [f32; MAX_BODY_JOINTS],
    pub hold_frames_received: usize,
    pub clear_estop_received: usize,
    pub last_hold_frame: Option<ActuationFrame>,
    pub gimbal_frames_received: usize,
    pub last_gimbal_frame: Option<GimbalFrame>,
    pub gimbal_run_state: GimbalRunState,
    pub gimbal_stop_confirmed: bool,
    pub gimbal_cmd_slot: u64,
    pub gimbal_cmd_outcome: GimbalCmdOutcome,
    pub gimbal_target: [f32; MAX_GIMBAL_AXES],
    pub last_client_boot_id: u128,
    pub clear_ack_seq: u64,
    pub clear_reject_code: u16,
}

impl SharedHalState {
    fn new(release: ActiveRelease) -> Self {
        Self {
            release,
            connection_epoch: 1,
            slot: 1,
            estop_epoch: 0,
            estop_latched: false,
            output_inhibited: false,
            torque_on_mask: 0,
            output_generation: 0,
            latched_valid_until_ns: 0,
            positions: [0.0; MAX_BODY_JOINTS],
            hold_frames_received: 0,
            clear_estop_received: 0,
            last_hold_frame: None,
            gimbal_frames_received: 0,
            last_gimbal_frame: None,
            gimbal_run_state: GimbalRunState::Stopped,
            gimbal_stop_confirmed: true,
            gimbal_cmd_slot: 0,
            gimbal_cmd_outcome: GimbalCmdOutcome::None,
            gimbal_target: [0.0; MAX_GIMBAL_AXES],
            last_client_boot_id: 0,
            clear_ack_seq: 0,
            clear_reject_code: 0,
        }
    }

    fn snapshot(&self, now_ns: u64) -> DeviceState {
        let mut s = DeviceState {
            epoch: DeviceEpoch {
                hal_boot_id: MOCK_HAL_BOOT_ID,
                connection_epoch: self.connection_epoch,
            },
            slot: self.slot,
            safety: DeviceGuardSnapshot {
                valid_until_ns: self.latched_valid_until_ns,
                estop_epoch: self.estop_epoch,
                last_estop_trip_id: 0,
                clear_ack_seq: self.clear_ack_seq,
                clear_reject_code: self.clear_reject_code,
                estop_latched: self.estop_latched,
                output_inhibited: self.output_inhibited,
                boot_inhibited: false,
                fault_mask: 0,
                unconfirmed_mask: 0,
            },
            output: OutputEvidence {
                slot: self.slot,
                output_generation: self.output_generation,
                sent_mask: self.torque_on_mask,
                verified_mask: self.torque_on_mask,
                unknown_mask: 0,
                dispatched_at_ns: now_ns,
            },
            gimbal: GimbalFeedback {
                sample_ns: now_ns,
                valid_mask: 0x7,
                fault_code: 0,
                position_rad: self.gimbal_target,
                commanded_rad: self.gimbal_target,
                uncertainty_rad: [0.0; MAX_GIMBAL_AXES],
                run_state: self.gimbal_run_state,
                stop_confirmed: self.gimbal_stop_confirmed,
                calibrated_mask: 0x7,
                cmd_slot: self.gimbal_cmd_slot,
                cmd_outcome: self.gimbal_cmd_outcome,
            },
            ..DeviceState::default()
        };
        s.body.sample_ns = now_ns;
        s.body.valid_mask = VALID_BODY_JOINT_MASK;
        s.body.torque_on_mask = self.torque_on_mask;
        s.body.position_rad = self.positions;
        s.imu.sample_start_ns = now_ns;
        s.imu.sample_end_ns = now_ns;
        s.imu.valid = true;
        s.imu.projected_gravity = [0.0, 0.0, -1.0];
        s.imu.orientation_xyzw = [0.0, 0.0, 0.0, 1.0];
        s
    }
}

pub struct MockHalServer {
    pub state: Arc<Mutex<SharedHalState>>,
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl MockHalServer {
    pub fn spawn(hal_sock: &Path, release: ActiveRelease) -> Self {
        let state = Arc::new(Mutex::new(SharedHalState::new(release)));
        let stop = Arc::new(AtomicBool::new(false));
        let listener = SeqPacketListener::bind(hal_sock, 0o600).unwrap();

        let state_srv = Arc::clone(&state);
        let stop_srv = Arc::clone(&stop);
        let handle = thread::spawn(move || serve_hal_loop(listener, state_srv, stop_srv));
        Self {
            state,
            stop,
            handle,
        }
    }

    pub fn stop_and_join(self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = self.handle.join();
    }
}

fn serve_hal_loop(
    listener: SeqPacketListener,
    state: Arc<Mutex<SharedHalState>>,
    stop: Arc<AtomicBool>,
) {
    let advertised_caps = HAL_CAP_BODY_JOINTS | HAL_CAP_IMU | HAL_CAP_GIMBAL | HAL_CAP_SIMULATION;
    let mut ch = loop {
        let client_stream = listener.accept().expect("accept robot-core");
        client_stream.set_nonblocking(true).unwrap();
        let mut ch = HalRtChannel::new(client_stream);
        let deadline = Instant::now() + Duration::from_secs(5);
        let req = loop {
            match ch.recv_frame() {
                Ok(HalRtFrame::HelloReq(req)) => break req,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(2));
                }
                other => panic!("expected HelloReq, got {other:?}"),
            }
        };
        assert_ne!(
            req.requested_capabilities & HAL_CAP_SIMULATION,
            0,
            "simulation-mode robot-core MUST request HAL_CAP_SIMULATION"
        );
        assert_ne!(
            req.requested_capabilities & HAL_CAP_GIMBAL,
            0,
            "enable_gimbal=true robot-core MUST request HAL_CAP_GIMBAL"
        );
        if (req.requested_capabilities & !advertised_caps) != 0 {
            let reject_resp = HelloResp {
                protocol_version: HAL_RT_PROTOCOL_VERSION,
                role: req.role,
                client_boot_id: req.client_boot_id,
                outcome: HelloOutcome::REJECT_CAPABILITY_MISSING,
            };
            ch.send_frame(&HalRtFrame::HelloResp(reject_resp)).unwrap();
            continue;
        }
        let hello_resp = {
            let mut g = state.lock().unwrap();
            g.last_client_boot_id = req.client_boot_id;
            HelloResp {
                protocol_version: HAL_RT_PROTOCOL_VERSION,
                role: req.role,
                client_boot_id: req.client_boot_id,
                outcome: HelloOutcome::Accepted(HelloSessionBinding {
                    hal_boot_id: MOCK_HAL_BOOT_ID,
                    connection_epoch: g.connection_epoch,
                    capabilities: advertised_caps,
                    platform_digest: g.release.platform_digest,
                    approval_digest: g.release.approval_digest,
                    catalog_generation: g.release.catalog_generation,
                }),
            }
        };
        ch.send_frame(&HalRtFrame::HelloResp(hello_resp)).unwrap();
        break ch;
    };

    let mut next_tick = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        while let Ok(frame) = ch.recv_frame() {
            let now = monotonic_ns();
            if let Some(snap) = handle_client_frame(&state, frame, now) {
                let _ = ch.send_frame(&HalRtFrame::DeviceState(snap));
            }
        }
        if Instant::now() >= next_tick {
            let now = monotonic_ns();
            let snap = {
                let mut g = state.lock().unwrap();
                g.slot += 1;
                g.snapshot(now)
            };
            if ch.send_frame(&HalRtFrame::DeviceState(snap)).is_err() {
                break;
            }
            next_tick = Instant::now() + Duration::from_millis(20);
        }
        thread::sleep(Duration::from_millis(2));
    }
}

fn handle_client_frame(
    state: &Mutex<SharedHalState>,
    frame: HalRtFrame,
    now_ns: u64,
) -> Option<DeviceState> {
    let mut g = state.lock().unwrap();
    match frame {
        HalRtFrame::ActuationFrame(act) => {
            if act.mode == ActuationMode::HoldPosition
                && !g.estop_latched
                && !g.output_inhibited
                && act.header.connection_epoch == g.connection_epoch
            {
                g.torque_on_mask = act.active_mask;
                g.output_generation = act.header.generation;
                g.latched_valid_until_ns = act.header.adopt_by_ns;
                g.hold_frames_received += 1;
                g.last_hold_frame = Some(act);
                g.positions = act.target_rad;
            } else {
                g.torque_on_mask = 0;
                g.latched_valid_until_ns = 0;
            }
            Some(g.snapshot(now_ns))
        }
        HalRtFrame::GimbalFrame(gf) => {
            if gf.cmd == GimbalCmdKind::Stop {
                g.gimbal_run_state = GimbalRunState::Stopped;
                g.gimbal_stop_confirmed = true;
                g.gimbal_cmd_slot = gf.header.slot;
                g.gimbal_cmd_outcome = GimbalCmdOutcome::Completed;
                g.gimbal_frames_received += 1;
                g.last_gimbal_frame = Some(gf);
            } else if !g.estop_latched
                && !g.output_inhibited
                && gf.header.connection_epoch == g.connection_epoch
            {
                match gf.cmd {
                    GimbalCmdKind::Home => {
                        g.gimbal_run_state = GimbalRunState::Running;
                        g.gimbal_stop_confirmed = false;
                        g.gimbal_cmd_slot = gf.header.slot;
                        g.gimbal_cmd_outcome = GimbalCmdOutcome::Completed;
                    }
                    GimbalCmdKind::Calibrate => {
                        g.gimbal_run_state = GimbalRunState::Stopped;
                        g.gimbal_stop_confirmed = true;
                        g.gimbal_cmd_slot = gf.header.slot;
                        g.gimbal_cmd_outcome = GimbalCmdOutcome::Completed;
                    }
                    GimbalCmdKind::Move => {
                        g.gimbal_target = gf.target_rad;
                        g.gimbal_cmd_slot = gf.header.slot;
                        g.gimbal_cmd_outcome = GimbalCmdOutcome::Accepted;
                    }
                    GimbalCmdKind::KeepAlive | GimbalCmdKind::Stop => {}
                }
                g.gimbal_frames_received += 1;
                g.last_gimbal_frame = Some(gf);
            }
            Some(g.snapshot(now_ns))
        }
        HalRtFrame::ClearEStop(clear) => {
            g.clear_estop_received += 1;
            g.clear_ack_seq += 1;
            if g.estop_latched && clear.expected_estop_epoch == g.estop_epoch {
                g.estop_latched = false;
                g.output_inhibited = false;
                g.clear_reject_code = 0;
            } else {
                g.clear_reject_code = RejectCode::Inhibited.code();
            }
            Some(g.snapshot(now_ns))
        }
        _ => None,
    }
}
