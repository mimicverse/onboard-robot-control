// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;
use crate::{
    command_prep::PolicyPrepTable,
    config::KernelTimingConfig,
    control_server::bind_control_socket,
    rt_loop::{KernelIdentity, RobotKernel, RtConsistentSnapshot},
};
use onboard_hardware_sdk::{
    hal_rt::{
        DeviceEpoch, DeviceGuardSnapshot, DeviceState, HalRtChannel, HalRtFrame,
        MAX_HAL_RT_FRAME_BYTES,
    },
    release::ActiveRelease,
    transport::FramedTransport,
};
use onboard_robot_control_sdk::{ControlClient, ControlRequest, MAX_BODY_JOINTS, monotonic_ns};
use std::{collections::VecDeque, fs, io, sync::Arc, thread};

fn test_bridge() -> Arc<RtSharedBridge> {
    Arc::new(RtSharedBridge::new(
        RtConsistentSnapshot::default(),
        PolicyPrepTable::default(),
    ))
}

fn temp_sock(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "rc-ctrl-pool-{tag}-{}-{}.sock",
        std::process::id(),
        monotonic_ns()
    ))
}

#[derive(Default)]
struct FakeHalTransport {
    rx: VecDeque<Vec<u8>>,
    tx: Vec<Vec<u8>>,
}

impl FakeHalTransport {
    fn push_rx(&mut self, frame: &HalRtFrame) {
        let mut buf = vec![0u8; MAX_HAL_RT_FRAME_BYTES];
        let n = frame.encode_into(&mut buf).expect("encode frame");
        buf.truncate(n);
        self.rx.push_back(buf);
    }
}

impl FramedTransport for FakeHalTransport {
    fn send_packet(&mut self, payload: &[u8]) -> io::Result<()> {
        self.tx.push(payload.to_vec());
        Ok(())
    }

    fn recv_packet(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let Some(pkt) = self.rx.pop_front() else {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "empty"));
        };
        if pkt.len() > out.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "too large"));
        }
        out[..pkt.len()].copy_from_slice(&pkt);
        Ok(pkt.len())
    }
}

fn estop_device(
    slot: u64,
    now_ns: u64,
    estop_epoch: u64,
    ack_seq: u64,
    reject: u16,
) -> DeviceState {
    let mut d = DeviceState {
        epoch: DeviceEpoch {
            hal_boot_id: 0xBB,
            connection_epoch: 1,
        },
        slot,
        ..DeviceState::default()
    };
    d.body.sample_ns = now_ns;
    d.safety = DeviceGuardSnapshot {
        estop_epoch,
        clear_ack_seq: ack_seq,
        clear_reject_code: reject,
        estop_latched: true,
        output_inhibited: true,
        boot_inhibited: false,
        fault_mask: 0,
        unconfirmed_mask: 0,
        ..DeviceGuardSnapshot::default()
    };
    d
}

fn make_test_kernel() -> RobotKernel {
    RobotKernel::new(
        KernelIdentity {
            boot_id: 0xAA,
            hal_boot_id: 0xBB,
            active_release: ActiveRelease {
                revision: 1,
                platform_digest: [0x11; 32],
                catalog_digest: [0x22; 32],
                approval_digest: [0x33; 32],
                catalog_generation: 1,
            },
            connection_epoch: 1,
            hal_capabilities: 0,
            joint_names: (0..MAX_BODY_JOINTS).map(|i| format!("j{i}")).collect(),
            topology_sha256: [0x11; 32],
            calibration_sha256: [0x22; 32],
            resolved_limits_sha256: [0x33; 32],
            body_limits_rad: [[-std::f64::consts::PI, std::f64::consts::PI]; MAX_BODY_JOINTS]
                .to_vec(),
        },
        crate::preload::KernelPolicyCatalog::default(),
        KernelTimingConfig::default(),
    )
    .expect("kernel")
}

#[test]
fn persistent_pool_serves_concurrent_clients_rejects_unauth_and_reclaims_idle() {
    let sock = temp_sock("multi");
    let listener = bind_control_socket(&sock).expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let my_uid = rustix::process::getuid().as_raw();
    let bridge = test_bridge();

    let mut unauth_pool = ControlServerPool::new(
        ControlPeerPolicy {
            app_uid: my_uid.wrapping_add(1),
        },
        Duration::from_millis(100),
        Duration::from_secs(5),
        4,
    );
    let unauth_sock = sock.clone();
    let unauth_cli = thread::spawn(move || {
        let mut client = ControlClient::connect(&unauth_sock).expect("connect unauth");
        client.call(&ControlRequest::GetSnapshot).expect("resp")
    });
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline {
        unauth_pool.accept_pending(&listener, &bridge, Instant::now());
        if unauth_cli.is_finished() {
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    assert!(matches!(
        unauth_cli.join().expect("join unauth"),
        ControlResponse::Rejected {
            code: ControlErrorCode::UnauthorizedRole,
            ..
        }
    ));
    assert_eq!(unauth_pool.client_count(), 0);

    let mut pool = ControlServerPool::new(
        ControlPeerPolicy { app_uid: my_uid },
        Duration::from_millis(80),
        Duration::from_millis(200),
        4,
    );

    let mut client_a = ControlClient::connect(&sock).expect("connect A");
    let mut client_b = ControlClient::connect(&sock).expect("connect B");
    let t0 = Instant::now();
    assert_eq!(pool.accept_pending(&listener, &bridge, t0), 2);
    assert_eq!(pool.client_count(), 2);

    client_a.send(&ControlRequest::GetSnapshot).expect("send A");
    client_b.send(&ControlRequest::GetSnapshot).expect("send B");
    assert_eq!(pool.service_ready_mask(0b11, 0, &bridge, Instant::now()), 2);
    assert!(matches!(
        client_a.recv().expect("recv A"),
        ControlResponse::Snapshot(_)
    ));
    assert!(matches!(
        client_b.recv().expect("recv B"),
        ControlResponse::Snapshot(_)
    ));

    let mut bad_stream = UnixStream::connect(&sock).expect("connect bad");
    assert_eq!(pool.accept_pending(&listener, &bridge, Instant::now()), 1);
    assert_eq!(pool.client_count(), 3);
    bad_stream.write_all(b"NO").expect("write partial junk");
    drop(bad_stream);
    let _ = pool.service_ready_mask(0b100, 0, &bridge, Instant::now());
    assert_eq!(pool.client_count(), 2, "broken client must be removed");

    drop(client_a);
    drop(client_b);
    let _ = pool.service_ready_mask(0b11, 0, &bridge, Instant::now());
    assert_eq!(pool.client_count(), 0);

    let _quiet = ControlClient::connect(&sock).expect("connect quiet");
    let t_connect = Instant::now();
    assert_eq!(pool.accept_pending(&listener, &bridge, t_connect), 1);
    assert_eq!(pool.sweep_idle(t_connect + Duration::from_millis(250)), 1);
    assert_eq!(pool.client_count(), 0);

    drop(listener);
    let _ = fs::remove_file(&sock);
}

#[test]
fn clear_estop_is_single_flight_ignores_stale_reject_code_and_returns_indeterminate_on_timeout() {
    let sock = temp_sock("clear-single-flight");
    let listener = bind_control_socket(&sock).expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let my_uid = rustix::process::getuid().as_raw();

    let mut kernel = make_test_kernel();
    let now_ns = monotonic_ns();
    // Initial state carries a stale clear_reject_code = 7 from a PRIOR rejected ClearEStop (ack_seq = 3).
    kernel.observe_device_state_rt(&estop_device(1, now_ns, 2, 3, 7));

    let mut hal = HalRtChannel::new(FakeHalTransport::default());
    // Queue a newer pre-clear HAL frame (ack_seq = 4, still stale reject_code = 9) that RT will drain
    // BEFORE sending this ClearEStop; confirmation MUST require ack_seq > 4!
    hal.transport_mut()
        .push_rx(&HalRtFrame::DeviceState(estop_device(
            2,
            now_ns + 1000,
            2,
            4,
            9,
        )));

    let bridge = Arc::new(RtSharedBridge::new(
        *kernel.rt_snapshot(),
        PolicyPrepTable::default(),
    ));
    let mut pool = ControlServerPool::new(
        ControlPeerPolicy { app_uid: my_uid },
        Duration::from_millis(100),
        Duration::from_secs(5),
        4,
    );

    let mut client_a = ControlClient::connect(&sock).expect("connect A");
    let mut client_b = ControlClient::connect(&sock).expect("connect B");
    let t0 = Instant::now();
    assert_eq!(pool.accept_pending(&listener, &bridge, t0), 2);

    // Client A sends ClearEStop -> queued & submitted to RT.
    client_a
        .send(&ControlRequest::ClearEStop {
            expected_estop_epoch: 2,
        })
        .expect("send clear A");
    assert_eq!(pool.service_ready_mask(0b01, 0, &bridge, t0), 0);
    assert!(pool.has_inflight_clear_estop());

    // RT drains stale ack_seq=4 frame, captures baseline (4, 2), sends ClearEStop to HAL.
    assert!(bridge.poll_and_handle_command_rt(&mut kernel, &mut hal));
    assert_eq!(
        hal.transport().tx.len(),
        1,
        "RT must dispatch ClearEStop to HAL"
    );
    assert_eq!(
        pool.advance_pending_rpcs(&bridge, t0 + Duration::from_millis(5)),
        0,
        "client A must enter AwaitingClearConfirm, not reply immediately"
    );
    assert!(pool.has_inflight_clear_estop());

    // Stale clear_reject_code=9 with unchanged ack_seq=4 MUST NOT complete client A!
    assert_eq!(
        pool.advance_pending_rpcs(&bridge, t0 + Duration::from_millis(10)),
        0
    );

    // Concurrent ClearEStop from client B MUST be rejected while client A awaits HAL confirm.
    client_b
        .send(&ControlRequest::ClearEStop {
            expected_estop_epoch: 2,
        })
        .expect("send clear B");
    assert_eq!(
        pool.service_ready_mask(0b10, 0, &bridge, t0 + Duration::from_millis(15)),
        1,
        "client B concurrent ClearEStop must be rejected immediately"
    );
    assert!(matches!(
        client_b.recv().expect("recv B"),
        ControlResponse::Rejected {
            code: ControlErrorCode::SafetyInhibited,
            ..
        }
    ));

    // EmergencyStop on client B MUST still remain independent and succeed while ClearEStop awaits confirm!
    client_b
        .send(&ControlRequest::EmergencyStop {
            trip_id: 99,
            reason_code: 3,
        })
        .expect("send estop B");
    let _ = pool.service_ready_mask(0b10, 0, &bridge, t0 + Duration::from_millis(20));
    assert!(bridge.poll_and_handle_command_rt(&mut kernel, &mut hal));
    assert_eq!(
        pool.advance_pending_rpcs(&bridge, t0 + Duration::from_millis(25)),
        1
    );
    assert!(matches!(
        client_b.recv().expect("recv estop B"),
        ControlResponse::Accepted { .. }
    ));

    // Client A still unconfirmed when deadline expires -> MUST return Indeterminate.
    let past_deadline = t0 + bridge.command_roundtrip_timeout() + Duration::from_millis(5);
    assert_eq!(pool.advance_pending_rpcs(&bridge, past_deadline), 1);
    assert!(matches!(
        client_a.recv().expect("recv timeout A"),
        ControlResponse::Rejected {
            code: ControlErrorCode::Indeterminate,
            ..
        }
    ));

    // Now test confirmation when ack_seq advances past baseline (> 4) even for a new HAL reject!
    kernel.observe_device_state_rt(&estop_device(3, now_ns + 2000, 3, 4, 9));
    // Clear pending emergency trip by simulating HAL observing trip_id=99 at epoch=3.
    let mut estop_ack = estop_device(4, now_ns + 3000, 3, 4, 9);
    estop_ack.safety.last_estop_trip_id = 99;
    kernel.observe_device_state_rt(&estop_ack);
    bridge.publish_snapshot_rt(*kernel.rt_snapshot());

    let t1 = past_deadline + Duration::from_millis(10);
    client_a
        .send(&ControlRequest::ClearEStop {
            expected_estop_epoch: 3,
        })
        .expect("send clear A2");
    let _ = pool.service_ready_mask(0b01, 0, &bridge, t1);
    assert!(bridge.poll_and_handle_command_rt(&mut kernel, &mut hal));
    let _ = pool.advance_pending_rpcs(&bridge, t1 + Duration::from_millis(5));
    // Still ack_seq=4 -> not confirmed yet.
    assert_eq!(
        pool.advance_pending_rpcs(&bridge, t1 + Duration::from_millis(10)),
        0
    );

    // HAL emits fresh receipt ack_seq=5 with reject_code=2 -> confirmed!
    kernel.observe_device_state_rt(&estop_device(5, now_ns + 4000, 3, 5, 2));
    bridge.publish_snapshot_rt(*kernel.rt_snapshot());
    assert_eq!(
        pool.advance_pending_rpcs(&bridge, t1 + Duration::from_millis(15)),
        1
    );
    match client_a.recv().expect("recv fresh A2") {
        ControlResponse::Snapshot(snap) => {
            assert_eq!(snap.safety.clear_ack_seq, 5);
            assert_eq!(snap.safety.clear_reject_code, 2);
        }
        other => panic!("expected Snapshot for fresh clear receipt, got {other:?}"),
    }

    drop(client_a);
    drop(client_b);
    drop(listener);
    let _ = fs::remove_file(&sock);
}
