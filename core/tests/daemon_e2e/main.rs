// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Live end-to-end integration test spawning the actual `robot-core` daemon binary over
//! real `AF_UNIX + SOCK_SEQPACKET` (`hal-rt.sock`) and `AF_UNIX + SOCK_STREAM` (`control.sock`):
//! 1. Offline `--check-config` validation with all 6 frozen ONNX policies
//! 2. Daemon startup preloading & warming all 6 policies (explicit `ort_library_path` config)
//! 3. Live `GetSnapshot` mirroring HAL `DeviceState` and Linux kernel `boot_id`
//! 4. Live `StartPolicy` executing real warmed ONNX inference via `InferenceWorker` and emitting
//!    real `HalRtFrame::ActuationFrame` over `SOCK_SEQPACKET` (>360 ms with RTT <10 ms),
//!    plus admission-time `EntryGate` rejection without dropping active torque
//! 5. Direct HAL E-Stop latch -> `ClearEStop` forwarding `HalRtFrame::ClearEStop` and returning
//!    updated `MotionSnapshot` with `estop_latched == false`
//! 6. Live `GimbalControl` reaching HAL with expected independent generation & `connection_epoch`
//! 7. Clean `SIGTERM` handling exiting with status code `0` and cleaning up `control.sock`

mod fixtures;
mod mock_hal;
mod stages;

use std::fs;

#[test]
fn live_robot_core_daemon_preloads_6_onnx_policies_runs_inference_clears_estop_and_sigterms_cleanly()
 {
    let ctx = fixtures::prepare_daemon_fixture();
    stages::stage_offline_check_config(&ctx);

    let hal = mock_hal::MockHalServer::spawn(&ctx.hal_sock, ctx.release);
    let child = stages::stage_spawn_and_wait_ready(&ctx);

    let initial_snap = stages::stage_verify_initial_snapshot(&ctx);
    stages::stage_persistent_multi_rpc_and_concurrent_clients(&ctx, &initial_snap);
    if ctx.has_live_onnx {
        stages::stage_sustain_policy_and_verify_entry_gate(&ctx, &hal.state, &initial_snap);
    }
    let post_clear = stages::stage_latch_and_clear_estop(&ctx, &hal.state);
    stages::stage_live_gimbal_control(&ctx, &hal.state, &post_clear);
    stages::stage_sigterm_and_verify_cleanup(child, &ctx);

    hal.stop_and_join();
    let _ = fs::remove_dir_all(&ctx.run_dir);
}
