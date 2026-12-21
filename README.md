<!-- SPDX-FileCopyrightText: 2026 mimicverse.ai -->
<!-- SPDX-License-Identifier: GPL-3.0-only -->

# Onboard Robot Control (`v0.6.0`)

Hardware-neutral 50 Hz hard real-time safety and policy microkernel (`robot-core`) for the [Gorino Robotics Suite](https://github.com/mimicverse/onboard), sitting strictly between the hardware interface contract (`onboard-hardware-sdk`) and `onboard` with zero board drivers or simulation code. Licensed under [GPL-3.0-only](LICENSE).

## Architecture

- **Pure Real-Time Microkernel**: Zero simulation code, SQLite, or `/dev/*` access; talks exclusively to the active HAL daemon (`onboard-hal.service` or `sim-hald`) over `hal_rt` v1 (`AF_UNIX + SOCK_SEQPACKET`).
- **Release-Bound & Single-Peer Control (`SO_PEERCRED`)**: Startup pins topology, calibration, physical limits, and approved policy digests to persisted `ActiveRelease` (offline swaps only). `robot-app` is the sole peer authorized on `control.sock` (`GetSnapshot`, `GetPlatformInfo`, `EmergencyStop`, `ClearEStop`, `TakeAuthority`, `TakeAuthorityAndExit`, `Fenced`, `StartManual`, `UpdateManual`, `StartPolicy`, `UpdatePolicyInput`, `PreparePlayback`, `StartPlayback`, `GimbalControl`, `Stop`, `Release`).
- **Authority Fencing, `StartIntent` CAS & Settling**: `TakeAuthority*` atomically advances `authority_epoch`, body `generation`, and control-plane `gimbal_generation` (while preserving active HAL gimbal lease renewal). All ordinary mutating commands strictly require `Fenced` with the current `authority_epoch` (including initial epoch `1`); body starts enforce `StartIntent` CAS (`expected_boot_id`, `expected_generation`, `scope`, release digests), while `EmergencyStop` and gimbal `Stop` remain fence-exempt. `Stop` and deadman TTL expiry converge through a unified deceleration ramp and continuous-slot settling proof to `HoldSettled`.
- **Preloaded Metadata & Off-RT Prepare Playback**: `GetPlatformInfo` exposes immutable `PlatformInfo.policies` (actuation scales + optional entry poses/gravity) once; `PreparePlayback` validates and stages waypoints (with optional `kp_scale`/`kd_scale` overrides) off-RT and binds `(boot_id, handle_id, trajectory_digest)` for zero-alloc adoption by `StartPlayback`.
- **50 Hz `(0, 0, 0)` Zero-Alloc RT Loop & Warmed ORT Worker**: `control-ipc` handles JSON-RPC, `command_prep`, and retired-payload drops while `rt-50hz` exchanges pre-validated actions over non-blocking `try_lock` fixed-slot `rt_bridge` channels. A single warmed ORT worker (`intra_threads = 1`, named joint bindings verified at startup) tags results with `InferenceTag` and drops stale/mismatched outputs.
- **Board Delay Parity & Safety Reflex**: `TargetDomain::Board` unconditionally clears simulated 1-tick observation delays off-RT so real hardware sensors are never double-delayed (while `TargetDomain::Simulation` preserves declared simulation delays). Registered `SafetyReflexIoContract` policies run inline zero-alloc via `FallReflexRuntime`, preempting body motion into `ProtectingEpisode` (`reflex_active` / `reflex_trigger_seq`, `TerminationReason::FallProtected`).

## Workspace Crates

| Crate | Role | Features / Constraints |
| --- | --- | --- |
| `sdk/` (`onboard-robot-control-sdk`) | `control.sock` wire types, CAS anchors, skill lattice, policy traits, config schemas, and `ControlClient`. | `#![forbid(unsafe_code)]`; `--no-default-features` (zero `serde`), `config-schema` (`serde`/`sha2`), default `json-rpc`. |
| `policy/` (`onboard-robot-control-policy`) | Declarative `PolicyIoContract` / `SafetyReflexIoContract`, per-term delays, `EntryGate`, zero-alloc `SkillPolicy`, `FallReflexRuntime`, and warmed ORT worker. | Preloaded at startup; zero runtime model loading. |
| `core/` (`onboard-robot-control-core` / `robot-core`) | 50 Hz hard real-time safety and policy microkernel daemon. | `#![forbid(unsafe_code)]` on `core/` library (`core/src/lib.rs`); `robot-core` daemon binary uses documented OS syscalls (`SCHED_FIFO`, `mlockall`, `poll`, `getrandom`, signal handlers). |

## CLI & Verification

```sh
robot-core --config <path> [--check-config] [--mlockall]
```

- `--check-config`: validates config, release digests, topology/limits, and policy contracts offline without starting ORT or opening sockets.
- `--mlockall`: locks process memory into RAM for hard real-time execution.

Standalone clones without a local `onboard-hardware-interface` checkout resolve `onboard-hardware-sdk` from the published `v0.6.0` crate archive on [Onboard Releases](https://github.com/mimicverse/onboard/releases) (verify `SHA256SUMS`, extract `onboard-hardware-sdk-0.6.0.crate`, and point `[patch.crates-io].onboard-hardware-sdk` in `.cargo/config.toml` to the extracted directory), then run:

```sh
./ci/check.sh
cargo check -p onboard-robot-control-sdk --no-default-features --offline
```
