<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Robot Control software latency benchmark

This benchmark measured software latency for one joint on a 10 ms schedule. It used Rust 1.93.1, an earlier HD1910 backend and a pseudo-terminal in place of the device. To check the current implementation, run the [component verification suite](../ci/check.sh).

## What was measured

| Measurement | Setup |
| --- | --- |
| Workload | One client acquired a single joint and sent `HoldAndEnable`. After 32 warm-up references and 32 warm-up queries, it submitted 1,500 alternating +0.125 and −0.125 rad targets. |
| Timing | Targets followed absolute 10 ms `CLOCK_MONOTONIC` slots. A delayed sender kept the original schedule so missed slots included backlog. |
| Readback | A second authenticated client queried the original hold 1,500 times. One run queried after each Submit reply. Another started each query at the corresponding Submit slot. Both verified the grant handback and PTY register trace. |
| Host | Sequential runs on a shared Intel Core Ultra 7 356H x86-64 host. The assembly process ran Core, SQLite with full synchronization on local ext4, and the HD1910 backend. A Python process emulated the device. |

## Interpreting the timings

The probe recorded the scheduled slot, the client call and return, entry and exit for the policy, and the time the backend observed the receipt. The single-axis policy copied the reference. Its timing interval ended before the fixture recorded the sample. The backend timestamp marks receipt of a device reply. The end-to-end interval combines transport, serialization, scheduling and device I/O.

CPU time includes user and system time for the clients, Core and backend, sampled at 100 ticks per second. Percentages refer to one logical CPU. Setup, teardown and the emulator are excluded.

Measure actuator response with timestamped joint feedback on the target. Inference latency and worst-case timing also require target measurements.
