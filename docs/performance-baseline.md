<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Robot Control release-mode software latency baseline

This historical software benchmark used Rust 1.93.1, an earlier HD1910
backend and a synthetic 10 ms schedule. The benchmark runner and results
belong to that earlier experiment. The current source tree includes the
[component verification suite](../ci/check.sh).

## What was measured

A single client owns one qualified joint, acquires once, and sends HoldAndEnable once. Each
measurement follows 32 warm-up S0 references and 32 warm-up Queries. The client submits
1,500 alternating +0.125 and -0.125 rad tracking references to the SDK socket at absolute
CLOCK_MONOTONIC 10 ms slots. A second client issues 1,500 original-number lookups of the
recorded initial hold through another authenticated connection. In the serial run the Query
follows each Submit reply; in the concurrent run the second thread starts each Query from the
same scheduled slot as the corresponding Submit. Both variants check the hold receipt on every
Query, release the grant, and verify the PTY register trace. A delayed sender keeps the original
schedule. Missed cycles are counted per original slot, including scheduling backlog.

The Core, its actual full-synchronous SQLite store on local ext4, and the actual HD1910 Fleet
backend are in the assembly process. A Python PTY register-file emulator provides the device
traffic; transport and feedback still pass through the complete production backend. Axis timestamps
refer to evidence reported by the backend. No physical actuator, controller inference model or
physical closed loop participated. Those timings need the separately qualified installation.

Per-sample cuts are scheduled slot, client invocation, policy entry and exit, axis receipt
observation, and client return. Query invocation and return are captured concurrently. The
validating one-axis reference policy copies the candidate reference. The policy span excludes
the fixture's subsequent insertion into its preallocated timing array. Each composite interval
contains all intervening serialization, scheduling and device work. This probe cannot attribute
individual transport, lock, SQLite/flush or PTY-frame phases, and cannot time actual device adoption.
CPU is user plus system time of the combined benchmark clients, Core and backend during both query
and submit loops, from Linux process accounting, 100 ticks/s on this machine. The Python emulator
and setup/teardown are excluded. CPU percent is a fraction of one logical CPU. The two loads ran
in sequence on a shared Intel Core Ultra 7 356H x86-64 host. These samples do not establish a
hardware worst-case bound or a causal performance difference.
