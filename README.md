<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Onboard Robot Control

Robot Control owns the right to command a device. A motion policy proposes joint targets. The control loop checks the active grant, limits and deadline, and the device backend reports which commands it accepted. Control keeps the original request and handback state across client connections. Simulation and physical backends share this contract.

For simulator downloads, see [Onboard releases](https://github.com/mimicverse/onboard/releases/latest). To build or integrate Robot Control, choose a guide below.

- **Simulation** · [Build the MuJoCo provider](#linux-simulation-provider).
- **Hardware** · [Integrate a board service](docs/managed-runtime.md).
- **Policy development** · Check the [model inputs](docs/m32-inputs.md) and [policy contract](docs/walk-model.md).
- **Verification** · Run the [component checks](#component-checks).

<a id="how-a-control-request-works"></a>

## Control authority and device state

The SDK provides a Unix socket client and a Rust policy port. The managed host serves Fleet and G474 devices, each with its own typed assembly profile. Onboard supplies the profiles and run binding. Core keeps the SQLite ledger and authenticates each connection with kernel peer credentials.

A Skill Runtime session binds the execution, step, target revision, permitted modes, run binding and expiry. The client supplies the operation number, requested scope and boot-scoped deadline.

After a binding change, Skill Runtime can reconnect with the original execution, step, target revision and binding. Core checks the peer identity and source generation. Use `Query` or `QueryAcquire` to look up the original adoption or handback. An unsettled slot returns `SlotUnconfirmed` with its original device transaction. A new binding has its own operation namespace.

| Caller | Interface and authority |
| --- | --- |
| A local controller | `Client::call` submits Acquire, Submit, Query and Release on one authenticated connection. Operation numbers are scoped by the configured source identity and operation kind. |
| Assembly | The managed `run` and `run_gimbal` call `Core::open_with` and `Core::open_gimbal` respectively. Fleet startup checks configured joints against the actual fleet and narrows hardware limits. Assembly supplies permissions, the policy factory, and timing budgets. The reference Core takes its stop and fence capability from the packaged fleet. |
| Core | The active grant fences ordinary writes. SQLite records original requests and outcomes. Before device submission it records the device generation and request number. The selected device driver owns the physical writer and its per-axis receipts. |
| Motion policy (S0) | `ControlPolicy::evaluate` receives a qualified batch and returns candidate joint positions. Core checks scope, limits, generation and cutoff before submitting with the original transaction and deadline. |

A wire frame starts with a big-endian 32-bit length, followed by version byte 1 and a UTF-8 JSON request or outcome. The length includes the version byte and is limited to 1 MiB. The wire format and the operation record share the SDK types. No protocol compiler is needed.

## Operator verification CLI

Use `onboard-robot-control-operator` to exercise the public SDK from the command line. Run it as a configured principal and pass the absolute Core socket path. The Web Console and Recorder call the SDK directly. Core enforces the bound source namespace and grant rules for each caller.

```sh
onboard-robot-control-operator --version
onboard-robot-control-operator --socket "$control_socket" release-grant "$operation_number" "$grant"
onboard-robot-control-operator --socket "$control_socket" query-release "$operation_number"
```

The CLI prints one SDK v1 `Outcome` as JSON on stdout. For invalid input, a transport failure or unreadable output, it writes to stderr and exits with an error. If you lose a reply, query the original operation number as the same authorized source. The existing Core connection still owns the grant.

The `operator` package depends on the public SDK. The host check builds it from the packaged Operator and SDK, then tests it against Core. The ARM64 kit includes the executable and its digest.

For an Acquire whose reply was lost, send `QueryAcquire { number }` through
`Client::call` or the Operator `session` stream using the original source.
The provider returns the original outcome if it finds the operation. Otherwise
it returns `AcquireAbsent { observed_at }` with the board's boot identity and
monotonic timestamp sampled before the ledger lookup.

Keep the original wire
request. If the observation is on a different boot or is at or beyond the
original deadline on the same boot, an exact replay can record a durable
refusal using that original number. While the original deadline can still be
live, keep querying or settle a known grant using the normal release path.

## Local observation stream

The assembly opens observation sockets and calls `Core::serve_observations`
with an `ObservationPermit` for each connected UID and current run binding. It
authorizes joint feedback and control receipts independently, supplies the
queue capacity and permit deadline, and can withdraw the permit while the
reader is connected. `RunBinding::observation_readers` bounds simultaneous
connections and reserves their publication slots during Core startup.

```sh
onboard-robot-control-operator --socket "$observation_socket" watch
```

The operator prints the SDK v1 `Observation` frames as JSON lines. `Started`
identifies the binding, boot clock and first expected sequence. The feedback
frames carry the original device transaction, sampling interval and per-joint
values or faults from existing control reads. Receipt frames carry the
original ledger namespace, operation number and durable submission, slot or
release outcome. Physical adoption evidence retains its original timestamps.
Sequence gaps identify skipped observations within that connection's
authorized stream. A closed connection leaves the tail unknown. Authorized
original-number queries use the control endpoint.

Each reader has a bounded queue. The producer queues references to measured batches and publishes shared receipts after writing the ledger. The reader’s thread serializes and sends them. Feedback comes from existing control reads. Onboard supplies the sockets and collection permissions. The application records and stores the data.

## Managed Board Runtime

The `robot-control` service accepts the installed Onboard profile and owns the
HD1910 fleet and control ledger across Skill Runtime process exits. The service
links the local HD1910 driver, the managed host, Teaching, and the shared
locomotion profile loader. It uses the existing `check-config`, `serve`,
`check-policy`, `describe-policy`, `check-motion-evidence`, and `query-mode` commands. See the
[managed runtime contract](docs/managed-runtime.md).

Both `robot-control` and `onboard-simulation-control` accept one JSON request on
stdin for `check-motion-evidence`. Provide the locked Skill Library path and
SHA-256 as `library` and `library_sha256`, the installed `task_methods`, and one
`motions` item per selection. Each item contains `report`, `selection`, `grid`,
and `receipt_capacity`. Supply either the item's `evidence` path or the
request's `evidence_assets` array of `{sha256, path}` records for the locked
assets. The command verifies the report against the Library, reads the approved
evidence, and checks its digest and installed selection. It emits
`{"bounded_motion":false}` for a successful Board check. Bounded simulation
evidence is accepted only by the simulation entry point.

The independent `gimbal-control` service accepts the installed G474 profile
through `check-config` and `serve`. The two board services share serial I/O,
absolute deadlines, and transaction bookkeeping. Each service keeps its own
device protocol, writer, and ledger.

With the board cross-compiler selected in the Cargo environment, build the
service and the separate read-only UART diagnostic:

```sh
ci/prepare.sh
cargo build --release --locked --offline --target aarch64-unknown-linux-gnu --bin robot-control --bin hd1910-probe
cargo tree --locked --offline --target aarch64-unknown-linux-gnu -e normal,build -p onboard-board-control
cargo build --release --locked --offline --target aarch64-unknown-linux-gnu --bin gimbal-control
cargo tree --locked --offline --target aarch64-unknown-linux-gnu -e normal,build -p onboard-gimbal-control
```

`hd1910-probe` opens the UART exclusively and reads identity and feedback. Run
it with the control service stopped, using
`hd1910-probe ENDPOINT BAUD TRANSFER_MS BUDGET_MS ID:JOINT[:ZERO:SIGN:MIN_RAD:MAX_RAD] ...`.

## Linux simulation provider

For a released build, use the source revision, actuator input and fixed-path build instructions on the [Onboard release](https://github.com/mimicverse/onboard/releases/latest). To build the provider from this checkout, use Linux x86-64, the pinned Rust toolchain, GNU binutils, a C compiler and CPython 3.12 with its shared library.

Set `CPYTHON` to the interpreter, `WHEELHOUSE` to the directory containing the three wheels in the [Python dependency lock](simulation/mujoco/requirements-linux-x86_64-cp312.txt), `CARGO_TARGET` to a new build directory and `OUTPUT` to an unused output path. Run the following from a clean checkout with this repository as `origin`. The preparation and fetch steps need the locked inputs available before the offline build.

```sh
ci/prepare.sh --all
SDK_TARGET=$(mktemp -d)
cargo package --locked --target-dir "$SDK_TARGET" -p onboard-robot-control-sdk
CONTROL_SDK="$SDK_TARGET/package/onboard-robot-control-sdk-0.1.0.crate"
cargo fetch --locked --target x86_64-unknown-linux-gnu --manifest-path simulation/control/Cargo.toml
python3 ci/build_simulation.py --python "$CPYTHON" --control-sdk "$CONTROL_SDK" \
  --wheelhouse "$WHEELHOUSE" --target-dir "$CARGO_TARGET" --destination "$OUTPUT"
(cd "$OUTPUT" && sha256sum --check SHA256SUMS)
```

The output carries `bin/onboard-simulation-control`, its adjacent `build.json`,
four directly importable CPython 3.12 Plant modules under
`simulation/mujoco/`, the locked wheels, and the Onboard material and schema 2
build records. The records use the repository, commit and tree from the
checkout and include the bytecode magic and runtime file hashes. The service
keeps `check-world`,
`check-policy`, `describe-policy`, `check-motion-evidence`, and the
Runtime host commands. Onboard supplies installed scenes, policies, service
profiles, and the CPython library at launch.

The embedded interpreter uses the CPython standard library and the explicit
`PYTHONPATH` set by the launcher. It skips automatic system and user
`site-packages` discovery. To invoke Native directly from a source checkout,
include the checkout root and the locked development environment's package
directory in `PYTHONPATH`.

<a id="reproduce-the-first-software-slice"></a>

## Component checks

Use a clean Linux checkout with the toolchain in `rust-toolchain.toml`,
Python 3.12+, a C compiler and permission to create user and mount namespaces
with `unshare`. Run the component checks from the repository root.

```sh
ci/check.sh
```

The check prepares the pinned Hardware Interface SDK under `target/inputs/`
and uses the same archive to build a separate client and assembly in a temporary
directory. Source crates go to `target/package/`. The native Operator used
by the checks goes to `target/verification/onboard-robot-control-operator`.
A successful check replaces both generated directories.

The
client and teaching policy depend only on the packaged Robot Control SDK.
The test assembly uses the packaged Core, managed host and policies with this repository's HD1910 driver.
Two configurations drive a PTY through the production Unix socket. The check
compares actual device writes for hold, position and torque off, replays original
operations and verifies an already-satisfied target, conflicting operation
reuse and a target just above the configured limit.

The machine binding assigns each mode a priority and names the lower-priority
modes it can preempt. The source also needs permission for the requested mode.
A takeover closes the old generation and verifies stopped handoff before the
successor can acquire a device generation. The same original Acquire number
reports Pending during handoff and settles after qualification or withdrawal.

A tracking activation has one control grid. Its first accepted reference starts
the grid within the configured startup timeout. Later references take effect at
the next unclaimed tick. Each slot keeps its own original-number outcome.
An earlier policy fragment can supply a later covered slot while a newer
reference is being evaluated, subject to its original expiry and prefix scope.
The first tick without a covering reference closes ordinary submission and
starts protection while the client connection remains open.

A mode supplies the policy horizon, parallelism, scratch size, send budget
and missing-candidate action. Its ordered policy state receives immutable
feedback, the confirmed prefix and the first replaceable slot. The evaluator
works from that observation and a fixed state snapshot. It can return several
position candidates, indexed from the observation slot.

Core chooses the
newest eligible observation available before the current slot's cutoff. It
rechecks confirmed predecessor, validity through the device deadline, and
the current limits. Late results can contribute to later slots of their
original reference. The mode can qualify a hold from observed positions when
a reference still covers the slot.

When no eligible row wins and the mode
protects, an on-time failure from that slot can appear in its original receipt
as a policy state, evaluation, position range, or action rejection. Missing or
uncertain feedback closes ordinary submission.

Revocation fences the device
while outstanding evaluations retain their original workspaces until they
finish. Revocation wakes a tracking thread waiting for a policy result so the
original slot can settle before its cutoff. Closing the activation reaches device protection
while another thread holds the reference grid for publication.

Assembly configures the evidence for prefix-dependent rows. A joint-position
condition binds named joints, position windows, an evidence lifetime and a
qualified motion bound. Core checks the current fleet batch for velocity
within the motion bound and requires the entire reachable position interval
to fit each window through the device deadline. `PreviousAdoption` also
requires the matching original transaction.
`ObservedState` allows the condition to be reached under any previous command.
Joint position windows establish the named joint state. Modes that require
support transfer or causal attribution need separate qualified evidence.

Modes that use action history declare its width when assembled. A policy
returns the raw action alongside the joint targets for each candidate. The
next policy snapshot receives the raw action from the exact selected row once
the device confirms that slot. A Core-generated hold has no policy action.

The external fixtures replay both fragment result orders, late suffixes and an
original reference retransmission. The prefix replay checks the same adopted
transaction with unchanged, missing, expired and qualified physical evidence.
Both observe selected positions and protection on the HD1910 driver's PTY.
Each pending evaluation owns a preallocated result slot.

Core timestamps each
fragment as it accepts it into that slot. The tracking thread can collect an
accepted fragment while another worker is publishing. It considers the
timestamps even when it resumes after the cutoff. A result accepted at or after
the cutoff can contribute to a later eligible slot.

The non-stop GDB replay
exercises these cases and release during reference publication. It uses a
packaged x86-64 release consumer built with the
[separate consumer instructions](docs/walk-model.md).

```sh
python3 ci/fixtures/policy_cutoff.py "$consumer/target/release"
```

### Teaching playback

A teaching client submits `Command::Playback` with joint waypoints timed from
zero. The client owns recording, file parsing and trajectory selection. The
assembly selects `ReferenceInput::Playback`, supplies each joint's velocity and
tracking-error bounds, and installs `onboard_robot_control_teaching::Teaching`
or its own `ControlPolicy`.

Core validates the input and retimes each segment
on one clock for all joints before reserving the original slot range. The
teaching policy interpolates one candidate for the assigned slot. Core checks
the candidate against current position, velocity and torque feedback and
bounds its step from the previously adopted target, or measured position at
entry. Both policies and clients use the independently consumable SDK.

Each activation accepts one trajectory. The first uncovered tick after playback
fences the grant and starts stopped handoff. Release can pause or stop sooner.
A continuation uses a new grant, the remaining timed waypoints and fresh entry
feedback. Query reads the original slot adoption independently of measured
tracking. The PTY replay covers retiming and interpolation, denied startup,
tracking lag, in-flight Release, continuation and stable original-number results.
A second policy consumes the same timed input and proposes an oversized step.
The Core rejects that slot before it reaches the device.

### Walk reference and body feedback

`Command::Walk` submits a bounded forward, lateral and yaw velocity in body
coordinates. Onboard selects `LocomotionReference::Walk`, sets velocity and timing
bounds, and supplies the selected `ControlPolicy` and its pre-sampled body
feedback. The sampler publishes calibrated angular velocity and projected unit
gravity with an interval that includes clock uncertainty.

Core checks that the
inertial interval and the joint batch are coherent and remain qualified through
the adoption deadline. A withdrawal invalidates pending candidates based on the
old frame, including when a fresh sample arrives before dispatch.
Core rechecks the admission frame before opening a Walk grant.

The original
application stays pending while the device generation and durable record are
being prepared. If admission evidence is lost, Core fences any acquired device
generation and settles the same application.

The separately consumable `onboard-robot-control-locomotion` library opens
the assembly-selected ONNX Runtime, verifies a model file and its manifest,
prepares and warms its inference tensors, and projects the qualified feedback
into the versioned actor layout. `QueryMode` returns the digest computed from
the actual selected file to a source that can use the assembled mode.
See the [Walk model contract](docs/walk-model.md) and
[M3.2 input identities](docs/m32-inputs.md). The [software latency measurement method](docs/performance-baseline.md) describes the earlier PTY measurement.

## Reproduce the ARM64 software packages

On an x86-64 Linux host, install the pinned Rust toolchain with its
`aarch64-unknown-linux-gnu` target and provide the ARM64 C compiler, archiver,
and sysroot used by the assembly. Run the same
public-entry checks and cross-build the locked release libraries in one command.
Use a new output directory outside `target/package/` and `target/verification/`.

```sh
ci/check.sh --arm64 "$OUTPUT" --cc "$ARM64_CC" --ar "$ARM64_AR" \
  --sysroot "$ARM64_SYSROOT"
(cd "$OUTPUT" && sha256sum -c SHA256SUMS)
```

Each binary kit contains the package's ARM64 Rust libraries, its required
host procedural macros and the available license files. The selected output
directory also contains the ARM64 Operator and external ARM64 PTY test assembly.

## Input identity and qualification

Core and the managed host consume the Hardware Interface SDK from
[`inputs/hardware-sdk.sha256`](inputs/hardware-sdk.sha256).
The board executable and the PTY reference assembly use the HD1910 driver from
this repository. The driver qualifies the configured write limits for each motor.

Each Fleet driver has a bounded receipt capacity. Continuous control retires
confirmed position-cycle receipts after publication. It retains public motion
receipts until their outcomes are durable.

Fleet revocation returns a
generation fence result. Ordinary handback also requires a fresh stopped
read of the granted joint scope.
The record preserves confirmed fencing for the original grant.

After a process
restart the Core can complete stopped handoff when the same device instance
can qualify and fence the original generation, while original command adoption and prior release results
retain their recorded evidence.
If interruption leaves reference publication unconfirmed, the original
operation reports `ReferenceUnconfirmed` with its allocated transaction range.
Original slot queries preserve recorded device results and report unknown
adoption when no writer or durable evidence remains.

Queries stay pending
while the slot writer drains, including after physical handoff. The first-release
ledger uses schema version 1.

The four locomotion modes cover bipedal walking, quadrupedal walking and
transitions in both directions. Gimbal following and teaching playback are
additional SDK capabilities.
The machine assembly owns the selected policy artifacts, calibrated resource
maps, approved protection and timing budgets. Each mode requires software and
device evidence. The external fixture exercises joint-reference tracking.
Board qualification requires a separate hardware run.

The locked build and test closures are checked in a ROS-free acceptance environment.
The SDK, Core, PTY fixtures and release process use native M3 interfaces. Machine-side
recording is assembled by Onboard. See [M3.2 input identities](docs/m32-inputs.md).
