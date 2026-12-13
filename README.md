<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Onboard Robot Control

Robot Control grants control authority and enforces command limits and deadlines. A motion policy proposes joint targets. The device backend reports transmission and adoption for the original transaction, and authorized readers receive timestamped measurements. Control keeps the original requests and handback results across client connections.

The public Onboard release supports MuJoCo simulation on Linux x86-64, with M3.2 as the simulated robot. Find downloads and source build inputs at [Onboard Releases](https://github.com/mimicverse/onboard/releases). Use the release manifest for the specific version you are building.

- **Simulation** · [Build the MuJoCo provider](#linux-simulation-provider).
- **Managed host contract** · Read the [managed runtime guide](docs/managed-runtime.md) for service endpoints, observation streams, and recovery semantics.
- **Policy development** · Check the [model inputs](docs/locomotion-inputs.md) and [policy contract](docs/locomotion-model.md).
- **Verification** · Run the [component checks](#component-checks).

<a id="how-a-control-request-works"></a>

## Control authority and device state

The SDK provides a Unix socket client and a Rust policy port. The managed host serves Body and gimbal devices, each with its own typed assembly profile. Onboard supplies the profiles and run binding. Core keeps the SQLite ledger and authenticates each connection with kernel peer credentials.

A Skill Runtime session binds the execution, step, target revision, permitted modes, run binding and expiry. The client supplies the operation number, requested scope and boot-scoped deadline.

After a binding change, Skill Runtime can reconnect with the original execution, step, target revision and binding. Core checks the peer identity and source generation. Use `Query` or `QueryAcquire` to look up the original adoption or handback. An unsettled slot returns `SlotUnconfirmed` with its original device transaction. A new binding has its own operation namespace.

| Caller | Interface and authority |
| --- | --- |
| A local controller | `Client::call` submits Acquire, Submit, Query and Release on one authenticated connection. Operation numbers are scoped by the configured source identity and operation kind. |
| Assembly | The managed `RuntimeHost::run_body` and `run_gimbal_with_body` call `Core::open_body` and `Core::open_gimbal_with_body` respectively. Body startup checks configured joints against the actual body and narrows hardware limits. Assembly supplies permissions, the policy factory, and timing budgets. The reference Core takes its stop and fence capability from the packaged body. |
| Core | The active grant fences ordinary writes. SQLite records original requests and outcomes. Before device submission it records the device generation and request number. The selected device driver owns the physical writer and its per-axis receipts. |
| Motion policy (real-time loop) | `ControlPolicy::evaluate` receives a qualified batch and returns candidate joint positions. Core checks scope, limits, generation and cutoff before submitting with the original transaction and deadline. |

A wire frame starts with a big-endian 32-bit length, followed by version byte 1 and a UTF-8 JSON request or outcome. The length includes the version byte and is limited to 1 MiB. The wire format and the operation record share the SDK types. No protocol compiler is needed.

## Contributing

Follow the [shared contribution guide](https://github.com/mimicverse/onboard/blob/main/CONTRIBUTING.md) to submit a change.

## Operator verification CLI

Use `onboard-robot-control-operator` to exercise the public SDK from the command line. Run it as a configured principal and pass the absolute Core socket path. The Web Console and Recorder call the SDK directly. Core enforces the bound source namespace and grant rules for each caller.

```sh
onboard-robot-control-operator --version
onboard-robot-control-operator --socket "$control_socket" release-grant "$operation_number" "$grant"
onboard-robot-control-operator --socket "$control_socket" query-release "$operation_number"
```

The CLI prints one SDK v1 `Outcome` as JSON on stdout. For invalid input, a transport failure or unreadable output, it writes to stderr and exits with an error. If you lose a reply, query the original operation number as the same authorized source. The existing Core connection still owns the grant.

The `operator` package depends on the public SDK. The host check builds it from the packaged Operator and SDK, then tests it against Core.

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

An opted-in Body endpoint can also publish `StandbyFeedback` from a read-only scan with torque off, without a motion grant. Each sample starts at or after that connection's `Started` timestamp. Clear it when the endpoint sends an empty sample, the sample expires at `valid_until`, or the stream disconnects.

Each reader has a bounded queue. The producer queues references to measured batches and publishes shared receipts after writing the ledger. The reader’s thread serializes and sends them. Onboard supplies the sockets and collection permissions. The application records and stores the data.

## Managed Runtime

The managed host (`onboard-robot-control-runtime`) accepts an Onboard Profile
and owns a Body or gimbal binding and its SQLite control ledger across Skill
Runtime process exits. It exposes `serve`, `check-config`, `status`, `drain`,
and `revoke-observation` (while `onboard-simulation-control` adds `check-world`,
`check-policy`, and `describe-policy`). See the
[managed runtime contract](docs/managed-runtime.md).

Motion evidence qualification against a locked Skill Library and verification
report is owned by `onboard-skill-execution-runtime check-motion-evidence` in
Skill Execution. Robot Control depends only on the Hardware Interface SDK.

## Linux simulation provider

Select the specific version for your source revision at [Onboard Releases](https://github.com/mimicverse/onboard/releases).
Use its manifest to identify and verify the SDK `.crate` assets. Put the SDK
archives in one directory, set `ONBOARD_SDK_DIR` to its absolute path and
follow that version's build instructions.

To build the provider from this checkout, use Linux x86-64, the pinned Rust
toolchain, GNU binutils, a C compiler and CPython 3.12 with its shared library.

Set `CPYTHON` to the interpreter, `WHEELHOUSE` to the directory containing the two wheels in the [Python dependency lock](simulation/mujoco/requirements-linux-x86_64-cp312.txt), `CARGO_TARGET` to a new build directory and `OUTPUT` to an unused output path. Run the following from a clean checkout with this repository as `origin`. The preparation and fetch steps need the locked inputs available before the offline build.

The Control SDK archive in the release manifest records its source commit
in `.cargo_vcs_info.json`. The provider build below consumes that archive.
If the linker cannot find `libpython3.12.so`, set `LIBRARY_PATH` to the
directory that contains the library.

```sh
ci/prepare.sh
CONTROL_SDK="$ONBOARD_SDK_DIR/onboard-robot-control-sdk-0.3.0.crate"
cargo fetch --locked --target x86_64-unknown-linux-gnu --manifest-path simulation/control/Cargo.toml
"$CPYTHON" -B ci/build_simulation.py --python "$CPYTHON" --control-sdk "$CONTROL_SDK" \
  --wheelhouse "$WHEELHOUSE" --target-dir "$CARGO_TARGET" --destination "$OUTPUT"
(cd "$OUTPUT" && sha256sum --check SHA256SUMS)
```

The output carries `bin/onboard-simulation-control`, its adjacent `build.json`,
five directly importable CPython 3.12 Plant modules under
`simulation/mujoco/`, the locked wheels, and the Onboard material and schema 2
build records. The records use the repository, commit and tree from the
checkout and include the bytecode magic and runtime file hashes. The service
keeps `check-world`, `check-policy`, `describe-policy`, and the
Runtime host commands. Onboard supplies installed scenes, policies, service
profiles, and the CPython library at launch.

The embedded interpreter uses the CPython standard library and the explicit
`PYTHONPATH` set by the launcher. It skips automatic system and user
`site-packages` discovery. To invoke `onboard-simulation-control` directly from a source checkout,
include the checkout root and the locked development environment's package
directory in `PYTHONPATH`.

<a id="reproduce-the-first-software-slice"></a>

## Component checks

Use a clean Linux checkout with the toolchain in `rust-toolchain.toml` and
Python 3.12+. Set `ONBOARD_SDK_DIR` to the absolute directory containing the
checksum-verified Hardware Interface SDK `.crate` archive, then run the
component checks from the repository root.

```sh
export ONBOARD_SDK_DIR=/absolute/path/to/release-sdks
ci/check.sh
```

The check prepares the pinned Hardware Interface SDK under `target/inputs/`
and uses the same archive to build a separate client and assembly in a temporary
directory. Source crates go to `target/package/`. The native Operator used
by the checks goes to `target/verification/onboard-robot-control-operator`.
A successful check replaces both generated directories.

The client and teaching policy depend only on the packaged Robot Control SDK.
The test assembly links the packaged Core, managed host, Teaching, Locomotion,
and Operator crates against an in-memory `joint::Control` backend over real Unix
sockets, exercising discrete and tracking modes, hold/enable, limit checks,
idempotent replay, conflict detection, and confirmed handback.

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
qualified motion bound. Core checks the current body batch for velocity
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

Each pending evaluation owns a preallocated result slot.

Core timestamps each
fragment as it accepts it into that slot. The tracking thread can collect an
accepted fragment while another worker is publishing. It considers the
timestamps even when it resumes after the cutoff. A result accepted at or after
the cutoff can contribute to a later eligible slot.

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
tracking. The unit and integration tests cover retiming and interpolation, denied startup,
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
See the [locomotion model contract](docs/locomotion-model.md) and
[M3.2 input identities](docs/locomotion-inputs.md).

## Input identity and qualification

Core and the managed host consume the Hardware Interface SDK from
[`inputs/hardware-sdk.sha256`](inputs/hardware-sdk.sha256). Each concrete
backend implements `joint::Control` or `gimbal::Control` from that SDK and
qualifies the configured limits for its device.

Each Body driver has a bounded receipt capacity. Continuous control retires
confirmed position-cycle receipts after publication. It retains public motion
receipts until their outcomes are durable.

Body revocation returns a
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
target-environment evidence. The in-memory verification consumer exercises
joint-reference tracking, authorization, and handback.

The locked build and test closures are checked in a self-contained acceptance environment.
The SDK, Core, verification consumer and release process use native M3.2 interfaces. Machine-side
recording is assembled by Onboard. See [M3.2 input identities](docs/locomotion-inputs.md).
