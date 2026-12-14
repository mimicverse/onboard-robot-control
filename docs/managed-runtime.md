<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Managed Robot Control process

This guide documents the managed host contract (`onboard-robot-control-runtime`). Use matching service binaries and an Onboard Profile verified for the target environment. The public Onboard release supports MuJoCo simulation on Linux x86-64.

A managed service process hosts a Body or gimbal binding. At startup each service checks its device binding and opens the endpoints its configuration supports.

Check the profile before starting the control service binary (such as `onboard-simulation-control` on Linux x86-64, or a target assembly's control service binary).

```sh
<control-binary> check-config --config "$CONTROL_CONFIG"
<control-binary> serve --config "$CONTROL_CONFIG"
```

From another shell, inspect the service with `<control-binary> status --config "$CONTROL_CONFIG"`. To begin an orderly shutdown, use `<control-binary> drain --config "$CONTROL_CONFIG"` and check the [handback and shutdown conditions](#handback-and-shutdown).

To withdraw an observation permit while the service is running, use `<control-binary> revoke-observation --config "$CONTROL_CONFIG" "$OBSERVATION_SOCKET"`.

To settle a previous installation’s ledger, start the provider in settlement mode.

```sh
<control-binary> serve --config "$CONTROL_CONFIG" --settlement-only
```

Use the original control configuration for settlement. Core closes admission before opening listeners for recovery. Management commands and original-operation queries remain available. At readiness, the state is `Drained` once handback is confirmed or `NeedsSettlement` while an obligation remains. Follow the [shutdown sequence](#handback-and-shutdown), then start a fresh process in ordinary mode to admit new grants.

## Configure and validate a service

The configuration version is 2, with the fields below at the root of the JSON object.
File and socket paths are absolute. The Onboard profile supplies this service's
distinct durable and runtime directories. The provider checks the resolved
paths before opening the ledger. With `NOTIFY_SOCKET` set, the service manager
must supply both `RUNTIME_DIRECTORY` and `STATE_DIRECTORY`, and each must
contain its corresponding configured directory. Standalone runs use the
explicit profile paths. Durations are JSON objects
with `secs` and `nanos`.

`check-config` decodes the same Body or gimbal profile as `serve` and applies the
shared static checks for paths, budgets, principals, device scopes and modes.
The Body host prepares the typed layout without opening it. Configured tracking
modes must qualify before the service prepares an evaluator or its shared setup.

The command writes the effective file's `config_sha256` to standard output.
For a configuration that serves control requests, it also reports the dedicated
Skill socket and capacity as one entry in `control_skill_endpoint_offers`,
with `socket_path` and `connections`. The paired Skill Runtime reports its
connection demand in `control_skill_endpoint_requirements`. Robot Control's
requirements are empty. A Body configured for [read-only joint observation](#read-only-body-joint-observation)
reports `body_observation_only: true` and empty offers and requirements.

Service startup verifies resolved paths, the
prepared evaluator, board-local deadlines and actual device capabilities.

### Validate a Skill binding

Use `check-config --config PATH --skill-dispatch-stdin` to qualify current Skill
dispatch while checking the configuration. Provide a JSON array on standard
input. Each entry contains `socket_path`, `uid` (a numeric Unix user ID),
`run_binding`, `mode` and `resources` (the requested names as a string array).
Onboard supplies the assembled dispatch entries with the effective UIDs from
the Skill service units.

Each Control provider selects entries for its configured
dedicated Skill socket and checks the Skill Runtime role and the same binding,
mode and exact resource scope used for device admission. A provider that
serves control requests reports its offer even when no entry targets its
socket. A denied entry for that socket fails the command before it prints a
report.

Onboard matches all required
sockets against the reported offers and checks uniqueness and connection
capacity across the assembly.
Board-local peer authentication, deadlines and device state qualify each
live request. Historical operation queries use the existing execution session.

### Profile fields

| Field | Input |
| --- | --- |
| `sockets` | `lock`, `control`, `skill`, `management` and `observations`. Each observation entry has `path`, `uid`, `feedback`, `receipts`, `capacity`, `check_period`, an optional `body_feedback` flag and optional `standby_feedback` sampling. Use an empty observation list and zero observation readers when disabled. |
| `runtime_directory`, `persistent_directory` and `ledger` | The service's socket and lock directory, the distinct durable directory, and the ledger file in that durable directory. Existing ledger and sidecar files must be regular, unaliased files. |
| `supervisor_uid` | Unix identity allowed to use the management endpoint. |
| Process budgets | `startup_budget`, `local_io_budget`, `shutdown_check_period` and `max_connections_per_endpoint`. |
| `hardware` | The required, typed device input for the assembled host. Each concrete assembly defines and validates its own `hardware` configuration schema before opening the backend. |
| `control` | `identity`, `valid_for`, `reclaim_after`, `sources`, `modes`, `device`, `observation_readers`, `max_grant` and `protection_budget`. Sources supply `uid`, `identity`, `generation`, `role` and allowed `modes`. Roles are `independent` and `skill_runtime`. |

The managed binding stays available for the life of the service. Its
configured grant limits are relative to each acquisition. The cutoff is the
earliest of `valid_for`, `max_grant`, `reclaim_after` less the protection
reserve, and any absolute execution authorization deadline. An independent
source can query the installed modes before acquiring a device. Observation
connections remain authorized until disconnection or explicit revocation.

For Body, `control.device` supplies `max_feedback_age`, `max_sample_span`,
`adoption_margin`, `stopped_velocity_rad_per_s`, `stop_confirmation`, and an
optional `feedback_limit_margin_rad` (default `0.0`, range `0.0..=0.05` rad).
When non-zero, `feedback_limit_margin_rad` widens only the measured feedback
range `[min_rad - margin, max_rad + margin]` to tolerate mechanical or solver
limit compliance; commanded targets remain strictly bounded by `[min_rad, max_rad]`.
During powered handoff between locomotion modes, the same margin applies to the
mode's entry limits (the intersection of the policy range and calibrated joint
limits) while commanded ramp and hold targets stay clamped inside those limits.
The stop confirmation requires a nonzero `minimum_duration` inside the
protection budget and a nonzero `max_sample_gap`. Covering the duration requires
at least `ceil(minimum_duration / max_sample_gap) + 1` samples. The protection
budget must exceed that sample count times `max_sample_span`. The assembly
supplies these durations. The read cadence also bounds a window of `k`
consecutive sample intervals. The reads after the first sample span at least
`(k - 1) * max_sample_span`, which must fit within `k * max_sample_gap`.

A Body configuration that supports deferred cancellation settlement can set
`control.device.stop_confirmation.cancel_settlement_max_wait` for a numbered
explicit retry after a failed cancellation on the same fenced generation.
The retry reads fresh stop feedback under one absolute deadline. In MuJoCo
simulation this field enables the same bounded check for an ordinary Release
by grant from the original manual execution after an unconfirmed stop on that grant.
The new request persists a Pending receipt before sampling. Repeating its
number reads the same result. Motion or incomplete coverage at the deadline
leaves handback unconfirmed. A confirmed handback permits a separate idle
reset on the current world once the gate reaches Standby. Profiles that omit
the field use the ordinary protection budget for each Release.

Each mode supplies
`name`, `priority`, `preempts`, `scope` and `synchronized_feedback`.
`control.device.policy_setup` holds the assembly's optional process-wide
policy inputs. In a Walk assembly it selects the installed inference library,
the attitude source and the gravity norm tolerance once. Each mode carries
its own model, manifest, mapping and execution parameters.

Each mode with tracking also supplies a `tracking` object with `slots`,
`period`, `startup_timeout`, `cycle_budget` and the typed assembly `policy`
input. A discrete mode omits `tracking`. A tracking object requires `policy`;
errors from policy preparation fail startup. Onboard owns the model and
native runtime selections, body mapping, sampler configuration and budgets.

The Body assembly creates a `BodyFeedback` publisher from this crate.
Publish the device's `BodyObservation` from the SDK and withdraw it with
`publish(None)` when the source loses its observation. Pass the same publisher
to the prepared Walk and Transition policies. The preparer returns a
`BodyPolicy`, using `BodyPolicy::locomotion` with the loaded evaluator,
its state and workspace requirements, and the profile's reference and timing
limits. Runtime sets the adoption evidence and missing-candidate protection.
The `BodyPolicy::playback` constructor uses that protection for playback
with the supplied joint limits. Positions policies can supply their own
qualified execution shape. Model loading stays with the assembly.

Before deploying a policy, the assembly calls `body_policy` with the
effective profile bytes and selected mode. The function decodes the same
versioned profile as `run_body` and returns the binding, control socket, zero-based
mode index, typed body input, process-wide policy setup, and the policy input,
slot limit, period and portable protection conditions of one named Body
tracking mode. These conditions contain the selected timing and feedback
values from the decoded profile.

The assembly can combine them with the
qualified device and policy inputs in its motion approval. It can prepare
the body layout and qualify the model against it before opening devices or
starting the observation source. Service startup still validates its paths,
budgets and prepared Run Binding.

### Read-only Body joint observation

A Body Profile with `control.observation_only: true` serves passive
joint observations and management. It leaves the control and Skill sockets
unbound. The control block supplies `identity`, `observation_readers`,
`max_feedback_age`, `max_sample_span`, and an optional `body_feedback` block
(`source`, `max_age`, `max_span`) when an observation endpoint enables
`body_feedback: true`. The configured hardware backend supplies its read-only
joint scope. Omit write profiles, receipt capacity, motion modes and command
sources in this Profile.

Configure `standby_feedback` with a `period` and `read_budget` on the authorized
observation endpoint. A normal Body can also opt in to these scans when
its scope is unoccupied. Neither path requires a motion grant. The provider
publishes a complete, qualified torque-off sample as `StandbyFeedback`. It
samples at or after the connection's `Started` timestamp. Readers clear their
view on an empty sample, at `valid_until`, or on disconnection. An outstanding
device obligation from a writable installation must be handled through its
original recovery configuration before opening an observation-only Body.

### Readiness and body feedback

A successful process startup reports the binding, effective configuration
SHA-256 and initial Core state. `READY=1` indicates the process can handle
requests. A Body starting in `Standby` waits at readiness for the body
feedback required by its bound Walk and Transition modes. Every required
input must meet its mode's age and span limits within the original absolute
startup deadline. Until then the listeners do not accept requests.
`--settlement-only` and startup with an unresolved device obligation keep
settlement access independent of body feedback.

The management `status` response independently reports whether the
Core is in `Standby`, `Controlling`, `NeedsSettlement`, `Draining` or `Drained`.
For bindings with Walk or Transition modes, `status` also reports
`body_feedback_available`. It is true when each configured body input has a
qualified observation within that mode's age and inertial span limits at readback.
The existing sampler withdraws its observation on stream loss. If two consecutive
snapshot reads both overlap a publication, `status` conservatively reports
`false`. An assembly that requires body feedback rechecks the same management
endpoint within its original activation deadline and requires `true` before
opening task admission.

An observation endpoint with `body_feedback: true` samples the bound Body
source at its configured `check_period`. All locomotion modes in that
binding must share the source. The `BodyFeedback` frame identifies the binding
and carries angular velocity, projected gravity and the original observation
interval. Its `valid_until` uses the strictest configured body age. The stream
sends an empty sample when feedback is unavailable or withdrawn. Readers also
expire the last sample at `valid_until` and clear it on a disconnected stream.

Grant state and the joint and body coherence check remain part of control admission.
The selected mode checks joint coherence and entry posture at Acquire.
For a Walk mode, the authorized `QueryMode` response includes
`walk_control` with the inclusive body-frame forward, lateral and yaw
limits from that mode. Transition modes have their own reference and do not
expose a velocity input.
Bindings without a body input omit the field. Drain and handback operate
independently of body feedback.

### Handback and shutdown

Ordinary Release, disconnect, authorization expiry and automatic protection
use the original generation's fencing and stopped-feedback checks to establish
handback. An unresolved device obligation leaves the process reachable and
the affected scope closed to new control. Initial `Standby` also requires a
fresh qualified stopped device read before the ordinary endpoints open.
After the Body fence has confirmed torque off, protection requires a
continuous window of fresh, qualified stopped feedback. A single stopped
batch starts the window. Rechecks start at least one configured sample span
apart and leave another sample span before the original protection deadline.
Invalid feedback or a window that does not fit the deadline leaves handback
unconfirmed. Handback waits read the original ledger.

While a numbered Release is `Pending`, query its original number. Resending
the identical request reads the same operation. After an ordinary Release ends
unconfirmed, an eligible new Release number can retry handback on the same
generation. A confirmed handback occupies the scope until its result is durable.
Ordinary submission uses the original send cutoff when the authority lock is
busy. An elapsed cutoff and an observed closed authorization have separate
outcomes.

A failed startup notification prevents any ordinary admission. During
recovery the process keeps original-number queries and settlement available
with ordinary admission sealed.

For normal shutdown, the supervisor stops new task admission and calls
`drain` over the authorized management endpoint. This closes ordinary control
admission and uses the original Core authority and device settlement. Keep
the service and Backend available while drain is pending or unconfirmed. Only
invoke the service manager's normal stop after `drain` returns `Drained` and
exits successfully. Failed or pending drain prints the current state and
returns a failure status. Original-number `Query` remains available on the
authenticated owner session while the service is running.

## Skill Runtime socket

Skill Runtime calls `Client::bind_execution(socket, &claim)` on its dedicated socket and waits for the wire version 1 acknowledgment. The claim supplies `run_binding`, `execution`, `step`, `target_revision`, `modes` and `until`. The Control service authenticates the kernel peer UID and checks the configured Skill role, source generation and scope.

On the bound connection, use `Acquire`, `Submit`, `Release` and `Query`. If the run binding has changed, the prior binding can only query operations in its original namespace.

### Manual locomotion

On that owning connection, submit one `AcquireManualLocomotion` with the one
selected action in `modes`. The request deadline bounds opening the writer.
After opening, the bound mode's startup timeout allows the first adoption,
subject to the current execution authorization.
Once admitted, the connection owns the same writer through the current
Skill execution authorization.

Before that deadline, the owning Skill
connection may send `RenewManualLocomotion` with a refreshed
`ExecutionBinding` for the same execution, step, target revision, binding
and mode scope. Refreshing advances `authorized_until` on the original grant.
Renew before the current authorization no longer covers the next cycle's
device deadline and adoption margin. The same authorization is checked when
the provider accepts the prepared cycle.

Release, disconnect, drain, authorization expiry and protection close the
writer. Send `HoldAndEnable` once before the first motion.

Use numbered `Submit` requests with `WalkVelocity` to start or update the bound
Walk within its `walk_control` limits. In the Web Console, **Stop** and **X** set
the forward, lateral and turning commands to zero. The skill stays active and
keeps its grant. A later velocity update can resume that Walk. The assembly
can set acceleration with `BodyPolicy::with_manual_walk_acceleration`. The
ramp starts from the latest adopted velocity. The zero command takes effect on
the next eligible cycle.

Submit `SelectTransition` once for the bound transition. The first cycle
qualifies measured joint and inertial feedback against the selected mode.
The terminal behavior follows the selected mode.

Select **Cancel** in the Web Console to request cancellation. Open **Run details** to check the skill's status and device release.
For MuJoCo, the explicit cancellation receipt reports whether Control confirmed
the return to the starting stand. The pose stream shows the measured result.

#### Explicit simulation cancellation protocol

The original trusted Skill execution sends a numbered `Release` for
`CancelLocomotion(grant)`. In MuJoCo simulation, an eligible request closes the
original writer and fences its generation within the existing protection
deadline. Control records the pending cancellation before the physical reset.
Under the world lock, the provider verifies the fence and absence of a new
writer, restores the initial pose and verifies the stand, pose and torque-off
state. A confirmed receipt requires this verification and a durable terminal
result for the same Release number.

Query that original Release, or send `Wait` with `Receipt` as the condition
for that number on a fresh authenticated Skill connection. An earlier ordinary
Release keeps its own stopped-feedback result. Reset authority is bounded by
the authenticated cancellation session and the original run authorization.
An old generation cannot reset a new writer or world. If the terminal write fails transiently,
Control retries that write for the original number without repeating the
reset.

#### Motion submission readback

A pending Submit does not report adoption. Query the original Submit
number for its durable disposition. `QueryLocomotion` on the original
Acquire returns the current mode, phase and latest confirmed motion
transaction, including the actor's commanded velocity when applicable.
Use the observation stream for measured feedback. Release and handback use
their existing original-number protocol. The Body retires confirmed
steady position cycles after publication and retires a public motion
receipt only after its durable write. Those retirements do not repeat
device work or acquire another writer.

### Skill original-operation readback

Open a fresh connection to the configured Skill socket. Send `Wait` as its only request. The execution binding selects the same original-operation namespace as `Query`. Use the board’s existing absolute deadline. The authenticated execution window also limits the wait.

`Receipt` returns the first durable Submit or Release disposition, including
the published grid for a Walk Submit. Device receipts with uncertain physical
adoption retain that uncertainty. `WalkFinished` waits through grid
publication for the original plan disposition, including the existing
unconfirmed result after interruption.

For a manual transition, use
`TransitionFinished` for terminal or interrupted motion and the original
Acquire for handback. If the slot writer ends without a durable transition
result, the original reports `ManualMotionUnconfirmed` and retains any durable
`first_adoption`.

`Handback` waits on the original
Acquire for confirmed handback or denial. A live grant is available on the
owning connection. Explicit point queries and per-slot queries use `Query`.

The provider sends one ordinary reply frame and closes the connection. A timeout, disconnect or drain can close it before a reply. If a required lock is busy, releasing it wakes the same read under its original deadline and cancellation rules. Keep the operation number for a later point query. The command connection retains its own disconnect protection.

Budget the existing Skill endpoint for one owning connection, one independent
settlement readback, and the installed number of explicit query sessions.
The wait shares the endpoint limit and releases the same slot on exit.

## Recorder observation intake

Approved local consumers can use `Client::next_observation`. A recorder
that owns its socket can pass a reader with cancellation and an absolute
deadline to `read_observation`. EOF at a frame boundary returns `None`;
an incomplete frame returns an I/O error. The intake permission applies to its
connection and selected feedback and receipt streams.

The authorized
supervisor can withdraw one configured observation socket with
`revoke-observation`. Once withdrawal succeeds, that endpoint sends no more
bytes. A reader can still receive bytes already accepted by the kernel.
If withdrawal or backpressure cuts a frame short, the connection ends with
an unknown tail.

New connections to the withdrawn endpoint are refused.
Other observation permits and control authority carry on.
Onboard supplies the effective permissions for each fresh process from the
verified profile.

The Recorder manages
disclosure permission separately. Preserve the full `u64` sequence in its
mixed event order, the `Started` frame, original time and device or operation
identity, observed gaps and the unknown tail on disconnect. Protobuf
encoding for the agreed record belongs on the non-real-time consumer side
of this interface.

## Build and verify

Run `ci/check.sh` from a clean checkout to produce the Robot Control SDK,
Core and managed host source archives. The managed host
`onboard-robot-control-runtime` uses the Hardware Interface SDK and the
same-layer Core and SDK. Concrete assemblies bind `RuntimeHost::run_body` (by
implementing `BodyAssembly`) or `run_gimbal_with_body` to their `joint::Control` or
`gimbal::Control` implementation.

```rust,ignore
fn main() -> std::io::Result<()> {
    onboard_robot_control_runtime::RuntimeHost::command_line()
        .run_body(MyBodyAssembly::default())
}
```

The host decodes the profile once. `BodyAssembly::prepare_body` receives the typed `hardware` input and `BodyPrepareContext` (including the stop confirmation window and policy inputs) and returns `PreparedBody<Self::Prepared>` with the validated joint ranges in body result order without I/O. Policy qualification exposes the same window through `BodyProtection::stop_confirmation`. At startup the host checks device endpoints against resolved paths before taking the instance lock.

The Body opener (`open_body`) returns `(Self::Backend, BodyStopRead<Self::Backend>)`. The stop reader must wait for a fresh sample from the same device, with host observations starting during the call, and return the batch with its time basis by the protection deadline. In simulation, return the physical elapsed time for that sample without advancing physics. Core checks elapsed time and sample gaps, including gaps on the host, before confirming handback.

The assembly’s pure `classify_policy` function returns the `ReferenceKind` and whether the policy uses shared setup. Body returns `(ReferenceKind::Walk, true)` for Walk and `(ReferenceKind::Playback, false)` for Teaching playback. Both `check-config` and `serve` require shared setup exactly when a policy uses it. A profile with only non-tracking modes skips policy preparation.

For a profile with tracking modes, `serve` calls `prepare_policies(setup, deadline, policies)` once with `Option<Self::Setup>`, the existing absolute startup deadline, and the configured `BodyTrackingPolicy` slice. Its returned `PolicyPreparer<Self::Policy>` prepares a `PolicyMode` for each tracking mode using the same process resources. The host checks the evaluator's layout against the prepared body order before calling `open_body`. Core checks the Run Binding before opening the body, then checks the actual capabilities and policy layout before ordinary admission. A discrete-only assembly can derive `Deserialize` for an empty `enum NoPolicy {}` and return `Box::new(|input: NoPolicy| match input {})` from `prepare_policies`.

The separate verification consumer under `ci/consumer` verifies the packaged
SDK, Core, managed host, Teaching, Locomotion, and Operator crates against an
in-memory `joint::Control` backend.

An assembly that owns one simulation world can run the Body and gimbal
bindings in the same process through `RuntimeHost::embedded`. Pass a separate
profile to each binding and share one `RuntimeShutdown`. The assembly owns the
world and requests shutdown if either binding fails. A request made before
startup prevents ordinary admission. A binding with unresolved effects can
still publish settlement access with admission closed. Each binding uses
its configured sockets, instance lock, ledger and deadlines and finishes
draining and closing its sessions before returning. The gimbal backend opener
receives its binding's absolute startup deadline.

Modes declare an explicit `scope`. Use `body` for full-layout access and
tracking. Use `joint` for a discrete operation on a single configured joint.
The existing Acquire request names that joint as its sole resource. Use the
existing HoldAndEnable, Positions, Query and Release operations with the
original grant and request numbers. Positions for a joint grant contain just
the authorized joint. HoldAndEnable requires fresh, stopped, torque-off
feedback for the authorized joints. Hardware Interface preloads their
observed positions from the same transaction and feedback batch.

Use `{"joints":{"resources":["left_elbow","right_elbow"]}}` for an explicitly
configured subset of at least two joints. Core binds the exact set to one
exclusive Body generation. Acquire, discrete Positions and position tracking
references each cover the set in any order. The policy receives the selected
feedback and produces positions in their assembly order. Joint conditions for
scoped tracking must use that same feedback set. HoldAndEnable, ordinary
Release and original device receipts follow the authorized set.

Walk and posture transitions also accept this joint-set scope. The policy layout
must match the selected joints in body order. Acquire names the entire set;
entry qualification, enable, position batches and receipts use those joints.

Before acquiring a joint, call `QueryMode` with the configured binding and
mode. A permitted joint mode returns `Mode.joint_control`, with `limits`
listing each assembled joint and its inclusive `min_rad` and `max_rad`. The
board computes `grant_until` using the configured maximum grant duration,
the source's expiry and the reserved handoff time. A null value means that
no grant time is available.

The deadline is an opaque value from the board's
clock. Pass it as `Acquire.until`, then use the returned `Granted.until` for
submissions on that grant. Return to `QueryMode` for a fresh acquisition
deadline. Retrying an original operation uses its original request, including
its original deadline. Acquire still decides current availability, and each
Submit still checks the grant, position limits and feedback budget.

Applications that own their connection can encode a `RequestFrame` before
their send boundary, call `write_to` within it, and use `read_outcome` afterward.
The caller supplies deadline-aware I/O and keeps one outstanding request per
connection. An I/O failure calls for closing the connection and reconciling
the original number through a new authorized connection.

The independent verification Operator's `--socket /absolute/path session` command keeps one
authorized SDK connection open across Acquire, Submit, Query and Release. It
accepts one SDK Request JSON object per input line and emits the corresponding
Outcome per output line. End of input closes this connection and triggers the
same grant protection as any other SDK connection loss.

A capture mode declares `scope: {"teaching": {"period": ..., "read_budget": ...}}`.
Acquire explicitly names the full configured joint layout. Core qualifies
stopped, torque-off entry, then makes bounded reads of the same body while
the grant is active.

The independent feedback endpoint emits
`TeachingFeedback` with the grant, binding, measured batch timestamps, joint
coverage, zero-based `sample_index` on the board grid and the per-reader
sequence. `TeachingEnded` identifies that grant's close time and
`required_samples`, the number of ticks strictly before the earlier of
the grant expiry and the actual close boundary.
Recorder requires the end frame and every sample index from zero through
`required_samples - 1`, along with its existing coverage checks. A missing
end frame or a missing sample makes the recording ineligible for playback.

A capture grant admits no Submit commands. Release and disconnect use the
existing device handoff.

A Playback mode declares `scope: "body"` and selects the Teaching playback
policy under `tracking.policy`. It acquires its own grant and consumes the
approved timed positions through the normal Playback submission.

Query the configured capture and playback modes separately with `QueryMode`
on the authenticated control session. `Mode.teaching_control.kind` identifies
`Capture` or `Playback`. Pass its `resources` and `grant_until` unchanged
to Acquire for that mode. A null cutoff means the board has no remaining
grant window. Core rechecks the resource scope and cutoff at acquisition.

## Managed gimbal scope

Use `run_gimbal_with_body` for an assembled gimbal control service. Its
profile provides the gimbal type in `hardware`, separate sockets and ledger,
and only gimbal modes. The assembly supplies the device endpoint, identity,
firmware, watchdog and receipt capacity and prepares the gimbal driver with
`describe`. Startup does not negotiate a writer.

`control.device.resource` names the single authorized scope of the process.
Each gimbal mode supplies `name`, `priority`, `preempts` and a `scope` with
inclusive `yaw_deg` and `pitch_deg` ranges, `service_period`, `status_budget`
and `command_budget`.
The period and status budget must sum to less than the gimbal service window.
The command budget must exceed the verified motion start margin.
The gimbal binding's existing `max_grant` and `protection_budget` govern
its lease and STOP settlement.

Use the normal authenticated operator session. `QueryMode` reports
`Mode.gimbal_control` with the resource, degree bounds and board grant
cutoff. Acquire names only that resource. Submit
`{"Gimbal":"Calibrate"}`, `{"Gimbal":"Home"}`,
`{"Gimbal":{"Relative":{"yaw_deg":0,"pitch_deg":0}}}` or
`{"Gimbal":"Stop"}`, passing the original grant and its deadline. The relative
command shown here addresses yaw and pitch.

A new
hardware session starts uncalibrated. Query the original submission for
`GimbalSubmitted` and the original Release or Acquire for the confirmed
STOP or unresolved handoff. Gimbal feedback carries the firmware status
and the qualified yaw, pitch and yaw velocity on the separate observation
socket.

The service loop schedules the existing device owner at the due
time reported by the driver and caps status reads at its absolute renewal cutoff.
If that cutoff is missed, the loop closes the grant after the current
device owner confirms it still applies.

After an interrupted process or loss of the hardware session, the affected
gimbal grant stays isolated.
An authorized Release of the original grant can negotiate a fresh
stop-only recovery session on the same device identity and confirm physical
handoff. Startup, ordinary submission, and status reads never negotiate
that recovery session. Existing command receipts keep the original device
generation. An unresolved Release can be retried with a new operation
number after the cause is corrected.

### Initial posture and bounded motion receipts

A velocity or self-contained posture policy requires an `EntryGate` (`poses` or `poses_file`, plus gravity, joint-error, and optional RMSE/angular-speed tolerances) before the mode can be published. Omitting explicit joint positions in a pose defaults its centre to the verified ONNX model `HOME` in body order. Control checks the same admission envelope at Acquire and against the stopped batch at HoldAndEnable. The device driver verifies authorization and the freshness of the body sample.

The original bounded plan disposition becomes queryable after its slot
outcomes are committed and the Core has closed command admission. Physical
protection and handback continue under that same authorization. Query the
original Acquire or Release to confirm handback independently.
