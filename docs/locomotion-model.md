<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Locomotion model contract

A Walk policy evaluates 78 float32 inputs. They contain measured body angular
velocity, projected gravity, joint feedback, action history and the commanded
body velocity. The policy returns 23 raw actions. Scaling and offsets produce
23 joint targets in radians. Core qualifies the targets for the current grant
before submission. The device reports which targets it adopted, while
timestamped observations report the measured motion.

To load a policy, supply a self-contained ONNX model, its `manifest.json`, a calibrated joint mapping, the Walk timing budgets and an ONNX Runtime shared library for API 26. Open the library once with `Runtime::open`. Load each policy with `Runtime::load`.

The CPU loader hashes the bytes it will run, checks the tensor and semantic metadata, then warms the session. The process keeps ONNX Runtime loaded. Each Walk session configures its own inference threads. Core checks the model layout against the body before opening the run binding. Use `QueryMode { binding, mode }` to read the loaded digest.

## Manifest and model metadata

| Manifest field | Required value |
| --- | --- |
| `contract` | `onboard-walk-78x23-v1` (velocity) or `onboard-transition-78x23-v1` (trajectory-guided or self-contained zero-command posture transition) |
| `model_version` | Nonempty artifact revision |
| `sha256` | Lowercase SHA-256 of the selected ONNX file |
| `input` and `output` | Objects with actual ONNX `name`, `dtype` of `float32` and `shape` of `[1,78]` and `[1,23]`, respectively |
| `observation_terms` | `base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command` |
| `observation_units` | `["rad/s","unit","rad","rad/s","unit","<cmd>"]` where `<cmd>` is `"m/s,m/s,rad/s"` (velocity), `"unit,rad,m"` (trajectory transition), or `"unit,unit,unit"` (self-contained zero-command transition) |
| `position_joints`, `velocity_joints`, `action_joints` | Three ordered arrays of the same 23 unique model joint names |
| `reset` | `zero_action_current_velocity_then_previous` (velocity) or `entry_position_current_velocity_then_previous_target` (posture transition) |
| `delay_actor_body_one_tick` | Boolean selecting whether actor body inertial inputs use the previous tick's sample |
| `delay_joint_velocity_one_tick` | Boolean selecting whether actor joint velocity inputs use the previous tick's sample |

### Observation and action order

Use the manifest’s comma-delimited order for `observation_names`, `joint_pos_names`, `joint_vel_names` and `joint_names`. The actor uses a forward-left-up body frame and applies its trained observation normalization. Declare `command_semantics` exactly once in the model (`forward_m_per_s,lateral_m_per_s,yaw_rad_per_s` for velocity policies, `phase,target_pitch_rad,target_height_m` for trajectory transitions, or `zero_command` for self-contained posture transitions). The loader checks the same bytes it hashes.

Supply finite `default_joint_pos` and `action_offset` vectors and a nonzero finite `action_scale` in action order. A scalar scale applies to all joints. For each observation:

1. Subtract HOME from the measured positions in model position order. For the first sample use current measured velocity and zero raw actions (or the entry pose action for transitions).
2. On subsequent samples use the last confirmed raw actions. The policy's `manifest.json` is the single source of truth for `delay_actor_body_one_tick` and `delay_joint_velocity_one_tick` (and if the ONNX also embeds those boolean metadata keys, the loader verifies they match). When enabled, the actor receives the previous tick's measured body inertial reading or joint velocity respectively while protection checks continue using live feedback. A discontinuity invalidates the candidate.
3. Convert each raw output to a target with `raw * action_scale + action_offset`. Apply any named `position_target_limits_rad` and return the targets in body order. Core enforces the physical limits, deadline and grant separately.

### Bind the policy to a body

Onboard passes `Joint` mappings in the calibrated body feedback order and selects
`LocomotionReference::Walk` through the managed Runtime. Its policy state factory calls
`LocomotionPolicy::new_state` for each activation, allocating `OBSERVATIONS` base snapshot words
(plus optional home-ramp and terminal-completion state words when configured),
`ACTIONS` action words, and one worker and one output slot. The body sampler
supplies calibrated angular velocity and projected unit gravity. Model and
binding changes require a new assembled mode after the current grant has
settled and handed back. The same policy library loads another compatible
model through the installed configuration.

For a managed process, Onboard selects the artifact and mode budgets in its
profile. The [managed host](managed-runtime.md) calls the assembly's typed
policy preparer during startup. The preparer loads the artifact through the
Locomotion library and binds its evaluator and body publisher with
`BodyPolicy::locomotion`. Pin the Locomotion crate and the architecture-specific ONNX
Runtime library alongside the configured model and manifest. The managed host
and Core have no ONNX Runtime dependency. Use the standard `QueryMode` call
to compare the loaded digest with the selected manifest before taking a grant.

### Command timing and receipts

Each `Command::Walk` holds one velocity request for a bounded number of slots. Under the same grant, submit updates with increasing sequence numbers on the same grid, within the grant expiry and mode slot limit. Once a tick selects the new velocity, earlier submissions stop supplying targets. Their unused slots keep their original numbers and settle as skipped. Send the next reference before the current one expires or runs out of slots. A missing reference closes the grid and starts protection and handback checks.

Query the original Submit and slot numbers for their receipts. The slot
receipt records transmission and adoption per axis for the original device
transaction. `Adopted` confirms that the device accepted the target for use.
Check the authorized, timestamped observation stream to see whether each joint
reached its target. To establish body displacement or a stopped body, use a
separately qualified body-motion measurement.

The provider accepts the original device transaction under the live grant and
observation epoch guards supplied by Core. Withdrawal before acceptance leaves
the transaction unaccepted. Once accepted, the provider retains the original
transaction and checks the device generation and cutoff at transmission.
The provider releases both guards before device I/O.

Protection can fence
the device generation independently of the active submission. Handoff also
requires access to the ordinary device handle and fresh stopped evidence.

An admission refusal with no original provider receipt denies the slot.
An accepted request retains the provider's per-axis transmission and adoption
results, including uncertain effects. An interruption before receipt settlement
can leave the recorded device effect unknown.

The grid keeps the next cutoff available while reference publication is busy.
The first-reference cutoff applies to a busy window until the cycle takes the
initial slot and advances the grid. When the window is available, the first
published reference supplies the grid origin. Contention at the applicable
cutoff closes the activation and starts protection from that cutoff. The
ledger worker retires remaining slots after control has stopped selecting them.
When the grant gate is busy, protection may
proceed with the already captured device generation and the original
protection deadline. The gate adopts the matching evidence for settlement.

## Export and check an external model

Export the trained actor as a self-contained `model.onnx` following this
contract. Provide the model revision and a JSON array of `model_joint` and
`body_joint` pairs in the target profile's body order. Use the approved
native ONNX Runtime library for the machine running the command.

Set `ENTRY` to the approved `EntryGate` JSON. It binds `poses` (each carrying
`projected_gravity` plus optional `joint_positions_rad` and
`reset_joint_targets_rad`, defaulting to the qualified model's HOME),
`max_joint_error_rad`, `gravity_error_rad`, and optional `joint_rmse_rad`,
`angular_speed_rad_per_s`, and `first_pose_only`.

```sh
export ONBOARD_SDK_DIR=/absolute/path/to/release-sdks
ci/prepare.sh
cargo run --locked -p onboard-robot-control-locomotion --example locomotion-artifact -- \
  "$ORT" ./export/model.onnx "$JOINTS" "$THREADS" export "$MODEL_VERSION" \
  > ./export/manifest.json
cargo run --locked -p onboard-robot-control-locomotion --example locomotion-artifact -- \
  "$ORT" ./export/model.onnx "$JOINTS" "$THREADS" check ./export/manifest.json "$ENTRY"
```

The exporter reads the ONNX tensor names and joint orders from the actual
model, qualifies the ordered command property, hashes the supplied bytes, and
runs the same CPU warmup used by
`Runtime::load`. The version identifies the artifact. Exporting declares that
the training code used the observation units and reset semantics of this
contract. The check prints the SHA-256 of the qualified model. The commands
read their inputs and write their result to standard output without opening
robot devices or starting the control service.

Onboard submits the pair to the same loader with the target profile's joint
mapping and checks the resulting policy against the prepared body order
before device access. For an approved calibrated velocity or transition policy, bind the
loaded policy with `LocomotionPolicy::with_goal_ranges` before creating its state. Pass the
effective goal ranges from the same prepared body in the same order. Matching
names and finite ordered ranges are required.
The policy intersects these ranges with any model-specific target bounds.
Velocity Walk uses the unprojected actor output as action history.
Both transitions encode the final projected joint target in the actor's action
frame. Core accepts history only when the corresponding device transaction
confirms adoption. Core and the hardware backend independently qualify the
device target. If a walk prepares its home pose, the initiating request has an
original adoption receipt while the status is `AwaitingMotion`. Speed updates
are available once the actor starts. Cancelling the skill remains available
throughout preparation. A policy with home-pose preparation needs a manual
locomotion grant. Finite Walk commands use a policy configured without this
preparation.

Select the terminal rule with `terminal.kind`. For `fixed_pose`, bind the
source grid and the loaded receiver with `LocomotionPolicy::bind_terminal`.
Bind the calibrated goal ranges on both policies first. A finite velocity
plan uses the last configured slots of a sufficiently long zero-velocity
segment. A finite posture transition uses its model's qualified tail.
The evaluator uses the measured position to approach the receiver's entry
pose within the shared joint bounds.

Manual transitions can use `endpoint_hold` or `receiver_handoff`. The
Bipedal to Quadrupedal Transition uses `endpoint_hold` to keep its policy
running at the endpoint. The Quadrupedal to Bipedal Transition uses
`receiver_handoff`. When measured feedback meets the configured readiness
conditions for the required window, the policy can blend into zero-command
Bipedal Walk and keep that policy active. The ordered policy state supplies
the current stage. The selected command carries its actuation and transition
status, and Core publishes completion only after the original device receipt
confirms adoption.

Use the existing audited `ControlPolicy` interface when the model uses a
different observation or action contract.

## Packaged verification

Run `ci/check.sh` to verify the workspace and build a temporary consumer linked
against the packaged `sdk`, `core`, `runtime`, `teaching`, `locomotion`, and
`operator` crates. For a concrete deployment, qualify the selected model bytes
and limits with that installation's calibrated joint mapping, inertial feedback,
and timing budgets.

## Finite Walk plans

Submit `WalkPlan` with adjacent velocity segments and nonzero slot counts on
one Walk grant. The original submit returns `WalkPlanScheduled` with the
board-clock slot grid. The final slot keeps its normal adoption cutoff and
normal completion waits through the remainder of its period. The whole
grid must fit the submit deadline and end before the grant expiry.
The hardware receipt capacity must cover the preceding HoldAndEnable plus
each slot in the activation. Plan admission checks the remaining capacity
under the device owner before publishing the grid. Retained transactions in
earlier grants count against that capacity.

Query the original Submit for `WalkPlanFinished` and its adopted slot count,
close boundary and reason. Slot queries retain the original per-axis
receipts. Acquire and Release queries independently report physical
handoff. An interruption before closure preserves the published grid and sealed
slots and yields `WalkPlanUnconfirmed` on restart.
Use body measurements from this binding and boot at or before the grid end
and no later than the recorded close boundary when qualifying motion.

## Manual locomotion

A simulation profile can enable `locomotion_session: true` in `control.device`.
The Skill Runtime requests one Walk or Transition with `AcquireManualLocomotion`
and starts it after `HoldAndEnable` succeeds. The assembled mode sets the
control period. It is 20 ms in the M3.2 simulation Profile.

For a Walk, `WalkVelocity` updates the forward, lateral and yaw velocities on
the same grant. Stop or X sets all three commands to zero and keeps the skill
active. A later input can resume that Walk. A Transition uses one
`SelectTransition` operation and follows the selected mode's terminal behavior.
Use `QueryLocomotion` on the original Acquire number for its phase and latest
confirmed motion transaction. Query the Acquire itself for grant and handback
state. Use measured feedback to check the physical pose.

In the Web Console, **Cancel** requests `CancelLocomotion(grant)` with a new Release number.
In MuJoCo simulation, Control fences the original writer, restores the world's
initial pose and verifies the reset before confirming the cancellation
receipt. Automatic protection and ordinary Release use stopped-feedback
handback. See the [managed runtime contract](managed-runtime.md#manual-locomotion).

## Finite posture transitions

Use the original transition ONNX and its SHA-256-bound measured reference.
The `onboard-transition-78x23-v1` manifest uses the same tensor, joint and
observation fields as Walk, command units `unit,rad,m`, and reset
`entry_position_current_velocity_then_previous_target`. The ONNX declares
`command_semantics=phase,target_pitch_rad,target_height_m`. Select the
direction explicitly from the approved mode. The loader checks the actor
contract, direction, reference digest, model timing, layout, HOME and action
offset before warming the actor.

Use the same `locomotion-artifact` example for export and cold qualification. The
posture JSON contains `reference`, `direction`, and `limits`. The direction
uses the stable transition ID in [M3.2 inputs](locomotion-inputs.md).

Supply positive
`entry_joint_error_rad`, `entry_gravity_error_rad`,
`entry_angular_speed_rad_per_s`, `tracking_gravity_error_rad`, and
`tracking_angular_speed_rad_per_s` from the target assembly. The loader also
requires `0 < entry_gravity_error_rad <= tracking_gravity_error_rad < π` and
`0 < entry_angular_speed_rad_per_s <= tracking_angular_speed_rad_per_s`.
The two speed limits apply to the magnitude of the measured body angular velocity.
The numeric entry limits apply at entry, and the numeric tracking gravity and
angular speed limits apply throughout tracking without phase exemptions.

```sh
export ONBOARD_SDK_DIR=/absolute/path/to/release-sdks
ci/prepare.sh
cargo run --locked -p onboard-robot-control-locomotion --example locomotion-artifact -- \
  "$ORT" "$ONNX" "$JOINTS" "$THREADS" export-transition "$REVISION" "$POSTURE" \
  > manifest.json
cargo run --locked -p onboard-robot-control-locomotion --example locomotion-artifact -- \
  "$ORT" "$ONNX" "$JOINTS" "$THREADS" check-transition manifest.json "$POSTURE"
```

For an installed mode, use `Runtime::load_transition`, qualify it with
`ReferenceKind::Transition`, and bind `ReferenceInput::Transition` and its
trusted `BodyFeedback`. Initialize policy state with the actor's `new_state`.
The configured cycle period must equal the artifact's policy period and the
activation capacity must cover its full schedule. The measured entry joints,
gravity and angular speed qualify Acquire, the explicit `HoldAndEnable` and
the first scheduled candidate. Core owns the preload, enable and protected
device operations through its existing Hardware Interface paths.

Submit `Command::Transition { sequence }` once on that grant, after the
original `HoldAndEnable` outcome confirms device adoption. The approved mode
determines the direction and all reference coordinates. The slot timestamp
drives phase within the model's settle, motion and terminal intervals.
Forward interpolates the sampled body reference across phase 0 to 1.
Reverse interpolates the measured endpoints across phase 1 to 0.
After the first scheduled candidate, each slot qualifies its own body
feedback against the tracking limits. Inertial and joint evidence stays
subject to the original adoption deadline. Missing or unsafe evidence
closes ordinary dispatch.

Both finite motion commands use the existing wire results
`WalkPlanScheduled`, `WalkPlanUnconfirmed`, and `WalkPlanFinished` and
`WaitCondition::Receipt` or `WaitCondition::WalkFinished`. The grid carries
the authority, first device transaction, original board boot and time,
period, and slot count. Final results add closure time, reason and adopted
slot count. After an interrupted reply, query the original Submit number.
Release and the original Acquire report the existing handback independently.
To verify the physical effect, match observations to the world or device, board clock, activation and interval of the command. If the required height, posture or contact reading is missing, record the effect as unknown.
