<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# Walk model contract

A Walk policy takes a body velocity command and feedback from the body and joints. It returns 23 target joint positions.

To load a policy, supply a self-contained ONNX model, its `manifest.json`, a calibrated joint mapping, the Walk timing budgets and an ONNX Runtime shared library for API 26. Open the library once with `Runtime::open`. Load each policy with `Runtime::load`.

The CPU loader hashes the bytes it will run, checks the tensor and semantic metadata, then warms the session. The process keeps ONNX Runtime loaded. Each Walk session configures its own inference threads. Core checks the model layout against the fleet before opening the run binding. Use `QueryMode { binding, mode }` to read the loaded digest.

## Manifest and model metadata

| Manifest field | Required value |
| --- | --- |
| `contract` | `m3-walk-78x23-v1` |
| `model_version` | Nonempty artifact revision |
| `sha256` | Lowercase SHA-256 of the selected ONNX file |
| `input` and `output` | Objects with actual ONNX `name`, `dtype` of `float32` and `shape` of `[1,78]` and `[1,23]`, respectively |
| `observation_terms` | `base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command` |
| `observation_units` | `["rad/s","unit","rad","rad/s","unit","m/s,m/s,rad/s"]` |
| `position_joints`, `velocity_joints`, `action_joints` | Three ordered arrays of the same 23 unique model joint names |
| `reset` | `zero_action_current_velocity_then_previous` |

### Observation and action order

Use the manifest’s comma-delimited order for `observation_names`, `joint_pos_names`, `joint_vel_names` and `joint_names`. The actor uses a forward-left-up body frame and applies its trained observation normalization. Declare `mg_command_semantics=forward_m_per_s,lateral_m_per_s,yaw_rad_per_s` exactly once in the model. The loader checks the same bytes it hashes.

Supply finite `default_joint_pos` and `action_offset` vectors and a nonzero finite `action_scale` in action order. A scalar scale applies to all joints. For each observation:

1. Subtract HOME from the measured positions in model position order. For the first sample use current measured velocity and zero raw actions.
2. On subsequent samples use the previous measured velocity and the last confirmed raw actions. A discontinuity invalidates the candidate.
3. Convert each raw output to a target with `raw * action_scale + action_offset`. Apply any named `position_target_limits_rad` and return the targets in fleet order. Core enforces the physical limits, deadline and grant separately.

### Bind the policy to a fleet

Onboard passes `Joint` mappings in the calibrated fleet feedback order and selects
`LocomotionReference::Walk` through the managed Runtime. Its policy state factory calls
`LocomotionPolicy::new_state` for each activation, with `OBSERVATIONS` snapshot words,
`ACTIONS` action words and one worker and one output slot. The body sampler
supplies calibrated angular velocity and projected unit gravity. Model and
binding changes require a new assembled mode after the current grant has
settled and handed back. The same policy library loads another compatible
model through the installed configuration.

For a managed process, Onboard selects the artifact and mode budgets in its
profile. The [managed host](managed-runtime.md) calls the assembly's typed
policy preparer during startup. The preparer loads the artifact through the
Locomotion library and binds its evaluator and body publisher with
`FleetPolicy::locomotion`. Pin the Locomotion crate and the architecture-specific ONNX
Runtime library alongside the configured model and manifest. The managed host
and Core have no ONNX Runtime dependency. Use the standard `QueryMode` call
to compare the loaded digest with the selected manifest before taking a grant.

### Command timing and receipts

Each `Command::Walk` holds one velocity request for a bounded number of slots. Under the same grant, submit updates with increasing sequence numbers on the same grid, within the grant expiry and mode slot limit. Once a tick selects the new velocity, earlier submissions stop supplying targets. Their unused slots keep their original numbers and settle as skipped. Send the next reference before the current one expires or runs out of slots. A missing reference closes the grid and starts protection and handback checks.

Each operation has its own submission and slot receipts. A slot receipt tells you which command the device adopted. For joint positions and velocities, read the timed observation stream as an authorized observer. To establish body displacement or a stopped body, use a separately qualified body-motion measurement. The Walk policy uses angular velocity and projected gravity for evaluation.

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
`fleet_joint` pairs in the target profile's fleet order. Use the approved
native ONNX Runtime library for the machine running the command.

Set `ENTRY` to the approved initial posture window JSON. It binds
`projected_gravity`, `gravity_error_rad`, `joint_error_rad` and
`angular_speed_rad_per_s`. The qualified model's HOME supplies the joint centre.

```sh
ci/prepare.sh --all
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
mapping and checks the resulting policy against the prepared fleet order
before device access. For an approved calibrated velocity or transition policy, bind the
loaded policy with `LocomotionPolicy::with_goal_ranges` before creating its state. Pass the
effective goal ranges from the same prepared fleet in the same order. Matching
names and finite ordered ranges are required.
The policy intersects these ranges with any model-specific target bounds.
Velocity Walk uses the unprojected actor output as action history.
Both transitions encode the final projected joint target in the actor's action
frame. Core accepts history only when the corresponding device transaction
confirms adoption. Core and the hardware backend independently qualify the
device target.

An assembly can bind a terminal segment with `LocomotionPolicy::bind_terminal` using
the source mode's configured grid and the receiving mode's loaded policy.
Bind calibrated goal ranges on both policies first. The terminal segment of a
velocity plan uses the last configured number of slots when the admitted plan
has a long enough final zero-velocity segment after motion. A transition
uses the original grid elapsed time and the model's qualified tail.
The same evaluator combines the measured position with the receiver's entry
pose and qualifies the resulting target against the shared range.
After a manual Descent publishes its terminal adoption, its phase-one actor
continues to produce feedback-based targets within the qualified goal ranges.

Use the existing audited `ControlPolicy` interface when the model uses a
different observation or action contract.

## Software fixture

The exporter uses Python 3.12 with `onnx==1.20.1`, `numpy==2.3.5`,
`protobuf==6.33.5`, `ml_dtypes==0.5.4` and
`typing_extensions==4.16.0`. Set `ONNX_RUNTIME_LIBRARY` to the selected
native runtime before building the separate consumer.

```sh
ci/check.sh
read -r _ hardware_sdk < inputs/hardware-sdk.sha256
consumer=$(mktemp -d)
python3 ci/dependencies.py --prepare-reference "$hardware_sdk" target/package "$consumer"
(cd "$consumer" && cargo build --locked --offline --release)
python3.12 ci/fixtures/export_walk_models.py "$consumer/models"
python3 ci/fixtures/walk_model.py "$consumer/target/release" \
    "$ONNX_RUNTIME_LIBRARY" "$consumer/models"
```

The fixture runs the managed host against a 23-axis pseudo-terminal and connects with the packaged SDK over a Unix socket. Its actors exercise observation origins, action offsets and scales, target limits, action history, model selection and continuity across submissions. Pass an incompatible native runtime as a fourth argument to verify that it is rejected before device traffic.

For a robot installation, qualify the selected model bytes and limits with that installation's calibrated joint mapping, inertial feedback and timing budgets.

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
and starts it after `HoldAndEnable` succeeds. The control period is 20 ms.

For a Walk, `WalkVelocity` updates the forward, lateral and yaw velocities on
the same grant. Stop or X sets all three to zero. A later input can resume that
Walk. A Transition uses one `SelectTransition` operation and continues its
terminal control after the final target is adopted. Query the original Acquire
for control status and use measured feedback to check the physical pose.

Cancel skill requests `CancelLocomotion(grant)` with a new Release number.
In Native MuJoCo, Control fences the original writer, restores the world's
initial stand pose and verifies the reset before confirming the cancellation
receipt. Automatic protection and ordinary Release use stopped-feedback
handback. See the [managed runtime contract](managed-runtime.md#manual-locomotion).

## Finite posture transitions

Use the original transition ONNX and its SHA-256-bound measured reference.
The `m3-transition-78x23-v1` manifest uses the same tensor, joint and
observation fields as Walk, command units `unit,rad,m`, and reset
`entry_position_current_velocity_then_previous_target`. The ONNX declares
`mg_command_semantics=phase,target_pitch_rad,target_height_m`. Select the
direction explicitly from the approved mode. The loader checks the actor
contract, direction, reference digest, model timing, layout, HOME and action
offset before warming the actor.

Use the same `locomotion-artifact` example for export and cold qualification. The
posture JSON contains `reference`, `direction`, and `limits`. The direction
uses the stable transition ID in [M3.2 inputs](m32-inputs.md).

Supply positive
`entry_joint_error_rad`, `entry_gravity_error_rad`,
`entry_angular_speed_rad_per_s`, `tracking_gravity_error_rad`, and
`tracking_angular_speed_rad_per_s` from the target assembly. The two speed
limits apply to the magnitude of the measured body angular velocity.
An assembly can explicitly set `active_motion_angular_speed` to `"finite"`
when its qualified moving phase uses orientation protection with finite angular
velocity feedback.

The model's verified settle and movement times define the
start and end of that phase. The numeric entry and tracking limits still apply
at entry, during settle, and from the first terminal slot onward. The configured
tracking gravity limit applies throughout tracking.

```sh
ci/prepare.sh --all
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
