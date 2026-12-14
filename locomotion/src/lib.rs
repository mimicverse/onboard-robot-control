// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Locomotion policies for the versioned Onboard actor observation and action contract.

mod completion;
mod engine;
pub mod entry;
mod onnx;
mod transition;

pub use crate::completion::SettlingLimits;
use crate::engine::Engine;
use crate::entry::QualifiedEntryGate;
pub use crate::entry::{EntryGate, EntryPoseSpec, EntryPosesFile, EntryReport};
pub use crate::transition::{
    SelfContainedTransition, TransitionDirection, TransitionLimits, TransitionSource,
};
use onboard_robot_control_sdk::{
    ActuationPhase, BodyObservation, ControlPolicy, FragmentOutput, JointFeedback, MotionStage,
    PolicyObservation, PolicyReference, PolicySnapshot, PolicyState, PrefixRequirement,
    TransitionProgress, TransitionSchedule,
};
use ort::session::ModelMetadata;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs, io,
    num::{NonZeroU32, NonZeroUsize},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Observation snapshot words required by this policy.
pub const OBSERVATIONS: usize = 78;
/// Raw action words required by this policy.
pub const ACTIONS: usize = 23;

const POSITION: usize = 6;
const VELOCITY: usize = POSITION + ACTIONS;
const HISTORY: usize = VELOCITY + ACTIONS;
const COMMAND: usize = HISTORY + ACTIONS;
const HOME_RAMP_WORDS: usize = ACTIONS;
const CONTRACT: &str = "onboard-walk-78x23-v1";
const TERMS: &str = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command";
const UNITS: [&str; 6] = ["rad/s", "unit", "rad", "rad/s", "unit", "m/s,m/s,rad/s"];
const RESET_ZERO_ACTION: &str = "zero_action_current_velocity_then_previous";
const RESET_ENTRY_POSITION: &str = "entry_position_current_velocity_then_previous_target";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ActionHistoryReset {
    ZeroAction,
    EntryPosition,
}

impl ActionHistoryReset {
    fn parse(value: &str) -> io::Result<Self> {
        match value {
            RESET_ZERO_ACTION => Ok(Self::ZeroAction),
            RESET_ENTRY_POSITION => Ok(Self::EntryPosition),
            _ => Err(invalid("unsupported policy reset strategy in manifest")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::ZeroAction => RESET_ZERO_ACTION,
            Self::EntryPosition => RESET_ENTRY_POSITION,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Contract {
    Velocity,
    TrajectoryTransition,
    SelfContainedTransition,
}

impl Contract {
    fn name(self) -> &'static str {
        match self {
            Self::Velocity => CONTRACT,
            Self::TrajectoryTransition | Self::SelfContainedTransition => {
                "onboard-transition-78x23-v1"
            }
        }
    }

    fn semantics(self) -> &'static str {
        match self {
            Self::Velocity => "forward_m_per_s,lateral_m_per_s,yaw_rad_per_s",
            Self::TrajectoryTransition => transition::SEMANTICS,
            Self::SelfContainedTransition => transition::ZERO_COMMAND_SEMANTICS,
        }
    }

    fn units(self) -> [&'static str; 6] {
        let mut units = UNITS;
        match self {
            Self::Velocity => {}
            Self::TrajectoryTransition => units[5] = "unit,rad,m",
            Self::SelfContainedTransition => units[5] = "unit,unit,unit",
        }
        units
    }

    fn reset(self) -> ActionHistoryReset {
        match self {
            Self::Velocity => ActionHistoryReset::ZeroAction,
            Self::TrajectoryTransition | Self::SelfContainedTransition => {
                ActionHistoryReset::EntryPosition
            }
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    contract: String,
    model_version: String,
    sha256: String,
    input: TensorSpec,
    output: TensorSpec,
    observation_terms: String,
    observation_units: [String; 6],
    position_joints: [String; ACTIONS],
    velocity_joints: [String; ACTIONS],
    action_joints: [String; ACTIONS],
    reset: String,
    delay_actor_body_one_tick: bool,
    delay_joint_velocity_one_tick: bool,
}

#[derive(Clone, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct TensorSpec {
    name: String,
    dtype: String,
    shape: [usize; 2],
}

/// A model joint and its calibrated body joint, in body order.
pub struct Joint<'a> {
    pub model_joint: &'a str,
    pub body_joint: &'a str,
}

/// The effective calibrated goal limits for one axis in body order.
pub struct JointGoalRange<'a> {
    pub body_joint: &'a str,
    pub limits_rad: [f64; 2],
}

struct Axis {
    body: String,
    position: usize,
    velocity: usize,
    action: usize,
    home: f32,
    offset: f32,
    scale: f32,
    bounds: Option<[f64; 2]>,
    handoff_target: Option<f64>,
}

impl Axis {
    fn bind_goal_range(&mut self, range: &JointGoalRange<'_>) -> io::Result<()> {
        let [low, high] = range.limits_rad;
        if self.body != range.body_joint || !low.is_finite() || !high.is_finite() || low > high {
            return Err(invalid(
                "Walk goal range differs from the calibrated binding",
            ));
        }
        let (low, high) = self.bounds.map_or((low, high), |[model_low, model_high]| {
            (low.max(model_low), high.min(model_high))
        });
        if low > high {
            return Err(invalid(
                "Walk model and calibrated goal ranges do not overlap",
            ));
        }
        self.bounds = Some([low, high]);
        Ok(())
    }
}

/// The explicit process-wide ONNX Runtime selected by the assembly.
pub struct Runtime {
    _installed: (),
}

enum PolicyKind<'a> {
    Velocity {
        entry: Option<&'a EntryGate>,
    },
    TrajectoryTransition {
        source: TransitionSource<'a>,
    },
    SelfContainedTransition {
        source: Option<SelfContainedTransition>,
        entry: Option<&'a EntryGate>,
    },
}

impl PolicyKind<'_> {
    fn contract(&self) -> Contract {
        match self {
            Self::Velocity { .. } => Contract::Velocity,
            Self::TrajectoryTransition { .. } => Contract::TrajectoryTransition,
            Self::SelfContainedTransition { .. } => Contract::SelfContainedTransition,
        }
    }
}

impl Runtime {
    /// Initialize the process with the selected shared library before loading any models.
    pub fn open(library: &Path) -> io::Result<Self> {
        engine::install_runtime(library)?;
        Ok(Self { _installed: () })
    }

    /// Verify the model, manifest and joint binding, then warm the reusable CPU session.
    pub fn load(
        &self,
        model: &Path,
        manifest: &Path,
        entry: EntryGate,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<LocomotionPolicy> {
        self.load_policy(
            model,
            manifest,
            joints,
            inference_threads,
            PolicyKind::Velocity {
                entry: Some(&entry),
            },
        )
    }

    /// Verify and warm a trajectory-guided posture transition and its bound reference.
    pub fn load_transition(
        &self,
        model: &Path,
        manifest: &Path,
        source: TransitionSource<'_>,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<LocomotionPolicy> {
        self.load_policy(
            model,
            manifest,
            joints,
            inference_threads,
            PolicyKind::TrajectoryTransition { source },
        )
    }

    /// Verify and warm a self-contained zero-command posture transition (no external trajectory reference).
    pub fn load_self_contained_transition(
        &self,
        model: &Path,
        manifest: &Path,
        source: SelfContainedTransition,
        entry: EntryGate,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<LocomotionPolicy> {
        self.load_policy(
            model,
            manifest,
            joints,
            inference_threads,
            PolicyKind::SelfContainedTransition {
                source: Some(source),
                entry: Some(&entry),
            },
        )
    }

    fn load_policy(
        &self,
        model: &Path,
        manifest: &Path,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
        kind: PolicyKind<'_>,
    ) -> io::Result<LocomotionPolicy> {
        let manifest: Manifest = serde_json::from_slice(&fs::read(manifest)?)?;
        let (policy, _) = prepare(
            model,
            &manifest.model_version,
            Some(&manifest),
            joints,
            inference_threads,
            kind,
        )?;
        Ok(policy)
    }

    /// Generate a velocity manifest after qualifying and warming the actual model.
    pub fn export_manifest(
        &self,
        model: &Path,
        model_version: &str,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<Vec<u8>> {
        let (_, manifest) = prepare(
            model,
            model_version,
            None,
            joints,
            inference_threads,
            PolicyKind::Velocity { entry: None },
        )?;
        serde_json::to_vec_pretty(&manifest).map_err(Into::into)
    }

    /// Export a manifest using the same qualification as trajectory transition startup.
    pub fn export_transition_manifest(
        &self,
        model: &Path,
        model_version: &str,
        source: TransitionSource<'_>,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<Vec<u8>> {
        let (_, manifest) = prepare(
            model,
            model_version,
            None,
            joints,
            inference_threads,
            PolicyKind::TrajectoryTransition { source },
        )?;
        serde_json::to_vec_pretty(&manifest).map_err(Into::into)
    }

    /// Export a manifest for a self-contained zero-command posture transition.
    pub fn export_self_contained_transition_manifest(
        &self,
        model: &Path,
        model_version: &str,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<Vec<u8>> {
        let (_, manifest) = prepare(
            model,
            model_version,
            None,
            joints,
            inference_threads,
            PolicyKind::SelfContainedTransition {
                source: None,
                entry: None,
            },
        )?;
        serde_json::to_vec_pretty(&manifest).map_err(Into::into)
    }
}

fn model_default_gravity(metadata: &onnx::Metadata) -> io::Result<Option<[f64; 3]>> {
    let Some(raw) = metadata.optional_str("default_root_quat")? else {
        return Ok(None);
    };
    let parts: Vec<f64> = raw
        .split(',')
        .map(|s| s.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| invalid("invalid ONNX default_root_quat metadata"))?;
    let [w, x, y, z]: [f64; 4] = parts
        .try_into()
        .map_err(|_| invalid("ONNX default_root_quat must contain 4 numbers [w,x,y,z]"))?;
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if !norm.is_finite() || norm <= 1e-6 {
        return Err(invalid(
            "ONNX default_root_quat must be finite and non-zero",
        ));
    }
    let (w, x, y, z) = (w / norm, x / norm, y / norm, z / norm);
    // Rotate world gravity [0, 0, -1] into the body frame via q^-1.
    Ok(Some([
        2.0 * (w * y - x * z),
        -2.0 * (y * z + w * x),
        2.0 * (x * x + y * y) - 1.0,
    ]))
}

fn prepare(
    model: &Path,
    model_version: &str,
    expected: Option<&Manifest>,
    joints: &[Joint<'_>; ACTIONS],
    inference_threads: NonZeroUsize,
    kind: PolicyKind<'_>,
) -> io::Result<(LocomotionPolicy, Manifest)> {
    let model = fs::read(model)?;
    let digest = format!("{:x}", Sha256::digest(&model));
    let contract = kind.contract();
    if let Some(manifest) = expected {
        if manifest.sha256 != digest {
            return Err(invalid("Walk model SHA-256 differs from its manifest"));
        }
        manifest.validate(contract)?;
    }
    let metadata = onnx::qualify(&model, contract.semantics())?;
    let (trajectory, self_contained, entry_spec) = match kind {
        PolicyKind::Velocity { entry } => (None, None, entry),
        PolicyKind::TrajectoryTransition { source } => (
            Some(transition::Material::load(&metadata, source)?),
            None,
            None,
        ),
        PolicyKind::SelfContainedTransition { source, entry } => {
            let model_gravity = model_default_gravity(&metadata)?;
            let motion = source
                .map(|src| transition::Motion::self_contained(src, model_gravity))
                .transpose()?;
            (None, motion, entry)
        }
    };
    let (engine, axes, manifest, entry_gate) = Engine::load(
        engine::QualifiedModel {
            bytes: &model,
            digest,
            metadata: &metadata,
            contract,
        },
        model_version,
        expected,
        joints,
        inference_threads,
        trajectory.as_ref(),
        entry_spec,
    )?;
    let reset = ActionHistoryReset::parse(&manifest.reset)?;
    let motion = match (trajectory, self_contained) {
        (Some(material), None) => Some(Arc::new(transition::Motion::Trajectory(material.motion))),
        (None, Some(motion)) => Some(Arc::new(motion)),
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!(),
    };
    Ok((
        LocomotionPolicy {
            digest: manifest.sha256.clone(),
            axes: Arc::new(axes),
            motion,
            entry: entry_gate.map(Arc::new),
            reset,
            terminal: None,
            completion: None,
            delay_actor_body_one_tick: manifest.delay_actor_body_one_tick,
            delay_joint_velocity_one_tick: manifest.delay_joint_velocity_one_tick,
            imu_median_filter: false,
            reject_out_of_bounds_action: false,
            home_ramp: None,
            min_home_gravity_alignment: None,
            engine: Arc::new(Mutex::new(engine)),
        },
        manifest,
    ))
}

impl Manifest {
    fn inspect(
        model_version: &str,
        sha256: String,
        input: TensorSpec,
        output: TensorSpec,
        metadata: &ModelMetadata<'_>,
        onnx_metadata: &onnx::Metadata,
        contract: Contract,
    ) -> io::Result<(Self, [Option<bool>; 2])> {
        let malformed = |key| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid or missing Walk ONNX metadata {key}"),
            )
        };
        let observe = |key| metadata.custom(key).ok_or_else(|| malformed(key));
        let joints = |key| {
            observe(key)?
                .split(',')
                .map(str::to_owned)
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| malformed(key))
        };
        let declared_body_delay = onnx_metadata.optional_bool("delay_actor_body_one_tick")?;
        let declared_velocity_delay =
            onnx_metadata.optional_bool("delay_joint_velocity_one_tick")?;
        Ok((
            Self {
                contract: contract.name().into(),
                model_version: model_version.into(),
                sha256,
                input,
                output,
                observation_terms: observe("observation_names")?,
                observation_units: contract.units().map(str::to_owned),
                position_joints: joints("joint_pos_names")?,
                velocity_joints: joints("joint_vel_names")?,
                action_joints: joints("joint_names")?,
                reset: contract.reset().as_str().into(),
                delay_actor_body_one_tick: declared_body_delay.unwrap_or(false),
                delay_joint_velocity_one_tick: declared_velocity_delay.unwrap_or(false),
            },
            [declared_body_delay, declared_velocity_delay],
        ))
    }

    fn match_model(&self, inspected: &Self, declared_delays: [Option<bool>; 2]) -> io::Result<()> {
        if self.input != inspected.input || self.output != inspected.output {
            return Err(invalid(
                "Walk ONNX tensor contract differs from its manifest",
            ));
        }
        if self.observation_terms != inspected.observation_terms
            || self.position_joints != inspected.position_joints
            || self.velocity_joints != inspected.velocity_joints
            || self.action_joints != inspected.action_joints
        {
            return Err(invalid(
                "Walk ONNX semantic metadata differs from its manifest",
            ));
        }
        if declared_delays[0].is_some_and(|declared| declared != self.delay_actor_body_one_tick) {
            return Err(invalid(
                "Walk ONNX delay_actor_body_one_tick metadata differs from its manifest",
            ));
        }
        if declared_delays[1].is_some_and(|declared| declared != self.delay_joint_velocity_one_tick)
        {
            return Err(invalid(
                "Walk ONNX delay_joint_velocity_one_tick metadata differs from its manifest",
            ));
        }
        Ok(())
    }

    fn validate(&self, contract: Contract) -> io::Result<()> {
        if self.contract != contract.name()
            || self.model_version.trim().is_empty()
            || self.observation_terms != TERMS
            || self.observation_units != contract.units()
            || ActionHistoryReset::parse(&self.reset)? != contract.reset()
            || !self.input.valid(OBSERVATIONS)
            || !self.output.valid(ACTIONS)
        {
            return Err(invalid("unsupported Walk manifest contract"));
        }
        Ok(())
    }

    fn bind(
        &self,
        joints: &[Joint<'_>; ACTIONS],
        metadata: &ModelMetadata<'_>,
    ) -> io::Result<[Axis; ACTIONS]> {
        let home = model_vector(metadata, "default_joint_pos", false)?;
        let offset = model_vector(metadata, "action_offset", false)?;
        let scale = model_vector(metadata, "action_scale", true)?;
        if scale.contains(&0.0) {
            return Err(invalid("Walk model action scale contains zero"));
        }
        let bounds_key = "position_target_limits_rad";
        let invalid_bounds = || invalid("invalid Walk model position target bounds");
        let mut bounds: BTreeMap<String, [f64; 2]> = BTreeMap::new();
        // Use the key inventory to distinguish an omitted property from an
        // empty value, which the Runtime string lookup represents identically.
        let keys = metadata.custom_keys().map_err(io::Error::other)?;
        if keys.iter().any(|key| key == bounds_key) {
            let value = metadata.custom(bounds_key).ok_or_else(invalid_bounds)?;
            bounds = serde_json::from_str(&value).map_err(|_| invalid_bounds())?;
        }
        if bounds.iter().any(|(name, [low, high])| {
            !self.action_joints.contains(name)
                || !low.is_finite()
                || !high.is_finite()
                || low >= high
        }) {
            return Err(invalid_bounds());
        }

        let mut slots = [[false; ACTIONS]; 3];
        let mut bound = Vec::with_capacity(ACTIONS);
        for (index, joint) in joints.iter().enumerate() {
            if joint.body_joint.trim().is_empty()
                || joint.model_joint.trim().is_empty()
                || joint.model_joint.contains(',')
                || joints[..index]
                    .iter()
                    .any(|prior| prior.body_joint == joint.body_joint)
            {
                return Err(invalid("invalid Walk model or body joint identity"));
            }
            let orders = [
                &self.position_joints,
                &self.velocity_joints,
                &self.action_joints,
            ];
            let mut indexes = [0; 3];
            for ((order, used), index) in orders.into_iter().zip(&mut slots).zip(&mut indexes) {
                *index = order
                    .iter()
                    .position(|name| name == joint.model_joint)
                    .filter(|index| !std::mem::replace(&mut used[*index], true))
                    .ok_or_else(|| {
                        invalid("Walk joint order differs from the calibrated binding")
                    })?;
            }
            let action = indexes[2];
            bound.push(Axis {
                body: joint.body_joint.into(),
                position: indexes[0],
                velocity: indexes[1],
                action,
                home: home[action],
                offset: offset[action],
                scale: scale[action],
                bounds: bounds.get(joint.model_joint).copied(),
                handoff_target: None,
            });
        }
        Ok(bound.try_into().unwrap_or_else(|_| unreachable!()))
    }
}

fn model_vector(
    metadata: &ModelMetadata<'_>,
    key: &'static str,
    scalar: bool,
) -> io::Result<[f32; ACTIONS]> {
    let malformed = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid or missing Walk ONNX metadata {key}"),
        )
    };
    let value = metadata.custom(key).ok_or_else(malformed)?;
    let entries: Vec<f32> = value
        .split(',')
        .map(|entry| entry.trim().parse())
        .collect::<Result<_, _>>()
        .map_err(|_| malformed())?;
    if !entries.iter().all(|entry| entry.is_finite()) {
        return Err(malformed());
    }
    if scalar && let [value] = entries.as_slice() {
        return Ok([*value; ACTIONS]);
    }
    entries.try_into().map_err(|_| malformed())
}

impl TensorSpec {
    fn valid(&self, width: usize) -> bool {
        !self.name.trim().is_empty() && self.dtype == "float32" && self.shape == [1, width]
    }
}

/// The loaded model and its fixed joint projection for one assembled mode.
pub struct LocomotionPolicy {
    digest: String,
    axes: Arc<[Axis; ACTIONS]>,
    motion: Option<Arc<transition::Motion>>,
    entry: Option<Arc<QualifiedEntryGate>>,
    reset: ActionHistoryReset,
    terminal: Option<TerminalGoal>,
    completion: Option<Arc<completion::Completion>>,
    delay_actor_body_one_tick: bool,
    delay_joint_velocity_one_tick: bool,
    imu_median_filter: bool,
    reject_out_of_bounds_action: bool,
    home_ramp: Option<HomeRamp>,
    min_home_gravity_alignment: Option<f64>,
    engine: Arc<Mutex<Engine>>,
}

#[derive(Clone, Copy)]
struct HomeRamp {
    ticks: u64,
    bypass_error_rad: f64,
}

struct HomeRampState {
    settings: HomeRamp,
    from: Option<(u64, [f64; ACTIONS])>,
}

struct TerminalGoal {
    slots: u32,
    compensation: f64,
    axes: [(f64, [f64; 2]); ACTIONS],
}

impl TerminalGoal {
    fn blend(
        &self,
        reference: PolicyReference<'_>,
        motion: Option<&transition::Motion>,
    ) -> Option<f64> {
        let remaining = match reference {
            PolicyReference::WalkPlan {
                remaining_slots,
                terminal_zero_slots,
                ..
            } if terminal_zero_slots >= self.slots => remaining_slots,
            PolicyReference::Transition { elapsed } => motion?.terminal_slots_remaining(elapsed)?,
            _ => return None,
        };
        if !(1..=self.slots).contains(&remaining) {
            return None;
        }
        let progress = f64::from(self.slots - remaining + 1) / f64::from(self.slots);
        Some(progress * progress * (3.0 - 2.0 * progress))
    }
}

impl LocomotionPolicy {
    /// Whether the actor's body inertial observation uses a one-tick delay.
    pub fn delay_actor_body_one_tick(&self) -> bool {
        self.delay_actor_body_one_tick
    }

    /// Whether the actor's joint velocity observation uses a one-tick delay.
    pub fn delay_joint_velocity_one_tick(&self) -> bool {
        self.delay_joint_velocity_one_tick
    }

    /// Enable the causal 3-sample median filter on IMU angular velocity and projected gravity.
    pub fn with_imu_median_filter(mut self, enabled: bool) -> Self {
        self.imu_median_filter = enabled;
        self
    }

    /// Reject policy actions that exceed bound joint limits instead of clamping them.
    pub fn with_reject_out_of_bounds_action(mut self, enabled: bool) -> Self {
        self.reject_out_of_bounds_action = enabled;
        self
    }

    pub fn bind_velocity_orientation(&mut self, minimum_alignment: f64) -> io::Result<()> {
        if self.motion.is_some()
            || self.entry.as_ref().is_none_or(|e| e.pose_count() != 1)
            || !(-1.0..1.0).contains(&minimum_alignment)
        {
            return Err(invalid("Invalid velocity policy gravity alignment"));
        }
        self.min_home_gravity_alignment = Some(minimum_alignment);
        Ok(())
    }

    /// Bind a smooth startup move to the actor HOME on the control grid.
    pub fn bind_home_ramp(
        &mut self,
        period: Duration,
        duration: Duration,
        bypass_error_rad: f64,
    ) -> io::Result<()> {
        if self.motion.is_some()
            || period.is_zero()
            || duration.is_zero()
            || !duration.as_nanos().is_multiple_of(period.as_nanos())
            || !bypass_error_rad.is_finite()
            || bypass_error_rad < 0.0
        {
            return Err(invalid("invalid velocity policy HOME ramp"));
        }
        let ticks = u64::try_from(duration.as_nanos() / period.as_nanos())
            .map_err(|_| invalid("HOME ramp exceeds the control grid"))?;
        self.home_ramp = Some(HomeRamp {
            ticks,
            bypass_error_rad,
        });
        Ok(())
    }

    pub fn snapshot_words(&self) -> usize {
        snapshot_words(self.home_ramp.is_some(), self.completion.as_deref())
    }

    /// Bind a loaded policy to the assembly's effective goal ranges.
    /// Call before creating policy state. Model-specific ranges can narrow the
    /// projection. Core and the hardware backend still qualify each target.
    pub fn with_goal_ranges(mut self, ranges: &[JointGoalRange<'_>; ACTIONS]) -> io::Result<Self> {
        let axes = Arc::get_mut(&mut self.axes).ok_or_else(|| {
            invalid("Walk goal ranges must be bound before creating policy state")
        })?;
        for (axis, range) in axes.iter_mut().zip(ranges) {
            axis.bind_goal_range(range)?;
        }
        Ok(self)
    }

    /// Bind the final plan segment to the receiving mode's loaded entry pose.
    /// Use the source mode's qualified grid and bind both goal ranges first.
    pub fn bind_terminal(
        &mut self,
        receiver: &Self,
        period: Duration,
        capacity: NonZeroU32,
        duration: Duration,
        compensation: f64,
    ) -> io::Result<()> {
        if self.completion.is_some()
            || !compensation.is_finite()
            || compensation < 0.0
            || receiver.entry.as_ref().is_some_and(|e| e.pose_count() != 1)
        {
            return Err(invalid("invalid terminal compensation or conflicting hold"));
        }
        let slots = self.terminal_slots(period, capacity, duration)?.get();
        let receiver_positions = receiver
            .entry
            .as_deref()
            .map(QualifiedEntryGate::primary_positions);
        let mut axes = [(0.0, [0.0; 2]); ACTIONS];
        for (index, ((destination, source), target)) in axes
            .iter_mut()
            .zip(self.axes.iter())
            .zip(receiver.axes.iter())
            .enumerate()
        {
            let [source_low, source_high] = source.bounds.ok_or_else(missing)?;
            let [target_low, target_high] = target.bounds.ok_or_else(missing)?;
            let low = source_low.max(target_low);
            let high = source_high.min(target_high);
            let home = receiver_positions.map_or_else(|| f64::from(target.home), |pos| pos[index]);
            if source.body != target.body || !(low..=high).contains(&home) {
                return Err(invalid(
                    "receiving entry pose differs from the shared axis bounds",
                ));
            }
            *destination = (home, [low, high]);
        }
        self.terminal = Some(TerminalGoal {
            slots,
            compensation,
            axes,
        });
        Ok(())
    }

    /// Complete any posture transition once the measured endpoint has settled.
    pub fn bind_endpoint_hold(&mut self, limits: SettlingLimits) -> io::Result<()> {
        if self.terminal.is_some() {
            return Err(invalid(
                "Endpoint hold conflicts with a fixed terminal blend",
            ));
        }
        let motion = self
            .motion
            .as_mut()
            .and_then(Arc::get_mut)
            .ok_or_else(|| invalid("Endpoint hold requires an unbound posture transition"))?;
        let limits = motion.configure_endpoint_hold(limits)?;
        self.completion = Some(Arc::new(completion::Completion::EndpointHold(limits)));
        Ok(())
    }

    /// Bind the receiving policy to the original transition activation.
    pub fn bind_receiver_handoff(
        &mut self,
        receiver: &Self,
        duration: Duration,
        settling: SettlingLimits,
        handoff_joint_error_rad: f64,
    ) -> io::Result<()> {
        let motion = self
            .motion
            .as_ref()
            .filter(|motion| motion.is_reverse_trajectory())
            .ok_or_else(missing)?;
        let settling = settling.qualify(motion.period(), Some(motion.tail()))?;
        if self.terminal.is_some()
            || receiver.home_ramp.is_some()
            || duration.is_zero()
            || !handoff_joint_error_rad.is_finite()
            || handoff_joint_error_rad <= 0.0
            || duration.checked_add(settling.readiness_timeout).is_none()
        {
            return Err(invalid(
                "Receiver handoff requires a qualified posture transition and a distinct velocity policy",
            ));
        }
        for (source, incoming) in self.axes.iter().zip(receiver.axes.iter()) {
            let [lower, upper] = source.bounds.ok_or_else(missing)?;
            let [incoming_lower, incoming_upper] = incoming.bounds.ok_or_else(missing)?;
            if source.body != incoming.body || lower.max(incoming_lower) > upper.min(incoming_upper)
            {
                return Err(invalid(
                    "The transition and its receiver must share the qualified joint layout",
                ));
            }
        }
        let entry = receiver
            .entry
            .as_ref()
            .filter(|e| e.pose_count() == 1)
            .map(Arc::clone)
            .ok_or_else(missing)?;
        self.completion = Some(Arc::new(completion::Completion::ReceiverHandoff(
            completion::ReceivingPolicy {
                config: completion::ReceiverConfig {
                    axes: Arc::clone(&receiver.axes),
                    entry,
                    min_gravity_alignment: receiver
                        .min_home_gravity_alignment
                        .ok_or_else(missing)?,
                    settling,
                    handoff_joint_error_rad,
                    blend: duration,
                    delay_actor_body_one_tick: receiver.delay_actor_body_one_tick,
                    delay_joint_velocity_one_tick: receiver.delay_joint_velocity_one_tick,
                },
                engine: Arc::clone(&receiver.engine),
            },
        )));
        Ok(())
    }

    fn terminal_slots(
        &self,
        period: Duration,
        capacity: NonZeroU32,
        duration: Duration,
    ) -> io::Result<NonZeroU32> {
        if period.is_zero() || !duration.as_nanos().is_multiple_of(period.as_nanos()) {
            return Err(invalid("invalid terminal plan timing"));
        }
        let slots = u32::try_from(duration.as_nanos() / period.as_nanos())
            .ok()
            .and_then(NonZeroU32::new)
            .filter(|slots| *slots <= capacity)
            .ok_or_else(|| invalid("terminal segment exceeds the configured grid"))?;
        if let Some(motion) = &self.motion
            && (motion.schedule()
                != Some(TransitionSchedule {
                    period,
                    slots: capacity,
                })
                || duration > motion.tail())
        {
            return Err(invalid(
                "terminal segment exceeds the transition tail or differs from its grid",
            ));
        }
        Ok(slots)
    }

    /// Reset the velocity observation history for a new activation.
    pub fn new_state(&self) -> Box<dyn PolicyState> {
        Box::new(self.history(None))
    }

    /// Initialize a policy from the physical target and encoder velocities
    /// of the last command actually sent during powered preparation.
    pub fn powered_state(
        &self,
        targets: &[f64],
        velocities: &[f64],
    ) -> io::Result<Box<dyn PolicyState>> {
        if self.reset != ActionHistoryReset::EntryPosition {
            return Ok(self.new_state());
        }
        if targets.len() != ACTIONS
            || velocities.len() != ACTIONS
            || !targets
                .iter()
                .chain(velocities)
                .all(|value| value.is_finite())
        {
            return Err(invalid("Invalid powered transition history"));
        }
        let mut action = [0.0; ACTIONS];
        let mut velocity = [0.0; ACTIONS];
        for (i, axis) in self.axes.iter().enumerate() {
            action[axis.action] = (targets[i] - f64::from(axis.offset)) / f64::from(axis.scale);
            velocity[axis.velocity] = velocities[i];
        }
        Ok(Box::new(
            self.history(Some(EntryHistory { action, velocity })),
        ))
    }

    fn history(&self, entry: Option<EntryHistory>) -> History {
        History {
            entry,
            entry_gate: self.entry.clone(),
            axes: Arc::clone(&self.axes),
            motion: self.motion.clone(),
            reset: self.reset,
            previous: None,
            delay_actor_body_one_tick: self.delay_actor_body_one_tick,
            delay_joint_velocity_one_tick: self.delay_joint_velocity_one_tick,
            imu_filter: self.imu_median_filter.then(ImuMedian3::default),
            completion: self.completion.clone(),
            completion_state: completion::CompletionState::default(),
            orientation: self.entry.clone().zip(self.min_home_gravity_alignment),
            home_ramp: self.home_ramp.map(|settings| HomeRampState {
                settings,
                from: None,
            }),
        }
    }
}

impl ControlPolicy for LocomotionPolicy {
    fn validate_layout(
        &self,
        joints: &[&str],
        snapshot_words: usize,
        action_words: usize,
    ) -> io::Result<()> {
        if snapshot_words != self.snapshot_words()
            || action_words != ACTIONS
            || joints.len() != ACTIONS
            || joints
                .iter()
                .zip(self.axes.iter())
                .any(|(name, axis)| *name != axis.body)
        {
            return Err(invalid(
                "Walk workspaces or body order differ from the loaded binding",
            ));
        }
        Ok(())
    }

    fn model_sha256(&self) -> Option<&str> {
        Some(&self.digest)
    }

    fn transition_schedule(&self) -> Option<TransitionSchedule> {
        self.motion.as_ref().and_then(|motion| motion.schedule())
    }

    fn support_tail_slots(&self) -> Option<std::num::NonZeroU32> {
        if self.completion.is_some() {
            let motion = self.motion.as_ref()?;
            let period = motion.period().as_nanos();
            return NonZeroU32::new(u32::try_from(motion.tail().as_nanos() / period).ok()?);
        }
        self.terminal
            .as_ref()
            .and_then(|goal| NonZeroU32::new(goal.slots))
    }

    fn feedback_transition(&self) -> bool {
        self.completion.is_some()
    }

    fn requires_manual_grid(&self) -> bool {
        self.home_ramp.is_some() || self.feedback_transition()
    }

    fn powered_entry(&self) -> Option<Vec<onboard_robot_control_sdk::PoweredEntryAxis>> {
        self.entry.as_deref()?.powered_entry(&self.axes)
    }

    fn qualify_entry(&self, feedback: &dyn JointFeedback, body: BodyObservation) -> io::Result<()> {
        let gate = self.entry.as_deref().ok_or_else(missing)?;
        let report = gate.qualify(&self.axes, feedback, body, None)?;
        if !report.entry_ready() {
            return Err(invalid(
                "policy entry pose or orientation is outside the qualified window",
            ));
        }
        Ok(())
    }

    fn evaluate(
        &self,
        snapshot: PolicySnapshot<'_>,
        output: &mut FragmentOutput<'_>,
    ) -> io::Result<()> {
        if !matches!(
            (&self.motion, snapshot.observation.reference),
            (
                None,
                PolicyReference::Walk(_) | PolicyReference::WalkPlan { .. }
            ) | (Some(_), PolicyReference::Transition { .. })
        ) || snapshot.observation.body.is_none()
        {
            return Err(missing());
        }
        if snapshot.state.len() != self.snapshot_words() {
            return Err(missing());
        }
        let (state, extra) = snapshot.state.split_at(OBSERVATIONS);
        let (ramp, completion) = extra.split_at(self.home_ramp.map_or(0, |_| HOME_RAMP_WORDS));
        let state: &[f64; OBSERVATIONS] = state.try_into().map_err(|_| missing())?;
        let input = state.map(|value| value as f32);
        if !input.iter().all(|value| value.is_finite()) {
            return Err(missing());
        }
        if Instant::now() >= snapshot.observation.cutoff {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let step = output.step(0).ok_or_else(missing)?;
        let raw: &mut [f64; ACTIONS] = step.raw_action.try_into().map_err(|_| missing())?;
        let positions: &mut [f64; ACTIONS] =
            step.positions_rad.try_into().map_err(|_| missing())?;
        step.control.prefix = Some(
            snapshot
                .observation
                .adopted
                .last()
                .map_or(PrefixRequirement::Any, |prior| {
                    PrefixRequirement::PreviousAdoption(prior.transaction)
                }),
        );
        if self.completion.is_some() {
            step.control.transition = match snapshot.stage {
                MotionStage::HoldingEndpoint | MotionStage::ReceiverSupport => {
                    TransitionProgress::Complete
                }
                _ => TransitionProgress::InProgress,
            };
        }
        let receiver = match snapshot.stage {
            MotionStage::ReceiverBlend { .. } | MotionStage::ReceiverSupport => {
                let Some(completion::Completion::ReceiverHandoff(receiver)) =
                    self.completion.as_deref()
                else {
                    return Err(missing());
                };
                let incoming: &[f64; OBSERVATIONS] =
                    completion.try_into().map_err(|_| missing())?;
                let incoming = incoming.map(|value| value as f32);
                if !incoming.iter().all(|value| value.is_finite()) {
                    return Err(missing());
                }
                step.control.actuation = ActuationPhase::Receiver;
                let mut engine = receiver
                    .engine
                    .try_lock()
                    .map_err(|_| io::ErrorKind::WouldBlock)?;
                let action = engine.run(&incoming)?;
                if snapshot.stage == MotionStage::ReceiverSupport {
                    *raw = action.map(f64::from);
                    for ((position, source), incoming) in positions
                        .iter_mut()
                        .zip(self.axes.iter())
                        .zip(receiver.config.axes.iter())
                    {
                        *position = shared_target(
                            source,
                            incoming,
                            &action,
                            self.reject_out_of_bounds_action,
                        )?;
                    }
                    return Ok(());
                }
                Some((receiver, action))
            }
            _ => None,
        };
        if let MotionStage::HomeRamp { weight } = snapshot.stage {
            step.control.preparing_walk = true;
            raw.fill(0.0);
            for ((position, axis), &initial) in positions.iter_mut().zip(self.axes.iter()).zip(ramp)
            {
                let target = initial + weight * (f64::from(axis.home) - initial);
                if !target.is_finite() {
                    return Err(missing());
                }
                *position = axis
                    .bounds
                    .map_or(target, |[low, high]| target.clamp(low, high));
            }
            return Ok(());
        }
        let mut engine = self
            .engine
            .try_lock()
            .map_err(|_| io::ErrorKind::WouldBlock)?;
        let action = engine.run(&input)?;
        let terminal = self.terminal.as_ref().and_then(|goal| {
            goal.blend(snapshot.observation.reference, self.motion.as_deref())
                .map(|blend| (goal, blend))
        });
        *raw = action.map(f64::from);
        for (index, (position, axis)) in positions.iter_mut().zip(self.axes.iter()).enumerate() {
            let target = action[axis.action] * axis.scale + axis.offset;
            if !target.is_finite() {
                return Err(missing());
            }
            let target = f64::from(target);
            if self.reject_out_of_bounds_action
                && let Some([low, high]) = axis.bounds
                && !(low..=high).contains(&target)
            {
                return Err(invalid(
                    "policy target exceeded bound joint limits without clamping",
                ));
            }
            *position = axis
                .bounds
                .map_or(target, |[low, high]| target.clamp(low, high));
            if let Some((goal, blend)) = terminal {
                let sample = snapshot
                    .observation
                    .feedback
                    .sample(index)
                    .ok_or_else(missing)?;
                let (home, [low, high]) = goal.axes[index];
                let corrected = home + goal.compensation * (home - sample.position_rad);
                let adjusted = (1.0 - blend) * *position + blend * corrected;
                if sample.joint != axis.body || !adjusted.is_finite() {
                    return Err(missing());
                }
                *position = adjusted.clamp(low, high);
            }
            if let Some((receiver, action)) = &receiver
                && let MotionStage::ReceiverBlend { weight } = snapshot.stage
            {
                let incoming = &receiver.config.axes[index];
                let [low, high] = incoming.bounds.ok_or_else(missing)?;
                let start = (*position).clamp(low, high);
                let goal = shared_target(axis, incoming, action, self.reject_out_of_bounds_action)?;
                *position = start + weight * (goal - start);
            }
            if self.reset == ActionHistoryReset::EntryPosition {
                raw[axis.action] = (*position - f64::from(axis.offset)) / f64::from(axis.scale);
            }
        }
        Ok(())
    }
}

struct EntryHistory {
    action: [f64; ACTIONS],
    velocity: [f64; ACTIONS],
}

#[derive(Clone, Copy, Default)]
struct ImuMedian3 {
    history: Option<([f64; POSITION], [f64; POSITION])>,
}

impl ImuMedian3 {
    fn apply(&mut self, sample: [f64; POSITION]) -> [f64; POSITION] {
        if !sample.iter().all(|v| v.is_finite()) {
            return sample;
        }
        let (prev2, prev1) = self.history.unwrap_or((sample, sample));
        let filtered = std::array::from_fn(|i| median3(prev2[i], prev1[i], sample[i]));
        self.history = Some((prev1, sample));
        filtered
    }
}

fn median3(a: f64, b: f64, c: f64) -> f64 {
    a.max(b).min(a.min(b).max(c))
}

struct History {
    entry: Option<EntryHistory>,
    entry_gate: Option<Arc<QualifiedEntryGate>>,
    axes: Arc<[Axis; ACTIONS]>,
    motion: Option<Arc<transition::Motion>>,
    reset: ActionHistoryReset,
    previous: Option<(u64, [f64; ACTIONS], [f64; POSITION])>,
    delay_actor_body_one_tick: bool,
    delay_joint_velocity_one_tick: bool,
    imu_filter: Option<ImuMedian3>,
    home_ramp: Option<HomeRampState>,
    completion: Option<Arc<completion::Completion>>,
    completion_state: completion::CompletionState,
    orientation: Option<(Arc<QualifiedEntryGate>, f64)>,
}

fn snapshot_words(home_ramp: bool, completion: Option<&completion::Completion>) -> usize {
    let ramp_words = if home_ramp { HOME_RAMP_WORDS } else { 0 };
    OBSERVATIONS + ramp_words + completion.map_or(0, completion::Completion::words)
}

fn shared_target(
    source: &Axis,
    incoming: &Axis,
    action: &[f32; ACTIONS],
    reject_out_of_bounds: bool,
) -> io::Result<f64> {
    let [low, high] = source.bounds.ok_or_else(missing)?;
    let [incoming_low, incoming_high] = incoming.bounds.ok_or_else(missing)?;
    let target = f64::from(action[incoming.action] * incoming.scale + incoming.offset);
    if !target.is_finite() {
        return Err(missing());
    }
    let effective_low = low.max(incoming_low);
    let effective_high = high.min(incoming_high);
    if reject_out_of_bounds && !(effective_low..=effective_high).contains(&target) {
        return Err(invalid(
            "policy target exceeded bound joint limits without clamping",
        ));
    }
    Ok(target.clamp(effective_low, effective_high))
}

impl PolicyState for History {
    fn advance(
        &mut self,
        observation: PolicyObservation<'_>,
        snapshot: &mut [f64],
    ) -> io::Result<MotionStage> {
        if snapshot.len() != snapshot_words(self.home_ramp.is_some(), self.completion.as_deref()) {
            return Err(missing());
        }
        let (snapshot, extra) = snapshot.split_at_mut(OBSERVATIONS);
        let (ramp_snapshot, completion_snapshot) =
            extra.split_at_mut(if self.home_ramp.is_some() {
                HOME_RAMP_WORDS
            } else {
                0
            });
        let body = observation.body.ok_or_else(missing)?;
        let first = observation.sequence == 0;
        let mut matched_pose = 0usize;
        let command = match (&self.motion, observation.reference) {
            (
                None,
                PolicyReference::Walk(velocity) | PolicyReference::WalkPlan { velocity, .. },
            ) => [
                velocity.forward_m_per_s,
                velocity.lateral_m_per_s,
                velocity.yaw_rad_per_s,
            ],
            (Some(motion), PolicyReference::Transition { elapsed }) => {
                let command = motion.command(elapsed);
                if first {
                    let gate = self.entry_gate.as_deref().ok_or_else(missing)?;
                    let report = gate.qualify(&self.axes, observation.feedback, body, None)?;
                    if !report.entry_ready() {
                        return Err(invalid(
                            "transition entry pose or orientation is outside the qualified window",
                        ));
                    }
                    matched_pose = report.nearest_pose;
                } else {
                    if !motion.angular_speed_within_tracking_limit(body) {
                        return Err(invalid(
                            "transition body angular velocity exceeded tracking limit",
                        ));
                    }
                    if !self.completion_state.receiver_active()
                        && !motion.qualifies_tracking(body, command[1])
                    {
                        return Err(invalid(
                            "transition body feedback is outside the qualified window",
                        ));
                    }
                }
                command.map(f64::from)
            }
            _ => return Err(missing()),
        };
        if observation.feedback.joint_count() != ACTIONS {
            return Err(missing());
        }
        let mut actor_body = [0.0; POSITION];
        actor_body[..3].copy_from_slice(&body.angular_velocity_rad_per_s);
        actor_body[3..].copy_from_slice(&body.projected_gravity);
        if let Some(filter) = &mut self.imu_filter {
            actor_body = filter.apply(actor_body);
        }
        let mut velocities = [0.0; ACTIONS];
        let powered_entry = self.entry.take();
        let mut entry_action = powered_entry
            .as_ref()
            .map_or([0.0; ACTIONS], |entry| entry.action);
        let reset_targets = if first
            && self.reset == ActionHistoryReset::EntryPosition
            && powered_entry.is_none()
            && self.completion.is_some()
        {
            self.entry_gate
                .as_deref()
                .and_then(|gate| gate.reset_targets(matched_pose))
        } else {
            None
        };
        let mut initial = [0.0; ACTIONS];
        for (index, axis) in self.axes.iter().enumerate() {
            let sample = observation.feedback.sample(index).ok_or_else(missing)?;
            snapshot[POSITION + axis.position] = sample.position_rad - f64::from(axis.home);
            velocities[axis.velocity] = sample.velocity_rad_per_s.ok_or_else(missing)?;
            if first && self.home_ramp.is_some() {
                initial[index] = sample.position_rad;
            }
            if first && self.reset == ActionHistoryReset::EntryPosition && powered_entry.is_none() {
                let entry_target = reset_targets.map_or(sample.position_rad, |t| t[index]);
                entry_action[axis.action] =
                    (entry_target - f64::from(axis.offset)) / f64::from(axis.scale);
            }
        }
        let previous = self
            .previous
            .replace((observation.sequence, velocities, actor_body));
        let (velocity, previous_body) = match previous {
            None if first => (
                powered_entry.map_or(velocities, |entry| entry.velocity),
                actor_body,
            ),
            Some((prior, velocity, previous_body))
                if prior.checked_add(1) == Some(observation.sequence) =>
            {
                (velocity, previous_body)
            }
            _ => return Err(missing()),
        };
        snapshot[..POSITION].copy_from_slice(if self.delay_actor_body_one_tick {
            &previous_body
        } else {
            &actor_body
        });
        snapshot[VELOCITY..HISTORY].copy_from_slice(if self.delay_joint_velocity_one_tick {
            &velocity
        } else {
            &velocities
        });
        let action = match observation.previous_action {
            Some(action) => action.try_into().map_err(|_| missing())?,
            None if self.reset == ActionHistoryReset::ZeroAction || first => &entry_action,
            None => return Err(missing()),
        };
        snapshot[HISTORY..COMMAND].copy_from_slice(action);
        snapshot[COMMAND..].copy_from_slice(&command);
        if let (Some(completion), Some(motion), PolicyReference::Transition { elapsed }) =
            (&self.completion, &self.motion, observation.reference)
        {
            return self.completion_state.advance(
                completion,
                motion,
                completion::TransitionFrame {
                    elapsed,
                    observation,
                    axes: &self.axes,
                    velocities: &velocities,
                    previous_velocities: &velocity,
                    actor_body: &actor_body,
                    previous_body: &previous_body,
                },
                completion_snapshot,
            );
        }
        let mut stage = MotionStage::Actor;
        if let Some(ramp) = &mut self.home_ramp {
            if first {
                let already_near = self
                    .axes
                    .iter()
                    .zip(initial.iter())
                    .all(|(axis, position)| {
                        (f64::from(axis.home) - position).abs() <= ramp.settings.bypass_error_rad
                    });
                ramp.from = Some((if already_near { 0 } else { ramp.settings.ticks }, initial));
            }
            let (ticks, start) = ramp.from.as_ref().ok_or_else(missing)?;
            let sequence = observation.sequence;
            if *ticks != 0 && sequence <= *ticks {
                let progress = sequence as f64 / *ticks as f64;
                stage = MotionStage::HomeRamp {
                    weight: progress * progress * (3.0 - 2.0 * progress),
                };
                ramp_snapshot.copy_from_slice(start);
            }
        }
        if let Some((entry, minimum_alignment)) = &self.orientation {
            let minimum = if matches!(stage, MotionStage::HomeRamp { .. }) {
                entry.gravity_error_rad().cos()
            } else {
                *minimum_alignment
            };
            if !gravity_aligned(body.projected_gravity, entry.primary_gravity(), minimum) {
                return Err(invalid(
                    "Velocity policy orientation guard stopped the action",
                ));
            }
        }
        Ok(stage)
    }
}

pub(crate) fn gravity_aligned(actual: [f64; 3], target: [f64; 3], min_cos: f64) -> bool {
    let norm = squared_norm(actual).sqrt();
    let dot = actual
        .into_iter()
        .zip(target)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    norm.is_finite() && norm > 0.0 && dot.is_finite() && dot >= norm * min_cos
}

fn squared_norm(vector: [f64; 3]) -> f64 {
    vector.into_iter().map(|value| value * value).sum()
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn missing() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

#[cfg(test)]
mod tests {
    use super::{ACTIONS, Axis, JointGoalRange, PolicyReference, TerminalGoal};
    use onboard_robot_control_sdk::BodyVelocity;

    #[test]
    fn terminal_blend_uses_the_admitted_zero_suffix() {
        let goal = TerminalGoal {
            slots: 4,
            compensation: 0.0,
            axes: [(0.0, [0.0; 2]); ACTIONS],
        };
        let velocity = BodyVelocity {
            forward_m_per_s: 0.0,
            lateral_m_per_s: 0.0,
            yaw_rad_per_s: 0.0,
        };
        let plan = |remaining_slots, terminal_zero_slots| PolicyReference::WalkPlan {
            velocity,
            remaining_slots,
            terminal_zero_slots,
        };
        for reference in [
            PolicyReference::Walk(velocity),
            plan(11, 6),
            plan(5, 6),
            plan(3, 3),
            plan(4, 0),
            plan(0, 6),
        ] {
            assert_eq!(goal.blend(reference, None), None);
        }
        assert_eq!(goal.blend(plan(4, 6), None), Some(0.15625));
        assert_eq!(goal.blend(plan(1, 6), None), Some(1.0));
    }

    fn axis(bounds: Option<[f64; 2]>) -> Axis {
        Axis {
            body: String::from("ankle"),
            position: 0,
            velocity: 0,
            action: 0,
            home: 0.0,
            offset: 0.0,
            scale: 1.0,
            bounds,
            handoff_target: None,
        }
    }

    #[test]
    fn goal_range_intersects_model_limits() {
        let mut axis = axis(Some([-0.1, 0.3]));
        axis.bind_goal_range(&JointGoalRange {
            body_joint: "ankle",
            limits_rad: [-0.2, 0.2],
        })
        .unwrap();
        assert_eq!(axis.bounds, Some([-0.1, 0.2]));
    }

    #[test]
    fn single_calibrated_goal_is_valid() {
        let mut axis = axis(Some([-0.1, 0.3]));
        axis.bind_goal_range(&JointGoalRange {
            body_joint: "ankle",
            limits_rad: [0.2, 0.2],
        })
        .unwrap();
        assert_eq!(axis.bounds, Some([0.2, 0.2]));
    }

    #[test]
    fn invalid_goal_ranges_leave_axis_unqualified() {
        let mut axis = axis(Some([0.1, 0.2]));
        for (body_joint, limits_rad) in [
            ("other", [-0.2, 0.2]),
            ("ankle", [0.2, -0.2]),
            ("ankle", [f64::NEG_INFINITY, 0.2]),
            ("ankle", [-0.2, 0.05]),
        ] {
            assert!(
                axis.bind_goal_range(&JointGoalRange {
                    body_joint,
                    limits_rad,
                })
                .is_err()
            );
            assert_eq!(axis.bounds, Some([0.1, 0.2]));
        }
    }

    #[test]
    fn joint_velocity_delay_toggle_controls_actor_velocity_slot() {
        use super::{ACTIONS, History, OBSERVATIONS, VELOCITY, completion};
        use onboard_robot_control_sdk::{
            BodyObservation, JointFeedback, PolicyObservation, PolicyState, Sample,
        };
        use std::{sync::Arc, time::Instant};

        struct FixedFeedback {
            pos: f64,
            vel: f64,
            at: Instant,
        }
        impl JointFeedback for FixedFeedback {
            fn joint_count(&self) -> usize {
                ACTIONS
            }
            fn sample(&self, _index: usize) -> Option<Sample<'_>> {
                Some(Sample {
                    joint: "j",
                    position_rad: self.pos,
                    velocity_rad_per_s: Some(self.vel),
                    first_observed: self.at,
                    last_observed: self.at,
                })
            }
        }

        let axes: Arc<[Axis; ACTIONS]> = Arc::new(std::array::from_fn(|i| Axis {
            body: format!("j{i}"),
            position: i,
            velocity: i,
            action: i,
            home: 0.0,
            offset: 0.0,
            scale: 1.0,
            bounds: Some([-1.0, 1.0]),
            handoff_target: None,
        }));
        let now = Instant::now();
        let body = Some(BodyObservation {
            first_observed: now,
            last_observed: now,
            angular_velocity_rad_per_s: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            orientation_wxyz: None,
        });
        let zero_cmd = PolicyReference::Walk(BodyVelocity {
            forward_m_per_s: 0.0,
            lateral_m_per_s: 0.0,
            yaw_rad_per_s: 0.0,
        });
        let run_two_ticks = |delay_vel: bool| -> [f64; OBSERVATIONS] {
            let mut history = History {
                entry: None,
                entry_gate: None,
                axes: Arc::clone(&axes),
                motion: None,
                reset: super::ActionHistoryReset::ZeroAction,
                previous: None,
                delay_actor_body_one_tick: false,
                delay_joint_velocity_one_tick: delay_vel,
                imu_filter: None,
                home_ramp: None,
                completion: None,
                completion_state: completion::CompletionState::default(),
                orientation: None,
            };
            let mut snap = [0.0; OBSERVATIONS];
            let prev_action = [0.0; ACTIONS];
            for (seq, vel) in [(0u64, 0.25f64), (1u64, 1.75f64)] {
                let fb = FixedFeedback {
                    pos: 0.0,
                    vel,
                    at: now,
                };
                let obs = PolicyObservation {
                    sequence: seq,
                    reference: zero_cmd,
                    feedback: &fb,
                    body,
                    adopted: &[],
                    previous_action: Some(&prev_action),
                    previous_targets_rad: &[],
                    cutoff: now,
                    deadline: now,
                };
                history.advance(obs, &mut snap).unwrap();
            }
            snap
        };

        let delayed = run_two_ticks(true);
        assert_eq!(delayed[VELOCITY], 0.25);

        let immediate = run_two_ticks(false);
        assert_eq!(immediate[VELOCITY], 1.75);
    }

    #[test]
    fn imu_median3_seeds_from_first_sample_and_rejects_single_tick_spike() {
        use super::ImuMedian3;

        let mut filter = ImuMedian3::default();
        let first = [0.1, -0.2, 0.3, 0.0, 0.0, -1.0];
        assert_eq!(filter.apply(first), first);

        // Single-tick spike on gyro X and gravity Z is completely rejected by the 3-sample median.
        let spike = [9.9, -0.2, 0.3, 0.0, 0.0, 0.8];
        assert_eq!(filter.apply(spike), first);

        // Next normal sample restores clean state without corrupting gravity normalization.
        let next = [0.2, -0.1, 0.4, 0.05, -0.05, -0.99];
        assert_eq!(filter.apply(next), [0.2, -0.2, 0.3, 0.0, 0.0, -0.99]);
    }

    #[test]
    fn manifest_requires_explicit_observation_delay_flags_and_matches_onnx_metadata() {
        use super::{
            ACTIONS, ActionHistoryReset, Contract, Manifest, OBSERVATIONS, RESET_ZERO_ACTION,
            TERMS, TensorSpec,
        };

        let joints: [String; ACTIONS] = std::array::from_fn(|i| format!("j{i}"));
        let base = Manifest {
            contract: Contract::Velocity.name().into(),
            model_version: "quadrupedal_walk".into(),
            sha256: "a".repeat(64),
            input: TensorSpec {
                name: "obs".into(),
                dtype: "float32".into(),
                shape: [1, OBSERVATIONS],
            },
            output: TensorSpec {
                name: "actions".into(),
                dtype: "float32".into(),
                shape: [1, ACTIONS],
            },
            observation_terms: TERMS.into(),
            observation_units: Contract::Velocity.units().map(str::to_owned),
            position_joints: joints.clone(),
            velocity_joints: joints.clone(),
            action_joints: joints,
            reset: RESET_ZERO_ACTION.into(),
            delay_actor_body_one_tick: true,
            delay_joint_velocity_one_tick: true,
        };
        let mut raw = serde_json::to_value(&base).unwrap();
        assert!(serde_json::from_value::<Manifest>(raw.clone()).is_ok());

        for field in ["delay_actor_body_one_tick", "delay_joint_velocity_one_tick"] {
            let mut missing = raw.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(serde_json::from_value::<Manifest>(missing).is_err());
        }

        // Absent ONNX delay metadata leaves manifest authoritative; present metadata must match.
        let inspected = Manifest {
            delay_actor_body_one_tick: false,
            delay_joint_velocity_one_tick: false,
            ..base.clone()
        };
        assert!(base.match_model(&inspected, [None, None]).is_ok());
        assert!(
            base.match_model(&inspected, [Some(true), Some(true)])
                .is_ok()
        );
        assert!(base.match_model(&inspected, [Some(false), None]).is_err());
        assert!(base.match_model(&inspected, [None, Some(false)]).is_err());
        raw["delay_joint_velocity_one_tick"] = serde_json::json!(false);
        let loaded: Manifest = serde_json::from_value(raw).unwrap();
        assert!(!loaded.delay_joint_velocity_one_tick);

        // ActionHistoryReset parses both supported strategies and rejects unknown values.
        assert_eq!(
            ActionHistoryReset::parse(RESET_ZERO_ACTION).unwrap(),
            ActionHistoryReset::ZeroAction
        );
        assert_eq!(
            ActionHistoryReset::parse(super::RESET_ENTRY_POSITION).unwrap(),
            ActionHistoryReset::EntryPosition
        );
        assert!(ActionHistoryReset::parse("unknown_reset").is_err());

        // Self-contained zero-command contract validates cleanly and computes gravity from default_root_quat.
        let sc_manifest = Manifest {
            contract: Contract::SelfContainedTransition.name().into(),
            observation_units: Contract::SelfContainedTransition.units().map(str::to_owned),
            reset: super::RESET_ENTRY_POSITION.into(),
            ..base
        };
        assert!(
            sc_manifest
                .validate(Contract::SelfContainedTransition)
                .is_ok()
        );
        assert!(
            sc_manifest
                .validate(Contract::TrajectoryTransition)
                .is_err()
        );

        let meta = super::onnx::Metadata::from_entries(std::collections::BTreeMap::from([(
            "default_root_quat".into(),
            "0.9612616896629333,0.0,0.27563735842704773,0.0".into(),
        )]));
        let grav = super::model_default_gravity(&meta).unwrap().unwrap();
        let expected_pitch = 32.0_f64.to_radians();
        assert!((grav[0] - expected_pitch.sin()).abs() < 1e-6);
        assert!(grav[1].abs() < 1e-6);
        assert!((grav[2] + expected_pitch.cos()).abs() < 1e-6);
    }
}
