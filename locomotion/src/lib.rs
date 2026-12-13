// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Locomotion policies for the versioned Onboard actor observation and action contract.

mod completion;
mod engine;
pub mod multi_input;
mod onnx;
pub mod startup;
mod transition;

pub use crate::completion::SettlingLimits;
use crate::engine::Engine;
pub use crate::transition::{TransitionDirection, TransitionLimits, TransitionSource};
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
const RESET: &str = "zero_action_current_velocity_then_previous";

#[derive(Clone, Copy)]
enum Contract {
    Velocity,
    Transition,
}

impl Contract {
    fn name(self) -> &'static str {
        match self {
            Self::Velocity => CONTRACT,
            Self::Transition => "onboard-transition-78x23-v1",
        }
    }

    fn semantics(self) -> &'static str {
        match self {
            Self::Velocity => "forward_m_per_s,lateral_m_per_s,yaw_rad_per_s",
            Self::Transition => transition::SEMANTICS,
        }
    }

    fn units(self) -> [&'static str; 6] {
        let mut units = UNITS;
        if matches!(self, Self::Transition) {
            units[5] = "unit,rad,m";
        }
        units
    }

    fn reset(self) -> &'static str {
        match self {
            Self::Velocity => RESET,
            Self::Transition => "entry_position_current_velocity_then_previous_target",
        }
    }
}

#[derive(Deserialize, Serialize)]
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
}

#[derive(Deserialize, PartialEq, Serialize)]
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
    entry: Option<f64>,
    bipedal_home: Option<f64>,
    reset_target: Option<f64>,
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
        entry: WalkEntry,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<LocomotionPolicy> {
        let entry = entry.qualified()?;
        let mut walk = self.load_policy(model, manifest, joints, inference_threads, None)?;
        walk.walk_entry = Some(entry);
        Ok(walk)
    }

    /// Verify and warm a posture actor and its bound direction and reference.
    pub fn load_transition(
        &self,
        model: &Path,
        manifest: &Path,
        source: TransitionSource<'_>,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<LocomotionPolicy> {
        self.load_policy(model, manifest, joints, inference_threads, Some(source))
    }

    fn load_policy(
        &self,
        model: &Path,
        manifest: &Path,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
        source: Option<TransitionSource<'_>>,
    ) -> io::Result<LocomotionPolicy> {
        let manifest: Manifest = serde_json::from_slice(&fs::read(manifest)?)?;
        let (policy, _) = prepare(
            model,
            &manifest.model_version,
            Some(&manifest),
            joints,
            inference_threads,
            source,
        )?;
        Ok(policy)
    }

    /// Generate a Walk manifest after qualifying and warming the actual model.
    ///
    /// Pass the calibrated joint mapping in body order. The model author
    /// supplies an explicit version and selects this crate's Walk contract.
    pub fn export_manifest(
        &self,
        model: &Path,
        model_version: &str,
        joints: &[Joint<'_>; ACTIONS],
        inference_threads: NonZeroUsize,
    ) -> io::Result<Vec<u8>> {
        let (_, manifest) = prepare(model, model_version, None, joints, inference_threads, None)?;
        serde_json::to_vec_pretty(&manifest).map_err(Into::into)
    }

    /// Export a manifest using the same qualification as transition startup.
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
            Some(source),
        )?;
        serde_json::to_vec_pretty(&manifest).map_err(Into::into)
    }
}

fn prepare(
    model: &Path,
    model_version: &str,
    expected: Option<&Manifest>,
    joints: &[Joint<'_>; ACTIONS],
    inference_threads: NonZeroUsize,
    source: Option<TransitionSource<'_>>,
) -> io::Result<(LocomotionPolicy, Manifest)> {
    let model = fs::read(model)?;
    let digest = format!("{:x}", Sha256::digest(&model));
    let contract = if source.is_some() {
        Contract::Transition
    } else {
        Contract::Velocity
    };
    if let Some(manifest) = expected {
        if manifest.sha256 != digest {
            return Err(invalid("Walk model SHA-256 differs from its manifest"));
        }
        manifest.validate(contract)?;
    }
    let metadata = onnx::qualify(&model, contract.semantics())?;
    let transition = source
        .map(|source| transition::Material::load(&metadata, source))
        .transpose()?;
    let (engine, axes, manifest) = Engine::load(
        &model,
        model_version,
        digest,
        expected,
        joints,
        inference_threads,
        transition.as_ref(),
    )?;
    let is_transition = transition.is_some();
    Ok((
        LocomotionPolicy {
            digest: manifest.sha256.clone(),
            axes: Arc::new(axes),
            motion: transition.map(|material| Arc::new(material.motion)),
            walk_entry: None,
            terminal: None,
            completion: None,
            delay_actor_body_one_tick: false,
            delay_joint_velocity_one_tick: is_transition,
            imu_median_filter: false,
            reject_out_of_bounds_action: false,
            startup: None,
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
        contract: Contract,
    ) -> io::Result<Self> {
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
        Ok(Self {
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
            reset: contract.reset().into(),
        })
    }

    fn match_model(&self, inspected: &Self) -> io::Result<()> {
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
        Ok(())
    }

    fn validate(&self, contract: Contract) -> io::Result<()> {
        if self.contract != contract.name()
            || self.model_version.trim().is_empty()
            || self.observation_terms != TERMS
            || self.observation_units != contract.units()
            || self.reset != contract.reset()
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
                entry: None,
                bipedal_home: None,
                reset_target: None,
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

/// Initial velocity-mode posture admitted by the assembly. Joint targets come
/// from the selected actor's HOME after its binding has been verified.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WalkEntry {
    pub projected_gravity: [f64; 3],
    pub gravity_error_rad: f64,
    pub joint_error_rad: f64,
    pub angular_speed_rad_per_s: f64,
}

impl WalkEntry {
    fn qualified(mut self) -> io::Result<Self> {
        let norm_squared = squared_norm(self.projected_gravity);
        if !((norm_squared - 1.0).abs() <= f64::EPSILON.sqrt()
            && (0.0..std::f64::consts::PI).contains(&self.gravity_error_rad)
            && self.gravity_error_rad > 0.0
            && self.joint_error_rad.is_finite()
            && self.joint_error_rad > 0.0
            && self.angular_speed_rad_per_s > 0.0
            && self.angular_speed_rad_per_s.powi(2).is_finite())
        {
            return Err(invalid("invalid Walk entry posture window"));
        }
        self.projected_gravity = self
            .projected_gravity
            .map(|axis| axis / norm_squared.sqrt());
        Ok(self)
    }
}

/// The loaded model and its fixed joint projection for one assembled mode.
pub struct LocomotionPolicy {
    digest: String,
    axes: Arc<[Axis; ACTIONS]>,
    motion: Option<Arc<transition::Motion>>,
    walk_entry: Option<WalkEntry>,
    terminal: Option<TerminalGoal>,
    completion: Option<Arc<completion::Completion>>,
    delay_actor_body_one_tick: bool,
    delay_joint_velocity_one_tick: bool,
    imu_median_filter: bool,
    reject_out_of_bounds_action: bool,
    startup: Option<Arc<startup::StartupProfile>>,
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
    /// Delay the actor's body input without delaying protection observations.
    pub fn with_actor_body_delay(mut self, enabled: bool) -> Self {
        self.delay_actor_body_one_tick = enabled;
        self
    }

    /// Control whether joint velocities in the actor observation use 1-tick delay (`true`, legacy sim)
    /// or current-tick measured velocities (`false`, real-hardware quadruped/bipedal policies).
    pub fn with_joint_velocity_delay(mut self, enabled: bool) -> Self {
        self.delay_joint_velocity_one_tick = enabled;
        self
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

    /// Bind a startup/prone/supine admission profile qualified at policy entry.
    pub fn with_startup_profile(mut self, profile: startup::StartupProfile) -> io::Result<Self> {
        if profile.start_rows.is_empty() {
            return Err(invalid(
                "startup profile requires at least one qualified reference row",
            ));
        }
        for row in &profile.start_rows {
            if !row.start_positions_rad.iter().all(|v| v.is_finite())
                || row
                    .reset_joint_targets_rad
                    .is_some_and(|targets| !targets.iter().all(|v| v.is_finite()))
            {
                return Err(invalid("startup reference positions must be finite"));
            }
            let norm = squared_norm(row.reference_gravity).sqrt();
            if !norm.is_finite() || norm <= 1e-6 {
                return Err(invalid(
                    "startup reference gravity must be finite and non-zero",
                ));
            }
        }
        self.startup = Some(Arc::new(profile));
        Ok(self)
    }

    pub fn startup_profile(&self) -> Option<&startup::StartupProfile> {
        self.startup.as_deref()
    }

    pub fn bind_velocity_orientation(&mut self, minimum_alignment: f64) -> io::Result<()> {
        if self.walk_entry.is_none() || !(-1.0..1.0).contains(&minimum_alignment) {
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

    /// Return the calibrated entry commands in the prepared body order.
    /// A transition binds these independently of its measured joint pose.
    pub fn entry_hold_targets(&self) -> io::Result<Vec<f64>> {
        self.axes
            .iter()
            .map(|axis| {
                let target = axis.reset_target.unwrap_or(f64::from(axis.home));
                let [low, high] = axis.bounds.ok_or_else(missing)?;
                if !(low..=high).contains(&target) {
                    return Err(invalid(
                        "Entry holding target is outside the bound joint range",
                    ));
                }
                Ok(target)
            })
            .collect()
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
        if self.completion.is_some() || !compensation.is_finite() || compensation < 0.0 {
            return Err(invalid("invalid terminal compensation or conflicting hold"));
        }
        let slots = self.terminal_slots(period, capacity, duration)?.get();
        let mut axes = [(0.0, [0.0; 2]); ACTIONS];
        for ((destination, source), target) in axes
            .iter_mut()
            .zip(self.axes.iter())
            .zip(receiver.axes.iter())
        {
            let [source_low, source_high] = source.bounds.ok_or_else(missing)?;
            let [target_low, target_high] = target.bounds.ok_or_else(missing)?;
            let low = source_low.max(target_low);
            let high = source_high.min(target_high);
            let home = target.entry.unwrap_or_else(|| f64::from(target.home));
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

    /// Complete the transition once the endpoint has settled.
    pub fn bind_endpoint_hold(&mut self, limits: SettlingLimits) -> io::Result<()> {
        let motion = self
            .motion
            .as_ref()
            .filter(|motion| !motion.is_reverse())
            .ok_or_else(missing)?;
        if self.terminal.is_some() {
            return Err(invalid(
                "Endpoint hold requires a Bipedal to Quadrupedal Transition",
            ));
        }
        let limits = limits.qualify(motion.schedule.period, motion.tail)?;
        self.completion = Some(Arc::new(completion::Completion::EndpointHold(limits)));
        Ok(())
    }

    /// Bind the receiving policy to the original transition activation.
    pub fn bind_receiver_handoff(
        &mut self,
        receiver: &Self,
        duration: Duration,
        settling: SettlingLimits,
        bipedal_joint_error_rad: f64,
    ) -> io::Result<()> {
        let motion = self
            .motion
            .as_ref()
            .filter(|motion| motion.is_reverse())
            .ok_or_else(missing)?;
        let settling = settling.qualify(motion.schedule.period, motion.tail)?;
        if self.terminal.is_some()
            || receiver.home_ramp.is_some()
            || duration.is_zero()
            || !bipedal_joint_error_rad.is_finite()
            || bipedal_joint_error_rad <= 0.0
            || duration.checked_add(settling.readiness_timeout).is_none()
        {
            return Err(invalid(
                "Receiver handoff requires a Quadrupedal to Bipedal Transition and a distinct walking policy",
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
        let entry = receiver.walk_entry.ok_or_else(missing)?;
        self.completion = Some(Arc::new(completion::Completion::ReceiverHandoff(
            completion::ReceivingPolicy {
                config: completion::ReceiverConfig {
                    axes: Arc::clone(&receiver.axes),
                    entry,
                    min_gravity_alignment: receiver
                        .min_home_gravity_alignment
                        .ok_or_else(missing)?,
                    settling,
                    bipedal_joint_error_rad,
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
            && (motion.schedule
                != (TransitionSchedule {
                    period,
                    slots: capacity,
                })
                || duration > motion.tail)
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

    /// Initialize a transition from the physical target and encoder velocities
    /// of the last command actually sent during powered preparation.
    pub fn powered_state(
        &self,
        targets: &[f64],
        velocities: &[f64],
    ) -> io::Result<Box<dyn PolicyState>> {
        if self.motion.is_none() {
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
            axes: Arc::clone(&self.axes),
            motion: self.motion.clone(),
            previous: None,
            delay_actor_body_one_tick: self.delay_actor_body_one_tick,
            delay_joint_velocity_one_tick: self.delay_joint_velocity_one_tick,
            imu_filter: self.imu_median_filter.then(ImuMedian3::default),
            completion: self.completion.clone(),
            completion_state: completion::CompletionState::default(),
            orientation: self.walk_entry.zip(self.min_home_gravity_alignment),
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
        self.motion.as_ref().map(|motion| motion.schedule)
    }

    fn support_tail_slots(&self) -> Option<std::num::NonZeroU32> {
        if self.completion.is_some() {
            let motion = self.motion.as_ref()?;
            return NonZeroU32::new(
                u32::try_from(motion.tail.as_nanos() / motion.schedule.period.as_nanos()).ok()?,
            );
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
        let tolerance_rad = if let Some(motion) = &self.motion {
            motion.entry_joint_error_rad
        } else {
            self.walk_entry?.joint_error_rad
        };
        self.axes
            .iter()
            .map(|axis| {
                let bounds = axis.bounds?;
                let hold_target_rad = axis.reset_target.unwrap_or(f64::from(axis.home));
                if !hold_target_rad.is_finite()
                    || !(bounds[0]..=bounds[1]).contains(&hold_target_rad)
                {
                    return None;
                }
                Some(onboard_robot_control_sdk::PoweredEntryAxis {
                    joint: axis.body.clone(),
                    position_rad: axis.entry.unwrap_or(f64::from(axis.home)),
                    hold_target_rad,
                    limits_rad: bounds,
                    tolerance_rad,
                })
            })
            .collect()
    }

    fn qualify_entry(&self, feedback: &dyn JointFeedback, body: BodyObservation) -> io::Result<()> {
        if let Some(profile) = self.startup.as_deref() {
            if feedback.joint_count() != ACTIONS {
                return Err(missing());
            }
            let mut measured = [0.0; ACTIONS];
            let mut limits = [[0.0; 2]; ACTIONS];
            for (index, axis) in self.axes.iter().enumerate() {
                let sample = feedback.sample(index).ok_or_else(missing)?;
                if sample.joint != axis.body {
                    return Err(invalid(
                        "startup entry joints differ from the bound joint layout",
                    ));
                }
                measured[index] = sample.position_rad;
                limits[index] = axis.bounds.ok_or_else(missing)?;
            }
            let report = startup::evaluate_startup_entry(
                profile,
                &measured,
                None,
                body.projected_gravity,
                &limits,
            )?;
            if !report.entry_ready() {
                return Err(invalid(
                    "startup entry pose or orientation is outside the qualified window",
                ));
            }
            return Ok(());
        }
        if let Some(motion) = &self.motion {
            return qualify_transition_entry(motion, &self.axes, feedback, body);
        }
        let entry = self.walk_entry.ok_or_else(missing)?;
        let gravity = body.projected_gravity;
        let length = squared_norm(gravity).sqrt();
        let alignment = gravity
            .into_iter()
            .zip(entry.projected_gravity)
            .map(|(actual, target)| actual * target)
            .sum::<f64>();
        let angular_speed_squared = squared_norm(body.angular_velocity_rad_per_s);
        if !length.is_finite()
            || length == 0.0
            || alignment < length * entry.gravity_error_rad.cos()
            || !angular_speed_squared.is_finite()
            || angular_speed_squared > entry.angular_speed_rad_per_s.powi(2)
        {
            return Err(invalid(
                "Walk body feedback is outside the qualified entry window",
            ));
        }
        qualify_entry_joints(&self.axes, feedback, entry.joint_error_rad, |axis| {
            Ok(f64::from(axis.home))
        })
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
            if self.motion.is_some() {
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
    axes: Arc<[Axis; ACTIONS]>,
    motion: Option<Arc<transition::Motion>>,
    previous: Option<(u64, [f64; ACTIONS], [f64; POSITION])>,
    delay_actor_body_one_tick: bool,
    delay_joint_velocity_one_tick: bool,
    imu_filter: Option<ImuMedian3>,
    home_ramp: Option<HomeRampState>,
    completion: Option<Arc<completion::Completion>>,
    completion_state: completion::CompletionState,
    orientation: Option<(WalkEntry, f64)>,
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
                    qualify_transition_entry(motion, &self.axes, observation.feedback, body)?;
                } else {
                    if !motion.angular_speed_within_tracking_limit(body) {
                        return Err(invalid(
                            "transition body angular velocity exceeded tracking limit",
                        ));
                    }
                    if !self.completion_state.receiver_active()
                        && !motion.qualifies(body, command[1], elapsed)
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
        let mut initial = [0.0; ACTIONS];
        for (index, axis) in self.axes.iter().enumerate() {
            let sample = observation.feedback.sample(index).ok_or_else(missing)?;
            snapshot[POSITION + axis.position] = sample.position_rad - f64::from(axis.home);
            velocities[axis.velocity] = sample.velocity_rad_per_s.ok_or_else(missing)?;
            if first && self.home_ramp.is_some() {
                initial[index] = sample.position_rad;
            }
            if first && self.motion.is_some() && powered_entry.is_none() {
                let entry_target = if self.completion.is_some() {
                    axis.reset_target.ok_or_else(missing)?
                } else {
                    sample.position_rad
                };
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
            None if self.motion.is_none() || first => &entry_action,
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
        if let Some((entry, minimum_alignment)) = self.orientation {
            let minimum = if matches!(stage, MotionStage::HomeRamp { .. }) {
                entry.gravity_error_rad.cos()
            } else {
                minimum_alignment
            };
            if !gravity_aligned(body.projected_gravity, entry.projected_gravity, minimum) {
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

fn qualify_transition_entry(
    motion: &transition::Motion,
    axes: &[Axis; ACTIONS],
    feedback: &dyn JointFeedback,
    body: BodyObservation,
) -> io::Result<()> {
    if !motion.qualifies(body, motion.command(Duration::ZERO)[1], Duration::ZERO) {
        return Err(invalid(
            "transition body feedback is outside the qualified entry window",
        ));
    }
    qualify_entry_joints(axes, feedback, motion.entry_joint_error_rad, |axis| {
        axis.entry.ok_or_else(missing)
    })
}

fn qualify_entry_joints(
    axes: &[Axis; ACTIONS],
    feedback: &dyn JointFeedback,
    tolerance: f64,
    target: impl Fn(&Axis) -> io::Result<f64>,
) -> io::Result<()> {
    if feedback.joint_count() != ACTIONS {
        return Err(missing());
    }
    for (index, axis) in axes.iter().enumerate() {
        let sample = feedback.sample(index).ok_or_else(missing)?;
        let error = (sample.position_rad - target(axis)?).abs();
        if sample.joint != axis.body || !error.is_finite() || error > tolerance {
            return Err(invalid(
                "motion entry joints differ from the bound initial posture",
            ));
        }
    }
    Ok(())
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
            entry: None,
            bipedal_home: None,
            reset_target: None,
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
            entry: None,
            bipedal_home: None,
            reset_target: None,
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
                axes: Arc::clone(&axes),
                motion: None,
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
}
