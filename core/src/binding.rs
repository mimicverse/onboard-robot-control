// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    BodyStopConfirmation,
    body::{BodyFeedback, TransitionInput, WalkInput},
};
use onboard_hardware_sdk::joint;
use onboard_robot_control_sdk::{
    ControlPolicy, ExecutionBinding, JointPosition, PolicyState, TransitionSchedule,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, io,
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

pub struct TrackingMode<Policy = PolicyMode> {
    pub policy: Policy,
    /// Maximum position batches accepted within this bounded activation.
    pub slots: std::num::NonZeroU32,
    pub period: Duration,
    /// Maximum wait for the first reference after granting the activation.
    pub startup_timeout: Duration,
    pub cycle_budget: Duration,
}

impl TrackingMode {
    pub(super) fn transition_schedule(&self) -> Option<TransitionSchedule> {
        self.policy
            .evaluator
            .transition_schedule()
            .filter(|schedule| schedule.period == self.period && schedule.slots <= self.slots)
    }
}

pub struct PolicyMode {
    pub input: ReferenceInput,
    pub evaluator: Arc<dyn ControlPolicy>,
    pub new_state: Option<Box<dyn Fn() -> Box<dyn PolicyState> + Send + Sync>>,
    pub snapshot_words: usize,
    /// Number of raw policy values carried for each adopted step.
    pub action_words: usize,
    pub horizon: NonZeroUsize,
    pub workers: NonZeroUsize,
    /// Room for the device submission and confirmation after candidate selection.
    pub submission_budget: Duration,
    pub prefix_evidence: PrefixEvidence,
    pub missing: MissingCandidate,
}

/// Reference shape and admission limits for an assembled policy.
pub enum ReferenceInput {
    Positions,
    Playback(BTreeMap<String, PlaybackJoint>),
    Walk(WalkInput),
    Transition(TransitionInput),
}

/// Reference family used to qualify a mode before preparing its evaluator.
#[derive(Clone, Copy)]
pub enum ReferenceKind {
    Positions,
    Playback,
    Walk,
    Transition,
}

impl PolicyMode {
    fn reference_kind(&self) -> ReferenceKind {
        match &self.input {
            ReferenceInput::Positions => ReferenceKind::Positions,
            ReferenceInput::Playback(_) => ReferenceKind::Playback,
            ReferenceInput::Walk(_) => ReferenceKind::Walk,
            ReferenceInput::Transition(_) => ReferenceKind::Transition,
        }
    }
}

/// Assembly bounds for one joint in a timed playback activation.
#[derive(Clone, Copy)]
pub struct PlaybackJoint {
    pub max_velocity_rad_per_s: f64,
    pub max_tracking_error_rad: f64,
}

/// Assembly qualification for candidates that depend on a previous prefix.
pub enum PrefixEvidence {
    /// The mode requires only command adoption for `PreviousAdoption`.
    Adoption,
    /// Every named joint must stay in its window through the adoption deadline.
    JointPositions {
        /// Maximum qualified evidence lifetime from the first observation.
        valid_for: Duration,
        joints: BTreeMap<String, JointPositionCondition>,
    },
}

#[derive(Clone, Copy)]
pub struct JointPositionCondition {
    pub range_rad: [f64; 2],
    /// Qualified bound on deviation per second from the reported position,
    /// including motion under any still possible prior command. The batch
    /// must contain joint velocity consistent with this bound.
    pub max_motion_rad_per_s: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MissingCandidate {
    Protect,
    /// Assembly qualified the observed joint positions as a hold for every
    /// possible prefix in this mode. Loss of qualified feedback still protects.
    HoldObserved,
}

/// Resources a mode can bind to its exclusive device generation.
pub enum ModeScope<Policy = PolicyMode> {
    Body(BodyMode<Policy>),
    Gimbal(GimbalMode),
}

pub struct BodyMode<Policy = PolicyMode> {
    pub scope: BodyScope,
    pub tracking: Option<Box<TrackingMode<Policy>>>,
    pub synchronized_feedback: bool,
}

pub enum BodyScope {
    Body,
    Joint,
    /// The exact joint set approved for this mode.
    Joints(Vec<String>),
    Teaching {
        period: Duration,
        read_budget: Duration,
    },
}

#[derive(Clone)]
pub(super) struct JointScope(Option<Arc<[u8]>>);

impl JointScope {
    pub(super) const BODY: Self = Self(None);

    pub(super) fn ids(&self) -> Option<&[u8]> {
        self.0.as_deref()
    }

    pub(super) fn covers(&self, id: u8) -> bool {
        self.ids().is_none_or(|ids| ids.contains(&id))
    }

    pub(super) fn len(&self, body_size: usize) -> usize {
        self.ids().map_or(body_size, <[u8]>::len)
    }
}

/// Boundary and board-local budgets for one independent gimbal binding.
pub struct GimbalMode {
    pub yaw_deg: [f32; 2],
    pub pitch_deg: [f32; 2],
    pub body_joints: Option<GimbalBodyMode>,
    pub service_period: Duration,
    pub status_budget: Duration,
    pub command_budget: Duration,
}

pub struct GimbalBodyMode {
    pub roll_deg: [f32; 2],
    pub max_report_age: Duration,
}

impl GimbalMode {
    fn configured(&self) -> bool {
        [self.yaw_deg, self.pitch_deg]
            .into_iter()
            .chain(self.body_joints.iter().map(|body| body.roll_deg))
            .all(|[low, high]| low.is_finite() && high.is_finite() && low <= high)
            && self
                .body_joints
                .as_ref()
                .is_none_or(|body| !body.max_report_age.is_zero())
            && !self.service_period.is_zero()
            && !self.status_budget.is_zero()
            && self.status_budget <= self.service_period
            && !self.command_budget.is_zero()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FeedbackRequirement {
    Active,
    TorqueOff,
    PoweredStopped,
    Stopped,
    Settling,
    /// Also wait for passive motion to return to the bound range after a simulation fence.
    RecoveringSimulationStop,
}

impl FeedbackRequirement {
    fn settling(self) -> bool {
        matches!(self, Self::Settling | Self::RecoveringSimulationStop)
    }

    fn invalid_feedback(self, reason: &str, stop_evidence: fmt::Arguments<'_>) -> io::Error {
        if self.settling() {
            io::Error::new(io::ErrorKind::InvalidInput, stop_evidence.to_string())
        } else {
            invalid(reason)
        }
    }
}

pub struct Mode<Policy = PolicyMode> {
    pub name: String,
    pub priority: u32,
    /// Lower-priority modes that this mode may preempt through stopped handoff.
    pub preempts: BTreeSet<String>,
    pub scope: ModeScope<Policy>,
}

impl Mode {
    pub(super) fn tracking(&self) -> Option<&TrackingMode> {
        match &self.scope {
            ModeScope::Body(mode) => mode.tracking.as_deref(),
            ModeScope::Gimbal(_) => None,
        }
    }

    pub(super) fn teaching(&self) -> Option<(Duration, Duration)> {
        if let ModeScope::Body(BodyMode {
            scope:
                BodyScope::Teaching {
                    period,
                    read_budget,
                },
            ..
        }) = &self.scope
        {
            Some((*period, *read_budget))
        } else {
            None
        }
    }

    pub(super) fn body_mode(&self) -> &BodyMode {
        let ModeScope::Body(mode) = &self.scope else {
            unreachable!("validated Body mode")
        };
        mode
    }

    /// Qualify the policy's joint order against an assembled or physical layout.
    pub fn validate_policy_layout<'a>(
        &self,
        layout: impl IntoIterator<Item = &'a str>,
    ) -> io::Result<()> {
        if let ModeScope::Body(mode) = &self.scope
            && let Some(tracking) = &mode.tracking
        {
            let policy = &tracking.policy;
            let mut joints = Vec::new();
            for name in layout {
                if !matches!(&mode.scope, BodyScope::Joints(resources)
                    if !resources.iter().any(|joint| joint == name))
                {
                    joints.push(name);
                }
            }
            policy.evaluator.validate_layout(
                &joints,
                policy.snapshot_words,
                policy.action_words,
            )?;
        }
        Ok(())
    }

    pub(super) fn body(&self) -> Option<(&Arc<BodyFeedback>, Duration, Duration)> {
        match &self.tracking()?.policy.input {
            ReferenceInput::Walk(input) => Some((
                &input.body,
                input.max_observation_age,
                input.max_observation_span,
            )),
            ReferenceInput::Transition(input) => Some((
                &input.body,
                input.max_observation_age,
                input.max_observation_span,
            )),
            _ => None,
        }
    }
}

/// The machine binds each Unix principal to its operating role and source generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SourceRole {
    Independent,
    SkillRuntime,
}

pub struct Source {
    pub identity: String,
    pub generation: u64,
    pub role: SourceRole,
    pub modes: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrincipalKey {
    pub uid: u32,
    pub role: SourceRole,
    pub generation: u64,
}

pub struct SessionSource {
    pub identity: String,
    pub(crate) principal: PrincipalKey,
    pub modes: BTreeSet<String>,
    pub until: Option<u64>,
    pub historical: bool,
    pub(super) skill: bool,
}

#[derive(Clone, Copy)]
pub struct JointRange {
    pub device_id: u8,
    pub min_rad: f64,
    pub max_rad: f64,
}

impl JointRange {
    /// Inclusive measured-feedback bounds widened by a non-negative compliance margin.
    /// Commanded targets always remain strictly bounded by `[self.min_rad, self.max_rad]`.
    pub fn feedback_bounds(self, margin_rad: f64) -> (f64, f64) {
        (self.min_rad - margin_rad, self.max_rad + margin_rad)
    }

    /// Return whether a measured joint position lies within the allowed feedback bounds.
    pub fn contains_feedback(self, position_rad: f64, margin_rad: f64) -> bool {
        let (min_rad, max_rad) = self.feedback_bounds(margin_rad);
        (min_rad..=max_rad).contains(&position_rad)
    }

    /// Format the commanded range and optional compliance margin for diagnostic messages.
    pub fn describe_feedback_bounds(self, margin_rad: f64) -> String {
        if margin_rad > 0.0 {
            format!(
                "[{}, {}] rad (+/- {margin_rad} rad feedback margin)",
                self.min_rad, self.max_rad
            )
        } else {
            format!("[{}, {}] rad", self.min_rad, self.max_rad)
        }
    }
}

/// Fixed hardware identity and admitted range in the provider's assembly order.
pub(super) struct BoundJoint {
    pub device: joint::Joint,
    pub range: JointRange,
}

/// Deployment facts shared by cold qualification and the active binding.
pub struct RunConfig<Policy = PolicyMode> {
    /// Assembly identity for the qualified configuration, including calibration and scope.
    pub identity: String,
    pub device: DeviceBinding,
    pub sources: BTreeMap<(u32, SourceRole), Source>,
    pub modes: Vec<Mode<Policy>>,
    /// Maximum concurrent observation connections for this binding. Zero disables observation.
    pub observation_readers: usize,
    pub max_grant: Duration,
    pub protection_budget: Duration,
}

/// Prepared configuration and per-grant limits for one independently writable device.
pub struct RunBinding {
    pub config: RunConfig,
    pub valid_for: Duration,
    pub reclaim_after: Duration,
}

pub enum DeviceBinding {
    Body(BodyBinding),
    Gimbal { resource: String },
}

pub struct BodyBinding {
    /// The assembly qualifies sampled end-pose support on the shared writer.
    pub locomotion_session: bool,
    pub joints: BTreeMap<String, JointRange>,
    pub max_feedback_age: Duration,
    pub max_sample_span: Duration,
    pub adoption_margin: Duration,
    pub stopped_velocity_rad_per_s: f64,
    /// Non-negative compliance margin beyond commanded joint limits accepted in measured feedback.
    /// Commanded targets always remain strictly within each joint's `[min_rad, max_rad]`.
    pub feedback_limit_margin_rad: f64,
    /// Optional active-motion speed trip threshold (rad/s) enforced on live feedback.
    pub max_active_velocity_rad_per_s: Option<f64>,
    /// Optional per-cycle position tracking-error trip threshold (rad) enforced before submission.
    pub max_tracking_error_rad: Option<f64>,
    pub stop_confirmation: BodyStopConfirmation,
}

pub(crate) fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

const INVALID_BINDING: &str = "incomplete or invalid run binding, permission or timing evidence";

impl<Policy> RunConfig<Policy> {
    pub(super) fn skill_principal(&self, uid: u32) -> io::Result<&Source> {
        self.sources
            .get(&(uid, SourceRole::SkillRuntime))
            .filter(|source| source.role == SourceRole::SkillRuntime)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "UID is not configured for the Skill Runtime role",
                )
            })
    }

    /// Check a current Skill dispatch selection against a validated configuration.
    /// The managed host supplies the service UID before starting either service.
    pub fn validate_skill_dispatch(
        &self,
        uid: u32,
        binding: &str,
        mode: &str,
        resources: &[String],
    ) -> io::Result<()> {
        let principal = self.skill_principal(uid)?;
        self.authorized_scope(&principal.modes, binding, mode, resources)
            .map(|_| ())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "Skill dispatch binding, mode or resources exceed permission",
                )
            })
    }

    pub(super) fn authorized_scope(
        &self,
        modes: &BTreeSet<String>,
        binding: &str,
        mode: &str,
        resources: &[String],
    ) -> Option<(usize, JointScope)> {
        if !modes.contains(mode) {
            return None;
        }
        self.scope_mode(binding, mode, resources)
    }

    pub(super) fn body(&self) -> &BodyBinding {
        let DeviceBinding::Body(binding) = &self.device else {
            unreachable!("validated Body binding")
        };
        binding
    }

    pub(super) fn scope_mode(
        &self,
        binding: &str,
        mode: &str,
        resources: &[String],
    ) -> Option<(usize, JointScope)> {
        if binding != self.identity {
            return None;
        }
        let index = self
            .modes
            .iter()
            .position(|candidate| candidate.name == mode)?;
        if let ModeScope::Gimbal(_) = &self.modes[index].scope {
            let DeviceBinding::Gimbal { resource } = &self.device else {
                unreachable!("validated gimbal binding")
            };
            return (resources == [resource.as_str()]).then_some((index, JointScope::BODY));
        }
        let joints = &self.body().joints;
        let ModeScope::Body(mode) = &self.modes[index].scope else {
            unreachable!("validated Body mode")
        };
        let approved = match &mode.scope {
            BodyScope::Joint => {
                let [resource] = resources else { return None };
                let id = joints.get(resource)?.device_id;
                return Some((index, JointScope(Some(Arc::from([id])))));
            }
            BodyScope::Joints(approved) => Some(approved),
            BodyScope::Body | BodyScope::Teaching { .. } => None,
        };
        if resources.len() != approved.map_or(joints.len(), Vec::len) {
            return None;
        }
        let mut seen = [false; u8::MAX as usize + 1];
        for resource in resources {
            let id = joints.get(resource)?.device_id;
            if approved.is_some_and(|names| !names.contains(resource))
                || std::mem::replace(&mut seen[id as usize], true)
            {
                return None;
            }
        }
        let ids = approved.map(|names| names.iter().map(|name| joints[name].device_id).collect());
        Some((index, JointScope(ids)))
    }

    /// Qualify typed device, mode and principal facts without preparing a policy or opening I/O.
    pub fn validate(&self, reference_kind: impl Fn(&Policy) -> ReferenceKind) -> io::Result<()> {
        let priorities: BTreeMap<_, _> = self
            .modes
            .iter()
            .map(|mode| (mode.name.as_str(), mode.priority))
            .collect();
        let sources: BTreeSet<_> = self.sources.values().map(|s| &s.identity).collect();
        if self.identity.trim().is_empty()
            || match &self.device {
                DeviceBinding::Body(body) => !body.configured(),
                DeviceBinding::Gimbal { resource } => resource.trim().is_empty(),
            }
            || self.sources.is_empty()
            || sources.len() != self.sources.len()
            || priorities.is_empty()
            || priorities.contains_key("")
            || priorities.len() != self.modes.len()
            || self.modes.iter().any(|mode| {
                (match (&self.device, &mode.scope) {
                    (DeviceBinding::Gimbal { .. }, ModeScope::Gimbal(gimbal)) => {
                        !gimbal.configured()
                    }
                    (DeviceBinding::Body(body), ModeScope::Body(mode)) => {
                        !body.mode_configured(mode, self.max_grant, &reference_kind)
                    }
                    _ => true,
                }) || mode.preempts.iter().any(|prior| {
                    priorities
                        .get(prior.as_str())
                        .is_none_or(|priority| *priority >= mode.priority)
                })
            })
            || self.sources.iter().any(|(&(_, role), s)| {
                s.role != role
                    || s.identity.trim().is_empty()
                    || s.modes.is_empty()
                    || s.modes.iter().any(|m| !priorities.contains_key(m.as_str()))
            })
            || self.max_grant.is_zero()
            || self.protection_budget.is_zero()
        {
            return Err(invalid(INVALID_BINDING));
        }
        if let DeviceBinding::Body(body) = &self.device
            && body.joints.values().any(|range| {
                !range.min_rad.is_finite()
                    || !range.max_rad.is_finite()
                    || range.min_rad > range.max_rad
            })
        {
            return Err(invalid("joint identity or position limits unqualified"));
        }
        if let DeviceBinding::Body(body) = &self.device {
            body.stop_confirmation
                .validate(self.protection_budget, body.max_sample_span)?;
        }
        Ok(())
    }
}

impl RunBinding {
    pub(super) fn grant_cutoff(&self, source: &SessionSource, now: u64) -> u64 {
        let limit = self.config.max_grant.min(self.valid_for).min(
            self.reclaim_after
                .saturating_sub(self.config.protection_budget),
        );
        let cutoff = now.saturating_add(u64::try_from(limit.as_nanos()).unwrap_or(u64::MAX));
        source.until.map_or(cutoff, |until| cutoff.min(until))
    }

    pub(super) fn validate_config(&self) -> io::Result<()> {
        if [self.valid_for, self.reclaim_after]
            .iter()
            .any(|duration| duration.is_zero() || u64::try_from(duration.as_nanos()).is_err())
        {
            return Err(invalid(INVALID_BINDING));
        }
        self.config.validate(PolicyMode::reference_kind)?;
        for mode in &self.config.modes {
            let Some(tracking) = mode.tracking() else {
                continue;
            };
            let body = self.config.body();
            let scope = &mode.body_mode().scope;
            let policy = &tracking.policy;
            if policy.submission_budget.is_zero()
                || policy.submission_budget >= tracking.cycle_budget - body.adoption_margin
                || policy.horizon.get() > tracking.slots.get() as usize
                || policy.workers.get() > tracking.slots.get() as usize
                || (policy.new_state.is_none() && policy.snapshot_words != 0)
            {
                return Err(invalid(INVALID_BINDING));
            }
            if let Some((_, max_age, max_span)) = mode.body()
                && (max_age <= body.adoption_margin
                    || max_span.is_zero()
                    || policy.horizon.get() != 1
                    || policy.workers.get() != 1
                    || policy.action_words == 0
                    || policy.missing != MissingCandidate::Protect)
            {
                return Err(invalid(
                    "invalid inertial evidence or policy execution shape",
                ));
            }
            if let ReferenceInput::Walk(walk) = &policy.input
                && !walk.valid_limits()
            {
                return Err(invalid("invalid walk velocity limits"));
            }
            if matches!(policy.input, ReferenceInput::Transition(_))
                && tracking.transition_schedule().is_none()
            {
                return Err(invalid("transition schedule differs from the bound grid"));
            }
            if let ReferenceInput::Playback(joints) = &policy.input
                && (policy.horizon.get() != 1
                    || policy.workers.get() != 1
                    || policy.missing != MissingCandidate::Protect
                    || joints.len() != body.joints.len()
                    || joints.iter().any(|(joint, bounds)| {
                        !body.joints.contains_key(joint)
                            || !bounds.max_velocity_rad_per_s.is_finite()
                            || bounds.max_velocity_rad_per_s <= 0.0
                            || !bounds.max_tracking_error_rad.is_finite()
                            || bounds.max_tracking_error_rad < 0.0
                    }))
            {
                return Err(invalid("invalid playback bounds or execution shape"));
            }
            if let PrefixEvidence::JointPositions { valid_for, joints } =
                &tracking.policy.prefix_evidence
                && (valid_for.is_zero()
                    || joints.is_empty()
                    || joints.iter().any(|(name, condition)| {
                        let [min, max] = condition.range_rad;
                        matches!(scope, BodyScope::Joints(resources) if !resources.contains(name))
                            || body.joints.get(name).is_none_or(|joint| {
                                !(joint.min_rad..=joint.max_rad).contains(&min)
                                    || !(min..=joint.max_rad).contains(&max)
                            })
                            || !condition.max_motion_rad_per_s.is_finite()
                            || condition.max_motion_rad_per_s < 0.0
                    }))
            {
                return Err(invalid("invalid joint position prefix evidence"));
            }
        }
        Ok(())
    }

    pub(super) fn session(
        &self,
        boot: &str,
        uid: u32,
        execution: Option<ExecutionBinding>,
    ) -> io::Result<SessionSource> {
        let role = if execution.is_some() {
            SourceRole::SkillRuntime
        } else {
            SourceRole::Independent
        };
        let principal =
            self.config.sources.get(&(uid, role)).ok_or_else(|| {
                io::Error::new(io::ErrorKind::PermissionDenied, "unrecognized peer")
            })?;
        let namespace = (&principal.identity, uid, principal.generation);
        let principal_key = PrincipalKey {
            uid,
            role: principal.role,
            generation: principal.generation,
        };
        match (principal.role, execution) {
            (SourceRole::Independent, None) => Ok(SessionSource {
                identity: serde_json::to_string(&namespace)?,
                principal: principal_key,
                modes: principal.modes.clone(),
                until: None,
                historical: false,
                skill: false,
            }),
            (SourceRole::SkillRuntime, Some(binding))
                if !binding.run_binding.trim().is_empty()
                    && !binding.execution.trim().is_empty()
                    && !binding.step.trim().is_empty()
                    && binding.until.boot == boot
                    && (binding.run_binding != self.config.identity
                        || (!binding.modes.is_empty()
                            && binding.modes.is_subset(&principal.modes))) =>
            {
                let historical = binding.run_binding != self.config.identity;
                Ok(SessionSource {
                    identity: serde_json::to_string(&(
                        namespace,
                        binding.run_binding,
                        binding.execution,
                        binding.step,
                        binding.target_revision,
                    ))?,
                    principal: principal_key,
                    modes: binding.modes,
                    until: Some(binding.until.ns),
                    historical,
                    skill: true,
                })
            }
            _ => Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "peer role or trusted execution binding does not authorize this session",
            )),
        }
    }
}

impl BodyBinding {
    /// Upper bound on configured measured-feedback compliance margin beyond joint limits.
    pub const MAX_FEEDBACK_LIMIT_MARGIN_RAD: f64 = 0.05;

    pub fn valid_feedback_limit_margin(margin_rad: f64) -> bool {
        margin_rad.is_finite() && (0.0..=Self::MAX_FEEDBACK_LIMIT_MARGIN_RAD).contains(&margin_rad)
    }

    pub fn valid_optional_positive_bound(value: Option<f64>) -> bool {
        value.is_none_or(|limit| limit.is_finite() && limit > 0.0)
    }

    fn configured(&self) -> bool {
        let ids: BTreeSet<_> = self.joints.values().map(|joint| joint.device_id).collect();
        !self.joints.is_empty()
            && !self.joints.keys().any(|joint| joint.trim().is_empty())
            && ids.len() == self.joints.len()
            && self.max_feedback_age > self.adoption_margin
            && !self.max_sample_span.is_zero()
            && !self.adoption_margin.is_zero()
            && self.stopped_velocity_rad_per_s.is_finite()
            && self.stopped_velocity_rad_per_s >= 0.0
            && Self::valid_feedback_limit_margin(self.feedback_limit_margin_rad)
            && Self::valid_optional_positive_bound(self.max_active_velocity_rad_per_s)
            && Self::valid_optional_positive_bound(self.max_tracking_error_rad)
    }

    fn mode_configured<Policy>(
        &self,
        mode: &BodyMode<Policy>,
        max_grant: Duration,
        reference_kind: impl Fn(&Policy) -> ReferenceKind,
    ) -> bool {
        if mode.tracking.as_ref().is_some_and(|t| {
            !matches!(
                (&mode.scope, reference_kind(&t.policy)),
                (
                    BodyScope::Body | BodyScope::Joints(_),
                    ReferenceKind::Positions | ReferenceKind::Walk | ReferenceKind::Transition
                ) | (BodyScope::Body, ReferenceKind::Playback)
            ) || t.startup_timeout.is_zero()
                || t.startup_timeout > max_grant
                || t.cycle_budget <= self.adoption_margin
                || t.cycle_budget > t.period
        }) {
            return false;
        }
        match &mode.scope {
            BodyScope::Joints(resources) => {
                (2..self.joints.len()).contains(&resources.len())
                    && resources.iter().collect::<BTreeSet<_>>().len() == resources.len()
                    && resources.iter().all(|name| self.joints.contains_key(name))
            }
            BodyScope::Teaching {
                period,
                read_budget,
            } => !read_budget.is_zero() && read_budget <= period && *period <= max_grant,
            _ => true,
        }
    }

    pub(super) fn bind_device(
        &self,
        actual: &joint::Binding,
        modes: &[Mode],
    ) -> io::Result<Vec<BoundJoint>> {
        let mut ids = [false; u8::MAX as usize + 1];
        if actual.joints.len() != self.joints.len() {
            return Err(invalid("physical scope mismatch"));
        }
        let mut layout = Vec::with_capacity(actual.joints.len());
        for joint in &actual.joints {
            let range = self
                .joints
                .get(&joint.name)
                .ok_or_else(|| invalid("unbound physical joint"))?;
            let [lo, hi] = joint
                .position_limits_rad
                .ok_or_else(|| invalid("missing device limits"))?;
            if !joint.identified
                || joint.id != range.device_id
                || std::mem::replace(&mut ids[joint.id as usize], true)
                || !lo.is_finite()
                || !hi.is_finite()
                || range.min_rad < lo
                || range.max_rad > hi
            {
                return Err(invalid("joint identity or position limits unqualified"));
            }
            layout.push(BoundJoint {
                device: joint.clone(),
                range: *range,
            });
        }
        for mode in modes {
            mode.validate_policy_layout(layout.iter().map(|joint| joint.device.name.as_str()))?;
        }
        Ok(layout)
    }

    pub(crate) fn validate_targets(
        &self,
        positions: &[JointPosition],
        scope: &JointScope,
    ) -> io::Result<()> {
        if positions.len() != scope.len(self.joints.len()) {
            return Err(invalid("positions must cover every authorized joint"));
        }
        let mut seen = [false; u8::MAX as usize + 1];
        for p in positions {
            let bound = self
                .joints
                .get(&p.joint)
                .ok_or_else(|| invalid("unbound target joint"))?;
            if !scope.covers(bound.device_id)
                || !(bound.min_rad..=bound.max_rad).contains(&p.position_rad)
                || std::mem::replace(&mut seen[bound.device_id as usize], true)
            {
                return Err(invalid("invalid, repeated or out-of-range position"));
            }
        }
        Ok(())
    }

    pub(crate) fn samples(
        &self,
        layout: &[BoundJoint],
        batch: &joint::Batch,
        synchronized: bool,
        earliest: Option<Instant>,
        requirement: FeedbackRequirement,
        covered: impl Fn(u8) -> bool,
    ) -> io::Result<()> {
        let now = Instant::now();
        let batch_issue = if batch.binding.joints.len() != layout.len() {
            Some("batch binding has an unexpected joint count")
        } else if batch.samples.len() != layout.len() {
            Some("batch has an unexpected sample count")
        } else if synchronized && !batch.synchronized {
            Some("batch is not synchronized")
        } else if batch.started_at > batch.finished_at {
            Some("batch start follows its finish")
        } else if batch.finished_at > now {
            Some("batch finish is in the future")
        } else if batch.finished_at.duration_since(batch.started_at) > self.max_sample_span {
            Some("batch exceeded the configured sampling span")
        } else {
            None
        };
        if let Some(issue) = batch_issue {
            return Err(requirement.invalid_feedback(
                "incomplete or unqualified feedback batch",
                format_args!("Body stop feedback: {issue}"),
            ));
        }
        let mut moving = false;
        let mut range_error = None;
        for ((expected, reported), (id, sample)) in
            layout.iter().zip(&batch.binding.joints).zip(&batch.samples)
        {
            let device = &expected.device;
            let name = &device.name;
            if *id != device.id
                || reported.id != device.id
                || reported.name != device.name
                || !reported.identified
                || reported.position_limits_rad != device.position_limits_rad
            {
                return Err(requirement.invalid_feedback(
                    "feedback binding differs from the admitted layout",
                    format_args!(
                        "Body stop feedback for {name}: binding differs from the admitted layout"
                    ),
                ));
            }
            if !covered(device.id) {
                continue;
            }
            let s = sample.as_ref().map_err(|fault| {
                requirement.invalid_feedback(
                    &fault.detail,
                    format_args!("Body stop feedback for {name}: {}", fault.detail),
                )
            })?;
            let position = s.position_rad.filter(|p| p.is_finite()).ok_or_else(|| {
                requirement.invalid_feedback(
                    "position unavailable",
                    format_args!(
                        "Body stop feedback for {name}: position unavailable or non-finite"
                    ),
                )
            })?;
            let reject = |detail: fmt::Arguments<'_>| {
                requirement.invalid_feedback("feedback is stale, unsafe or outside binding", detail)
            };
            let r = &expected.range;
            if s.alarm {
                return Err(reject(format_args!(
                    "Body stop feedback for {name}: joint alarm is active"
                )));
            }
            if !r.contains_feedback(position, self.feedback_limit_margin_rad) {
                let error = reject(format_args!(
                    "Body stop feedback for {name}: position {position} rad is outside binding {}",
                    r.describe_feedback_bounds(self.feedback_limit_margin_rad),
                ));
                if requirement != FeedbackRequirement::RecoveringSimulationStop {
                    return Err(error);
                }
                // Exclude this frame and continue checking all axes for faults.
                range_error.get_or_insert(error);
            }
            let issue = if s.first_observed_at < batch.started_at {
                Some("first observation predates the batch start")
            } else if s.first_observed_at > s.last_observed_at {
                Some("first observation follows the last observation")
            } else if s.last_observed_at > batch.finished_at {
                Some("last observation follows the batch finish")
            } else if now.duration_since(s.first_observed_at) > self.max_feedback_age {
                Some("observation exceeds the configured feedback age")
            } else if earliest.is_some_and(|start| s.first_observed_at < start) {
                Some("observation predates the stop read")
            } else if s.velocity_rad_per_s.is_some_and(|v| !v.is_finite()) {
                Some("velocity is non-finite")
            } else if requirement == FeedbackRequirement::PoweredStopped && !s.torque_enabled {
                Some("powered handoff requires all bound actuators enabled")
            } else if !matches!(
                requirement,
                FeedbackRequirement::Active | FeedbackRequirement::PoweredStopped
            ) && s.torque_enabled
            {
                Some("torque is still enabled")
            } else {
                None
            };
            if let Some(issue) = issue {
                return Err(reject(format_args!(
                    "Body stop feedback for {name}: {issue}"
                )));
            }
            if requirement == FeedbackRequirement::Active
                && let Some(max_velocity) = self.max_active_velocity_rad_per_s
            {
                let velocity = s.velocity_rad_per_s.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Body joint {} active velocity unavailable", device.name),
                    )
                })?;
                let speed = velocity.abs();
                if !speed.is_finite() || speed > max_velocity {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "Body joint {} exceeds active velocity: {speed} rad/s (limit {max_velocity} rad/s)",
                            device.name,
                        ),
                    ));
                }
            }
            if matches!(
                requirement,
                FeedbackRequirement::Stopped | FeedbackRequirement::PoweredStopped
            ) || requirement.settling()
            {
                let velocity = s.velocity_rad_per_s.ok_or_else(|| {
                    reject(format_args!(
                        "Body stop feedback for {name}: velocity unavailable"
                    ))
                })?;
                let speed = velocity.abs();
                if speed > self.stopped_velocity_rad_per_s {
                    if !requirement.settling() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "Body joint {} exceeds stopped velocity: {} rad/s (limit {} rad/s)",
                                device.name, speed, self.stopped_velocity_rad_per_s,
                            ),
                        ));
                    }
                    moving = true;
                }
            }
        }
        if let Some(error) = range_error {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, error));
        }
        if moving {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "body still moving after torque-off",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_tracking_error(
        &self,
        batch: &joint::Batch,
        goals: &[joint::Goal],
    ) -> io::Result<()> {
        let Some(max_error) = self.max_tracking_error_rad else {
            return Ok(());
        };
        for goal in goals {
            let measured = batch
                .samples
                .iter()
                .find(|(id, _)| *id == goal.id)
                .and_then(|(_, sample)| sample.as_ref().ok())
                .and_then(|sample| sample.position_rad);
            let Some(measured) = measured else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "missing measured position for tracking error check",
                ));
            };
            let error_rad = (goal.position_rad - measured).abs();
            if !error_rad.is_finite() || error_rad > max_error {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Body joint ID {} tracking error {error_rad:.4} rad exceeds limit {max_error:.4} rad",
                        goal.id
                    ),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_active_motion_bounds_require_finite_positive_values() {
        assert!(BodyBinding::valid_optional_positive_bound(None));
        assert!(BodyBinding::valid_optional_positive_bound(Some(0.25)));
        for invalid_value in [0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!BodyBinding::valid_optional_positive_bound(Some(
                invalid_value
            )));
        }
    }

    #[test]
    fn active_velocity_limit_trips_live_feedback() {
        let now = Instant::now();
        let binding = BodyBinding {
            locomotion_session: false,
            joints: [(
                "knee".to_owned(),
                JointRange {
                    device_id: 13,
                    min_rad: -1.0,
                    max_rad: 1.0,
                },
            )]
            .into(),
            max_feedback_age: Duration::from_millis(50),
            max_sample_span: Duration::from_millis(20),
            adoption_margin: Duration::from_millis(2),
            stopped_velocity_rad_per_s: 0.05,
            feedback_limit_margin_rad: 0.0,
            max_active_velocity_rad_per_s: Some(12.0),
            max_tracking_error_rad: None,
            stop_confirmation: BodyStopConfirmation {
                minimum_duration: Duration::from_millis(5),
                max_sample_gap: Duration::from_millis(20),
                cancel_settlement_max_wait: None,
            },
        };
        let device = Arc::new(joint::Binding {
            joints: vec![joint::Joint {
                id: 13,
                name: "knee".into(),
                position_limits_rad: Some([-1.2, 1.2]),
                identified: true,
            }],
        });
        let layout = binding.bind_device(&device, &[]).unwrap();
        let make_batch = |velocity: Option<f64>| joint::Batch {
            binding: Arc::clone(&device),
            started_at: now,
            finished_at: now,
            samples: vec![(
                13,
                Ok(joint::Feedback {
                    torque_enabled: true,
                    torque_verified_at: Some(now),
                    alarm: false,
                    first_observed_at: now,
                    last_observed_at: now,
                    position_rad: Some(0.1),
                    velocity_rad_per_s: velocity,
                    current_a: None,
                    voltage_v: None,
                    temperature_c: None,
                    status_flags: None,
                }),
            )],
            synchronized: false,
        };
        binding
            .samples(
                &layout,
                &make_batch(Some(11.9)),
                false,
                None,
                FeedbackRequirement::Active,
                |_| true,
            )
            .expect("velocity within active bound must pass");
        let error = binding
            .samples(
                &layout,
                &make_batch(Some(-12.5)),
                false,
                None,
                FeedbackRequirement::Active,
                |_| true,
            )
            .expect_err("velocity exceeding active bound must trip");
        assert!(
            error.to_string().contains("exceeds active velocity"),
            "{error}"
        );
        let missing = binding
            .samples(
                &layout,
                &make_batch(None),
                false,
                None,
                FeedbackRequirement::Active,
                |_| true,
            )
            .expect_err("missing velocity must fail closed when active velocity limit is set");
        assert!(
            missing.to_string().contains("velocity unavailable"),
            "{missing}"
        );
    }

    #[test]
    fn tracking_error_bound_trips_excessive_and_nan_targets() {
        let now = Instant::now();
        let binding = BodyBinding {
            locomotion_session: false,
            joints: [(
                "knee".to_owned(),
                JointRange {
                    device_id: 13,
                    min_rad: -1.0,
                    max_rad: 1.0,
                },
            )]
            .into(),
            max_feedback_age: Duration::from_millis(50),
            max_sample_span: Duration::from_millis(20),
            adoption_margin: Duration::from_millis(2),
            stopped_velocity_rad_per_s: 0.05,
            feedback_limit_margin_rad: 0.0,
            max_active_velocity_rad_per_s: None,
            max_tracking_error_rad: Some(0.25),
            stop_confirmation: BodyStopConfirmation {
                minimum_duration: Duration::from_millis(5),
                max_sample_gap: Duration::from_millis(20),
                cancel_settlement_max_wait: None,
            },
        };
        let device = Arc::new(joint::Binding {
            joints: vec![joint::Joint {
                id: 13,
                name: "knee".into(),
                position_limits_rad: Some([-1.2, 1.2]),
                identified: true,
            }],
        });
        let batch = joint::Batch {
            binding: Arc::clone(&device),
            started_at: now,
            finished_at: now,
            samples: vec![(
                13,
                Ok(joint::Feedback {
                    torque_enabled: true,
                    torque_verified_at: Some(now),
                    alarm: false,
                    first_observed_at: now,
                    last_observed_at: now,
                    position_rad: Some(0.1),
                    velocity_rad_per_s: Some(0.0),
                    current_a: None,
                    voltage_v: None,
                    temperature_c: None,
                    status_flags: None,
                }),
            )],
            synchronized: false,
        };
        binding
            .check_tracking_error(
                &batch,
                &[joint::Goal {
                    id: 13,
                    position_rad: 0.34,
                }],
            )
            .expect("tracking error within 0.25 rad must pass");
        assert!(
            binding
                .check_tracking_error(
                    &batch,
                    &[joint::Goal {
                        id: 13,
                        position_rad: 0.36,
                    }],
                )
                .is_err()
        );
        assert!(
            binding
                .check_tracking_error(
                    &batch,
                    &[joint::Goal {
                        id: 13,
                        position_rad: f64::NAN,
                    }],
                )
                .is_err()
        );
        assert!(
            binding
                .check_tracking_error(
                    &batch,
                    &[joint::Goal {
                        id: 99,
                        position_rad: 0.1,
                    }],
                )
                .is_err()
        );
    }
}
