// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Hardware-neutral actuation mode preparation and powered locomotion handoff.

use crate::{
    BodyStopConfirmation, Core,
    binding::invalid,
    device::{Acquired, Device},
    grant::{Gate, Owner, PreparedAcquisition, PreparedDevice},
    record::Record,
    session::Connection,
};
use onboard_hardware_sdk::Transaction;
use onboard_robot_control_sdk::{self as api, ActuationPhase, Outcome};
use rusqlite::TransactionBehavior;
use std::{
    cell::Cell,
    io,
    os::unix::net::UnixStream,
    time::{Duration, Instant},
};

/// Qualify the final supported sample and transfer its writer before the device advances.
pub type CommitPoweredHandoff<'a> = dyn FnMut(
        onboard_hardware_sdk::joint::Batch,
        Box<dyn onboard_robot_control_sdk::PolicyState>,
        &mut dyn FnMut(Instant) -> io::Result<u64>,
    ) -> io::Result<u64>
    + 'a;

/// Hardware-neutral mode actuation and powered locomotion handoff hooks.
pub trait BodyActuation<B: Device>: Send + Sync + 'static {
    /// Apply mode-specific actuator settings before acquiring a tracking mode.
    fn select_mode(&self, body: &mut B, mode: Option<&str>, end: Instant) -> io::Result<()>;

    /// Apply mid-cycle actuation phase transitions (for example receiver gain handoff).
    fn prepare_actuation(
        &self,
        body: &mut B,
        transaction: Transaction,
        end: Instant,
        phase: ActuationPhase,
    ) -> io::Result<()>;

    /// Report whether a live supporting writer has fresh stopped feedback ready for powered handoff.
    fn powered_source_ready(
        &self,
        _revocation: &B::Revocation,
        _generation: u64,
        _stopped_velocity_rad_per_s: f64,
        _max_feedback_age: Duration,
    ) -> io::Result<bool> {
        Ok(false)
    }

    /// Transfer a powered locomotion generation directly to a receiving mode without disabling torque.
    ///
    /// Backends MUST call `mark_mutated()` before making any irreversible actuator, mode, gain, or
    /// plant mutation. Any failure before `mark_mutated()` (and before `retag`) lets Core resume the
    /// predecessor cleanly; any failure after triggers full-body handoff interruption protection.
    fn prepare_powered_handoff(
        &self,
        _body: &mut B,
        _preparation: &PoweredHandoffPreparation,
        _authorize: &dyn Fn() -> io::Result<()>,
        _mark_mutated: &dyn Fn(),
        _commit: &mut CommitPoweredHandoff<'_>,
    ) -> io::Result<u64> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Qualified parameters for a powered locomotion handoff between consecutive modes.
pub struct PoweredHandoffPreparation {
    pub predecessor_generation: u64,
    pub next_mode: String,
    pub axes: Vec<api::PoweredEntryAxis>,
    pub stopped_velocity_rad_per_s: f64,
    pub feedback_limit_margin_rad: f64,
    pub stop_confirmation: BodyStopConfirmation,
    pub end: Instant,
}

/// Maximum discrete target increment per powered handoff step (rad).
pub const HANDOFF_MAX_STEP_RAD: f64 = 0.04;
/// Maximum nominal joint ramp speed during a powered handoff (rad/s).
pub const HANDOFF_MAX_SPEED_RAD_PER_S: f64 = 2.0;
/// Maximum nominal joint ramp acceleration during a powered handoff (rad/s^2).
pub const HANDOFF_MAX_ACCEL_RAD_PER_S2: f64 = 6.0;
/// Minimum smooth ramp duration when moving between distinct postures.
pub const HANDOFF_MIN_RAMP_DURATION: Duration = Duration::from_millis(600);
/// Integral static-sag trim rate (1/s), unconditionally stable across servo stiffnesses.
const HANDOFF_INTEGRAL_RATE_PER_S: f64 = 3.0;
/// Maximum static-sag integral trim magnitude per axis (rad).
const HANDOFF_MAX_INTEGRAL_BIAS_RAD: f64 = 0.5;

/// Observable joint feedback sample consumed by the unified powered handoff controller.
///
/// Backends with a single feedback sensor (hardware bus) populate `positions_rad` and
/// `velocities_rad_per_s` with `secondary_* = None`. Simulation backends with compliant
/// backlash populate primary fields with physical joint kinematics and optional `secondary_*`
/// fields with backlash-offset encoder kinematics; both channels are validated and enforced
/// during `EntryRamp` and `ReceiverConfirm`.
#[derive(Clone, Debug)]
pub struct HandoffObservation {
    pub positions_rad: Vec<f64>,
    pub velocities_rad_per_s: Vec<f64>,
    pub secondary_positions_rad: Option<Vec<f64>>,
    pub secondary_velocities_rad_per_s: Option<Vec<f64>>,
    /// Earliest per-axis observation timestamp on the backend's monotonic clock (ns).
    pub earliest_ns: u64,
    /// Latest per-axis observation timestamp on the backend's monotonic clock (ns).
    pub latest_ns: u64,
    /// Wall-clock monotonic instant when this sample was observed.
    pub observed_at: Instant,
    /// Monotonic step counter used to enforce actuation pipeline delay steps.
    pub step: u64,
}

/// Summary of one completed stop/stability confirmation window during powered handoff.
#[derive(Clone, Debug, serde::Serialize)]
pub struct HandoffWindowRecord {
    pub phase: &'static str,
    pub first_step: u64,
    pub last_step: u64,
    pub sampled_at_ns: u64,
    pub duration_us: u128,
    pub remaining_us: u128,
    pub min_position_margin_rad: Option<f64>,
    pub min_speed_margin_rad_s: f64,
}

/// Exact discrete cubic smoothstep trajectory enforcing step, speed, acceleration,
/// and time-budget feasibility at construction time.
#[derive(Clone, Debug)]
pub struct SmoothstepTrajectory {
    from_targets: Vec<f64>,
    to_targets: Vec<f64>,
    from_positions: Vec<f64>,
    goal_positions: Vec<f64>,
    steps: u32,
}

impl SmoothstepTrajectory {
    /// Plan a discrete cubic smoothstep trajectory or reject it if infeasible within `budget`.
    pub fn plan(
        from_targets: Vec<f64>,
        to_targets: Vec<f64>,
        from_positions: Vec<f64>,
        goal_positions: Vec<f64>,
        step_period: Duration,
        budget: Duration,
    ) -> io::Result<Self> {
        let count = from_targets.len();
        if count == 0
            || to_targets.len() != count
            || from_positions.len() != count
            || goal_positions.len() != count
            || step_period.is_zero()
        {
            return Err(invalid(
                "powered handoff trajectory requires matching non-empty axis vectors and positive step period",
            ));
        }
        if !from_targets
            .iter()
            .chain(&to_targets)
            .chain(&from_positions)
            .chain(&goal_positions)
            .all(|v| v.is_finite())
        {
            return Err(invalid(
                "powered handoff trajectory requires finite joint endpoints",
            ));
        }
        let max_target_delta = from_targets
            .iter()
            .zip(&to_targets)
            .map(|(a, b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        let max_pos_delta = from_positions
            .iter()
            .zip(&goal_positions)
            .map(|(a, b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        let max_delta = max_target_delta.max(max_pos_delta);
        if max_delta == 0.0 {
            return Ok(Self {
                from_targets,
                to_targets,
                from_positions,
                goal_positions,
                steps: 0,
            });
        }
        let dt = step_period.as_secs_f64();
        let t_speed = (1.5 * max_delta) / HANDOFF_MAX_SPEED_RAD_PER_S;
        let t_accel = ((6.0 * max_delta) / HANDOFF_MAX_ACCEL_RAD_PER_S2).sqrt();
        let min_duration_s = t_speed
            .max(t_accel)
            .max(HANDOFF_MIN_RAMP_DURATION.as_secs_f64());
        let steps_time = (min_duration_s / dt).ceil();
        let steps_step = (1.5 * max_delta / HANDOFF_MAX_STEP_RAD).ceil();
        let raw_steps = steps_time.max(steps_step).max(1.0);
        if !raw_steps.is_finite() || raw_steps > f64::from(u32::MAX) {
            return Err(invalid(
                "powered handoff trajectory step count overflows finite bounds",
            ));
        }
        let steps = raw_steps as u32;
        let required_duration = step_period
            .checked_mul(steps)
            .ok_or_else(|| invalid("powered handoff trajectory duration overflows"))?;
        if required_duration > budget {
            return Err(invalid(
                "powered handoff trajectory cannot satisfy step and speed limits within available budget",
            ));
        }
        // Explicitly verify the worst discrete smoothstep increment across the entire ramp.
        let mut prev_s = 0.0_f64;
        for step in 1..=steps {
            let t = f64::from(step) / f64::from(steps);
            let s = t * t * (3.0 - 2.0 * t);
            let ds = s - prev_s;
            if max_target_delta * ds > HANDOFF_MAX_STEP_RAD + 1e-12 {
                return Err(invalid(
                    "powered handoff discrete smoothstep increment exceeds maximum step bound",
                ));
            }
            prev_s = s;
        }
        Ok(Self {
            from_targets,
            to_targets,
            from_positions,
            goal_positions,
            steps,
        })
    }

    pub fn steps(&self) -> u32 {
        self.steps
    }

    pub fn weight(&self, step: u32) -> f64 {
        if self.steps == 0 || step >= self.steps {
            return 1.0;
        }
        let t = f64::from(step) / f64::from(self.steps);
        t * t * (3.0 - 2.0 * t)
    }

    pub fn nominal_target(&self, axis: usize, weight: f64) -> f64 {
        let a = self.from_targets[axis];
        let b = self.to_targets[axis];
        a + weight * (b - a)
    }

    pub fn desired_position(&self, axis: usize, weight: f64) -> f64 {
        let a = self.from_positions[axis];
        let b = self.goal_positions[axis];
        a + weight * (b - a)
    }
}

/// Hardware-neutral backend hooks consumed by the unified powered handoff controller.
pub trait PoweredHandoffBackend {
    /// Fixed command step period for this backend during powered handoff.
    fn step_period(&self) -> Duration;

    /// Read the currently latched source target vector and initial observable feedback.
    fn initial_state(&mut self, end: Instant) -> io::Result<(Vec<f64>, HandoffObservation)>;

    /// Observe/advance one step during SourceSettling while holding the predecessor targets.
    /// Hardware backends read live feedback without mutating motor commands; simulation
    /// advances one physics step at the already-latched predecessor targets.
    fn settle_source_step(
        &mut self,
        source_targets_rad: &[f64],
        limits_rad: &[[f64; 2]],
        end: Instant,
        mark_mutated: &dyn Fn(),
    ) -> io::Result<(Instant, HandoffObservation)>;

    /// Apply a bounded per-axis target vector for one step and return `(step_started, obs)`.
    fn command_step(
        &mut self,
        targets_rad: &[f64],
        limits_rad: &[[f64; 2]],
        end: Instant,
    ) -> io::Result<(Instant, HandoffObservation)>;

    /// Activate the receiving mode's actuator parameters while torque remains enabled.
    /// Returns the number of pipeline delay steps before a steady target is confirmed at the drive.
    fn activate_receiving_mode(&mut self, next_mode: &str, end: Instant) -> io::Result<u64>;

    /// Produce the final qualified feedback batch and receiving policy state for `commit`.
    fn finalize_handoff(
        &mut self,
        final_obs: &HandoffObservation,
        final_targets_rad: &[f64],
    ) -> io::Result<(
        onboard_hardware_sdk::joint::Batch,
        Box<dyn onboard_robot_control_sdk::PolicyState>,
    )>;

    /// Atomically transfer the active writer generation to the successor without cutting torque.
    fn retag_writer(&mut self, valid_through: Instant) -> io::Result<u64>;

    /// Optional diagnostic sink invoked once with the completed confirmation windows.
    fn on_windows(&mut self, _windows: &[HandoffWindowRecord]) {}

    /// Optional backend diagnostic suffix appended to a handoff error message.
    fn format_diagnostic(&self, _obs: &HandoffObservation) -> String {
        String::new()
    }
}

enum UnifiedPhase {
    SourceSettling,
    EntryRamp {
        trajectory: SmoothstepTrajectory,
        ramp_step: u32,
        bias: Vec<f64>,
    },
    ReceiverConfirm {
        trajectory: SmoothstepTrajectory,
        bias: Vec<f64>,
        delay_steps: u64,
        held_since: Option<u64>,
    },
}

impl UnifiedPhase {
    fn label(&self) -> &'static str {
        match self {
            Self::SourceSettling => "source",
            Self::EntryRamp { .. } => "entry",
            Self::ReceiverConfirm { .. } => "receiver",
        }
    }

    fn diagnostic_label(&self) -> &'static str {
        match self {
            Self::SourceSettling => "predecessor stop confirmation",
            Self::EntryRamp {
                trajectory,
                ramp_step,
                ..
            } if *ramp_step < trajectory.steps() => "entry ramp",
            Self::EntryRamp { .. } => "entry settling",
            Self::ReceiverConfirm { .. } => "receiving mode confirmation",
        }
    }
}

struct UnifiedStopWindow {
    previous_observed_at: Option<Instant>,
    previous_earliest_ns: Option<u64>,
    start_ns: Option<u64>,
    start_step: Option<u64>,
    position_margin: f64,
    speed_margin: f64,
}

impl Default for UnifiedStopWindow {
    fn default() -> Self {
        Self {
            previous_observed_at: None,
            previous_earliest_ns: None,
            start_ns: None,
            start_step: None,
            position_margin: f64::INFINITY,
            speed_margin: f64::INFINITY,
        }
    }
}

impl UnifiedStopWindow {
    fn reset(&mut self) {
        self.start_ns = None;
        self.start_step = None;
    }

    fn observe_gap(&mut self, obs: &HandoffObservation, max_sample_gap: Duration) {
        let wall_gap_exceeded = self
            .previous_observed_at
            .is_some_and(|prev| obs.observed_at.saturating_duration_since(prev) > max_sample_gap);
        let clock_gap_exceeded = self.previous_earliest_ns.is_some_and(|prev_earliest| {
            u128::from(obs.latest_ns.saturating_sub(prev_earliest)) > max_sample_gap.as_nanos()
        });
        if wall_gap_exceeded || clock_gap_exceeded {
            self.reset();
        }
        self.previous_observed_at = Some(obs.observed_at);
        self.previous_earliest_ns = Some(obs.earliest_ns);
    }

    fn update(
        &mut self,
        ready: bool,
        phase: &UnifiedPhase,
        obs: &HandoffObservation,
        preparation: &PoweredHandoffPreparation,
    ) -> io::Result<Option<HandoffWindowRecord>> {
        if obs.earliest_ns > obs.latest_ns {
            return Err(invalid(
                "powered handoff observation timestamps are inverted",
            ));
        }
        if !ready {
            self.reset();
            return Ok(None);
        }
        if self.start_ns.is_none() {
            self.position_margin = f64::INFINITY;
            self.speed_margin = f64::INFINITY;
        }
        let track_position = !matches!(phase, UnifiedPhase::SourceSettling);
        for (index, axis) in preparation.axes.iter().enumerate() {
            let speed = obs.velocities_rad_per_s[index].abs();
            self.speed_margin = self
                .speed_margin
                .min(preparation.stopped_velocity_rad_per_s - speed);
            if track_position {
                if let Some(sec_v) = &obs.secondary_velocities_rad_per_s {
                    self.speed_margin = self
                        .speed_margin
                        .min(preparation.stopped_velocity_rad_per_s - sec_v[index].abs());
                }
                let error = (obs.positions_rad[index] - axis.position_rad).abs();
                self.position_margin = self.position_margin.min(axis.tolerance_rad - error);
                if let Some(sec_p) = &obs.secondary_positions_rad {
                    let sec_error = (sec_p[index] - axis.position_rad).abs();
                    self.position_margin = self.position_margin.min(axis.tolerance_rad - sec_error);
                }
            }
        }
        let start_ns = *self.start_ns.get_or_insert(obs.latest_ns);
        let start_step = *self.start_step.get_or_insert(obs.step);
        let window_ns = obs.earliest_ns.saturating_sub(start_ns);
        let window = Duration::from_nanos(window_ns);
        if window < preparation.stop_confirmation.minimum_duration {
            return Ok(None);
        }
        Ok(Some(HandoffWindowRecord {
            phase: phase.label(),
            first_step: start_step,
            last_step: obs.step,
            sampled_at_ns: obs.latest_ns,
            duration_us: window.as_micros(),
            remaining_us: preparation
                .end
                .saturating_duration_since(Instant::now())
                .as_micros(),
            min_position_margin_rad: track_position.then_some(self.position_margin),
            min_speed_margin_rad_s: self.speed_margin,
        }))
    }
}

fn validate_handoff_observation(
    obs: &HandoffObservation,
    preparation: &PoweredHandoffPreparation,
) -> io::Result<()> {
    let count = preparation.axes.len();
    if obs.positions_rad.len() != count || obs.velocities_rad_per_s.len() != count {
        return Err(invalid(
            "powered handoff feedback axis count differs from prepared scope",
        ));
    }
    if obs.secondary_positions_rad.is_some() != obs.secondary_velocities_rad_per_s.is_some() {
        return Err(invalid(
            "powered handoff secondary feedback must provide both position and velocity",
        ));
    }
    if let (Some(sec_p), Some(sec_v)) = (
        &obs.secondary_positions_rad,
        &obs.secondary_velocities_rad_per_s,
    ) && (sec_p.len() != count || sec_v.len() != count)
    {
        return Err(invalid(
            "powered handoff secondary feedback axis count differs from prepared scope",
        ));
    }
    if obs.earliest_ns > obs.latest_ns {
        return Err(invalid("powered handoff feedback timestamps are inverted"));
    }
    let margin = preparation.feedback_limit_margin_rad;
    for (index, axis) in preparation.axes.iter().enumerate() {
        let pos = obs.positions_rad[index];
        let vel = obs.velocities_rad_per_s[index];
        if !pos.is_finite() || !vel.is_finite() {
            return Err(invalid(
                "powered handoff feedback contains non-finite position or velocity",
            ));
        }
        let low = axis.limits_rad[0] - margin;
        let high = axis.limits_rad[1] + margin;
        if !(low..=high).contains(&pos) {
            return Err(invalid(
                "powered handoff joint feedback exceeded bound limits",
            ));
        }
        if let (Some(sec_p), Some(sec_v)) = (
            &obs.secondary_positions_rad,
            &obs.secondary_velocities_rad_per_s,
        ) {
            let sp = sec_p[index];
            let sv = sec_v[index];
            if !sp.is_finite() || !sv.is_finite() {
                return Err(invalid(
                    "powered handoff secondary feedback contains non-finite position or velocity",
                ));
            }
            if !(low..=high).contains(&sp) {
                return Err(invalid(
                    "powered handoff secondary joint feedback exceeded bound limits",
                ));
            }
        }
    }
    Ok(())
}

/// Run the single hardware-neutral powered locomotion handoff controller across
/// `SourceSettling -> EntryRamp -> activate_receiving_mode -> ReceiverConfirm -> commit/retag`.
///
/// Both simulation and hardware backends MUST delegate powered handoff control to this
/// function so identical observable feedback produces identical phase transitions,
/// trajectory targets, and qualification decisions.
pub fn run_powered_handoff<B: PoweredHandoffBackend>(
    backend: &mut B,
    preparation: &PoweredHandoffPreparation,
    authorize: &dyn Fn() -> io::Result<()>,
    mark_mutated: &dyn Fn(),
    commit: &mut CommitPoweredHandoff<'_>,
) -> io::Result<u64> {
    if preparation.axes.is_empty()
        || !preparation.stopped_velocity_rad_per_s.is_finite()
        || preparation.stopped_velocity_rad_per_s < 0.0
        || !preparation.feedback_limit_margin_rad.is_finite()
        || preparation.feedback_limit_margin_rad < 0.0
    {
        return Err(invalid(
            "powered handoff requires valid axes and finite non-negative bounds",
        ));
    }
    let step_period = backend.step_period();
    if step_period.is_zero() {
        return Err(invalid("powered handoff requires a positive step period"));
    }
    let dt = step_period.as_secs_f64();
    let max_step_delta = HANDOFF_MAX_STEP_RAD
        .min(HANDOFF_MAX_SPEED_RAD_PER_S * dt)
        .max(1e-6);
    let limits: Vec<[f64; 2]> = preparation.axes.iter().map(|a| a.limits_rad).collect();
    let goal_positions: Vec<f64> = preparation.axes.iter().map(|a| a.position_rad).collect();
    let hold_targets: Vec<f64> = preparation
        .axes
        .iter()
        .map(|a| a.hold_target_rad.clamp(a.limits_rad[0], a.limits_rad[1]))
        .collect();

    authorize()?;
    if Instant::now() >= preparation.end {
        return Err(io::ErrorKind::TimedOut.into());
    }
    let (raw_source, mut obs) = backend.initial_state(preparation.end)?;
    if raw_source.len() != preparation.axes.len() {
        return Err(invalid(
            "powered handoff source target count differs from prepared scope",
        ));
    }
    let source_targets: Vec<f64> = raw_source
        .iter()
        .zip(&limits)
        .map(|(&value, &[low, high])| {
            if !value.is_finite() {
                return Err(invalid("powered handoff source target is non-finite"));
            }
            Ok(value.clamp(low, high))
        })
        .collect::<io::Result<_>>()?;
    let mut target = source_targets.clone();
    let mut phase = UnifiedPhase::SourceSettling;
    let mut tracker = UnifiedStopWindow::default();
    let mut confirmations = Vec::with_capacity(3);
    let mut due = Instant::now() + step_period;

    let result = (|| -> io::Result<()> {
        loop {
            authorize()?;
            if Instant::now() >= preparation.end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            validate_handoff_observation(&obs, preparation)?;

            let speed_limit = preparation.stopped_velocity_rad_per_s;
            let primary_stopped = obs
                .velocities_rad_per_s
                .iter()
                .all(|&v| v.abs() <= speed_limit);
            let secondary_stopped = obs
                .secondary_velocities_rad_per_s
                .as_ref()
                .is_none_or(|vs| vs.iter().all(|&v| v.abs() <= speed_limit));
            let all_stopped = primary_stopped && secondary_stopped;
            let all_in_position = obs
                .positions_rad
                .iter()
                .zip(&preparation.axes)
                .all(|(&pos, axis)| (pos - axis.position_rad).abs() <= axis.tolerance_rad)
                && obs.secondary_positions_rad.as_ref().is_none_or(|ps| {
                    ps.iter()
                        .zip(&preparation.axes)
                        .all(|(&pos, axis)| (pos - axis.position_rad).abs() <= axis.tolerance_rad)
                });
            let ready = match &mut phase {
                UnifiedPhase::SourceSettling => primary_stopped,
                UnifiedPhase::EntryRamp {
                    trajectory,
                    ramp_step,
                    ..
                } => *ramp_step >= trajectory.steps() && all_stopped && all_in_position,
                UnifiedPhase::ReceiverConfirm {
                    delay_steps,
                    held_since,
                    ..
                } => {
                    if all_stopped && all_in_position {
                        let first = *held_since.get_or_insert(obs.step);
                        obs.step.saturating_sub(first) >= *delay_steps
                    } else {
                        *held_since = None;
                        false
                    }
                }
            };

            tracker.observe_gap(&obs, preparation.stop_confirmation.max_sample_gap);
            if let Some(window) = tracker.update(ready, &phase, &obs, preparation)? {
                confirmations.push(window);
                match std::mem::replace(&mut phase, UnifiedPhase::SourceSettling) {
                    UnifiedPhase::SourceSettling => {
                        let remaining_budget =
                            preparation.end.saturating_duration_since(Instant::now());
                        let from_positions = match &obs.secondary_positions_rad {
                            Some(sec) => obs
                                .positions_rad
                                .iter()
                                .zip(sec)
                                .map(|(&p, &s)| 0.5 * (p + s))
                                .collect(),
                            None => obs.positions_rad.clone(),
                        };
                        let trajectory = SmoothstepTrajectory::plan(
                            target.clone(),
                            hold_targets.clone(),
                            from_positions,
                            goal_positions.clone(),
                            step_period,
                            remaining_budget,
                        )?;
                        phase = UnifiedPhase::EntryRamp {
                            trajectory,
                            ramp_step: 0,
                            bias: vec![0.0; preparation.axes.len()],
                        };
                        tracker.reset();
                    }
                    UnifiedPhase::EntryRamp {
                        trajectory, bias, ..
                    } => {
                        mark_mutated();
                        let delay_steps = backend
                            .activate_receiving_mode(&preparation.next_mode, preparation.end)?;
                        phase = UnifiedPhase::ReceiverConfirm {
                            trajectory,
                            bias,
                            delay_steps,
                            held_since: None,
                        };
                        tracker.reset();
                    }
                    done @ UnifiedPhase::ReceiverConfirm { .. } => {
                        phase = done;
                        return Ok(());
                    }
                }
            }

            let step_obs = match &mut phase {
                UnifiedPhase::SourceSettling => {
                    if let Some(remaining) = due
                        .min(preparation.end)
                        .checked_duration_since(Instant::now())
                    {
                        std::thread::sleep(remaining);
                    }
                    authorize()?;
                    let (started, next_obs) = backend.settle_source_step(
                        &source_targets,
                        &limits,
                        preparation.end,
                        mark_mutated,
                    )?;
                    due = started + step_period;
                    next_obs
                }
                UnifiedPhase::EntryRamp {
                    trajectory,
                    ramp_step,
                    bias,
                } => {
                    *ramp_step = ramp_step.saturating_add(1);
                    let weight = trajectory.weight(*ramp_step);
                    let hold_steady =
                        *ramp_step > trajectory.steps() && all_stopped && all_in_position;
                    if !hold_steady {
                        for (index, &[low, high]) in limits.iter().enumerate() {
                            let nominal = trajectory.nominal_target(index, weight);
                            let desired = trajectory.desired_position(index, weight);
                            let axis_stopped = obs.velocities_rad_per_s[index].abs() <= speed_limit
                                && obs
                                    .secondary_velocities_rad_per_s
                                    .as_ref()
                                    .is_none_or(|sec| sec[index].abs() <= speed_limit);
                            if axis_stopped {
                                let measured = obs
                                    .secondary_positions_rad
                                    .as_ref()
                                    .map_or(obs.positions_rad[index], |sec| {
                                        0.5 * (obs.positions_rad[index] + sec[index])
                                    });
                                let err = desired - measured;
                                let next_bias =
                                    (bias[index] + HANDOFF_INTEGRAL_RATE_PER_S * err * dt).clamp(
                                        -HANDOFF_MAX_INTEGRAL_BIAS_RAD,
                                        HANDOFF_MAX_INTEGRAL_BIAS_RAD,
                                    );
                                let clamped = (nominal + next_bias).clamp(low, high);
                                bias[index] = clamped - nominal;
                            }
                            let raw = (nominal + bias[index]).clamp(low, high);
                            let prev = target[index];
                            target[index] = raw
                                .clamp(prev - max_step_delta, prev + max_step_delta)
                                .clamp(low, high);
                        }
                    }
                    if let Some(remaining) = due
                        .min(preparation.end)
                        .checked_duration_since(Instant::now())
                    {
                        std::thread::sleep(remaining);
                    }
                    authorize()?;
                    mark_mutated();
                    let (started, next_obs) =
                        backend.command_step(&target, &limits, preparation.end)?;
                    due = started + step_period;
                    next_obs
                }
                UnifiedPhase::ReceiverConfirm {
                    trajectory,
                    bias,
                    held_since,
                    ..
                } => {
                    // Once inside entry tolerance & stopped, hold the exact target constant
                    // through pipeline delay and confirmation window. If switching to receiving
                    // gains caused sag outside tolerance, smoothly re-trim under slew limits.
                    if held_since.is_none() {
                        for (index, &[low, high]) in limits.iter().enumerate() {
                            let nominal = trajectory.nominal_target(index, 1.0);
                            let desired = trajectory.desired_position(index, 1.0);
                            let axis_stopped = obs.velocities_rad_per_s[index].abs() <= speed_limit
                                && obs
                                    .secondary_velocities_rad_per_s
                                    .as_ref()
                                    .is_none_or(|sec| sec[index].abs() <= speed_limit);
                            if axis_stopped {
                                let measured = obs
                                    .secondary_positions_rad
                                    .as_ref()
                                    .map_or(obs.positions_rad[index], |sec| {
                                        0.5 * (obs.positions_rad[index] + sec[index])
                                    });
                                let err = desired - measured;
                                let next_bias =
                                    (bias[index] + HANDOFF_INTEGRAL_RATE_PER_S * err * dt).clamp(
                                        -HANDOFF_MAX_INTEGRAL_BIAS_RAD,
                                        HANDOFF_MAX_INTEGRAL_BIAS_RAD,
                                    );
                                let clamped = (nominal + next_bias).clamp(low, high);
                                bias[index] = clamped - nominal;
                            }
                            let raw = (nominal + bias[index]).clamp(low, high);
                            let prev = target[index];
                            target[index] = raw
                                .clamp(prev - max_step_delta, prev + max_step_delta)
                                .clamp(low, high);
                        }
                    }
                    if let Some(remaining) = due
                        .min(preparation.end)
                        .checked_duration_since(Instant::now())
                    {
                        std::thread::sleep(remaining);
                    }
                    authorize()?;
                    mark_mutated();
                    let (started, next_obs) =
                        backend.command_step(&target, &limits, preparation.end)?;
                    due = started + step_period;
                    next_obs
                }
            };
            obs = step_obs;
        }
    })();

    backend.on_windows(&confirmations);
    result.map_err(|error| {
        let diag = backend.format_diagnostic(&obs);
        let suffix = if diag.is_empty() {
            String::new()
        } else {
            format!("; {diag}")
        };
        io::Error::new(
            error.kind(),
            format!(
                "{error} during {} at sample {} ns, step {}{suffix}",
                phase.diagnostic_label(),
                obs.latest_ns,
                obs.step,
            ),
        )
    })?;

    let (batch, state) = backend.finalize_handoff(&obs, &target)?;
    commit(batch, state, &mut |valid_through| {
        backend.retag_writer(valid_through)
    })
}

pub(crate) struct ActuationSlot<B: Device>(Option<Box<dyn BodyActuation<B>>>);

impl<B: Device> ActuationSlot<B> {
    pub(crate) fn none() -> Self {
        Self(None)
    }

    pub(crate) fn some(actuation: Box<dyn BodyActuation<B>>) -> Self {
        Self(Some(actuation))
    }

    pub(crate) fn as_ref(&self) -> Option<&dyn BodyActuation<B>> {
        self.0.as_deref()
    }

    pub(crate) fn select_mode(
        &self,
        body: &mut B,
        mode: Option<&str>,
        end: Instant,
    ) -> io::Result<()> {
        if let Some(actuation) = &self.0 {
            actuation.select_mode(body, mode, end)?;
        }
        Ok(())
    }

    pub(crate) fn prepare_actuation(
        &self,
        body: &mut B,
        transaction: Transaction,
        end: Instant,
        phase: ActuationPhase,
    ) -> io::Result<()> {
        self.0.as_ref().map_or_else(
            || Err(io::ErrorKind::Unsupported.into()),
            |actuation| actuation.prepare_actuation(body, transaction, end, phase),
        )
    }
}

pub(crate) struct PoweredHandoffContext<'a> {
    pub(crate) prior: &'a Owner,
    pub(crate) linked: Option<api::LocomotionPredecessor>,
}

impl<'a> PoweredHandoffContext<'a> {
    pub(crate) fn new(prior: &'a Owner, linked: Option<api::LocomotionPredecessor>) -> Self {
        Self { prior, linked }
    }
}

impl Record {
    pub(crate) fn transfer_powered_occupancy(&self, receipt: &Outcome) -> io::Result<()> {
        let mut db = self.db.lock().unwrap();
        let tx = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
        Self::write_powered_transfer(&tx, receipt)?;
        tx.commit().map_err(io::Error::other)?;
        self.waiters.changed();
        Ok(())
    }
}

impl<B: Device> Core<B> {
    pub(crate) fn powered_handoff_ready(
        &self,
        admitting: bool,
        phase: api::ManualLocomotionPhase,
        device_generation: u64,
    ) -> Option<bool> {
        let actuation = self.body_actuation.as_ref()?;
        if admitting && phase == api::ManualLocomotionPhase::Supporting {
            self.powered_source_ready(actuation, device_generation).ok()
        } else {
            Some(false)
        }
    }

    fn powered_source_ready(
        &self,
        actuation: &dyn BodyActuation<B>,
        generation: u64,
    ) -> io::Result<bool> {
        let body = self.binding.config.body();
        actuation.powered_source_ready(
            &self.revoke,
            generation,
            body.stopped_velocity_rad_per_s,
            body.max_feedback_age,
        )
    }

    pub(crate) fn wait_powered_source(
        &self,
        successor: &Owner,
        predecessor: api::LocomotionPredecessor,
        connection: &UnixStream,
        end: Instant,
    ) -> io::Result<()> {
        let actuation = self
            .body_actuation
            .as_ref()
            .ok_or_else(|| invalid("powered handoff requires a body actuation backend"))?;
        loop {
            Connection::require_open(connection)?;
            {
                let gate = self.gate.lock().unwrap();
                let Gate::Open(old) = &gate.phase else {
                    return Err(invalid("powered handoff requires a live predecessor"));
                };
                if !gate.admitting
                    || Instant::now() >= end
                    || !old.live()
                    || old.grant != predecessor.grant
                    || old.device != Some(predecessor.device_generation)
                    || old.source == successor.source
                {
                    return Err(invalid(
                        "powered handoff source did not produce fresh stopped feedback",
                    ));
                }
            }
            if self.powered_source_ready(actuation, predecessor.device_generation)? {
                return Ok(());
            }
            std::thread::sleep(
                Duration::from_millis(2).min(end.saturating_duration_since(Instant::now())),
            );
        }
    }

    pub(crate) fn reserve_powered_handoff(
        &self,
        next: &Owner,
        predecessor: api::LocomotionPredecessor,
        end: Instant,
    ) -> io::Result<Owner> {
        if self.body_actuation.as_ref().is_none() {
            return Err(invalid("powered handoff requires a body actuation backend"));
        }
        let mut gate = self.gate.lock().unwrap();
        let Gate::Open(old) = &gate.phase else {
            return Err(invalid("powered handoff requires a live predecessor"));
        };
        let supported = old
            .scheduler
            .as_ref()
            .and_then(|scheduler| scheduler.manual_sample())
            .is_some_and(|sample| sample.phase == api::ManualLocomotionPhase::Supporting);
        if !gate.admitting
            || gate.reset_reserved
            || gate.powered_handoff.is_some()
            || Instant::now() >= end
            || !old.live()
            || !supported
            || old.grant != predecessor.grant
            || old.device != Some(predecessor.device_generation)
            || old.source == next.source
            || old.principal.is_none()
            || old.principal != next.principal
            || old.scope.ids() != next.scope.ids()
        {
            return Err(invalid(
                "powered handoff requires the original supporting writer and successor scope",
            ));
        }
        let old = old.clone();
        // Quiesce new predecessor device I/O and real-time ticks while the receiving
        // policy qualifies, keeping the grant Open and live so any pre-retag failure
        // rolls back without cutting torque on an upright robot.
        if let Some(expiration) = &old.expiration {
            expiration.pause_device_io();
        }
        if let Some(stream) = &old.scheduler {
            stream.pause_for_handoff();
        }
        gate.powered_handoff = Some(crate::grant::PoweredHandoffReservation::new(
            old.grant, next.grant,
        ));
        Ok(old)
    }

    pub(crate) fn acquire_powered_handoff<'a>(
        &'a self,
        ordinary: &mut B,
        prepared: &mut PreparedAcquisition,
        handoff: &PoweredHandoffContext<'_>,
        connection: Connection<'_>,
        admission_end: &mut Instant,
        handoff_mutated: &mut bool,
    ) -> io::Result<PreparedDevice<'a>> {
        let end = prepared.end;
        let mode = prepared.mode.as_str();
        let owner = &mut prepared.owner;
        let prior = handoff.prior;
        let linked = handoff.linked;
        let grant = owner.grant;
        let actuation = self
            .body_actuation
            .as_ref()
            .ok_or_else(|| invalid("powered handoff requires a body actuation backend"))?;
        let tracking = self.binding.config.modes[owner.mode]
            .tracking()
            .ok_or_else(|| invalid("powered handoff requires a receiving policy"))?;
        let original_end = prior
            .authorized_until()
            .and_then(|time| self.instant_at(time))
            .ok_or_else(|| invalid("powered handoff lost the original deadline"))?;
        let started = Instant::now();
        let startup_end = started + tracking.startup_timeout;
        let preparation_end = end.min(original_end).min(startup_end);
        let stage_error = |stage: &str, error: io::Error| {
            let remaining_us =
                |deadline: Instant| deadline.saturating_duration_since(started).as_micros();
            io::Error::new(
                error.kind(),
                format!(
                    "Powered handoff {stage}: {error}. Preparation budgets at entry: request {} us, predecessor {} us, mode {} us; elapsed {} us",
                    remaining_us(end),
                    remaining_us(original_end),
                    remaining_us(startup_end),
                    started.elapsed().as_micros()
                ),
            )
        };
        *admission_end = preparation_end;
        let check_transfer_gate = |gate: &crate::grant::GateState| -> io::Result<()> {
            if !gate.admitting
                || !gate.powered_handoff_active(prior.grant, grant)
                || !matches!(&gate.phase, Gate::Open(current) if current.same_generation(prior))
            {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            if Instant::now() >= preparation_end {
                return Err(io::ErrorKind::TimedOut.into());
            }
            Ok(())
        };
        let transfer_gate = || check_transfer_gate(&self.gate.lock().unwrap());
        let peers_open = || -> io::Result<()> {
            Connection::require_open(connection.socket)?;
            let peer = prior
                .expiration
                .as_ref()
                .and_then(|expiration| expiration.peer.get())
                .ok_or_else(|| invalid("powered handoff lost original connection"))?;
            Connection::require_open(peer)
        };
        let authorize = || {
            transfer_gate()?;
            peers_open()
        };
        let body = self.binding.config.body();
        let preparation = PoweredHandoffPreparation {
            predecessor_generation: prior.device.unwrap(),
            next_mode: mode.to_owned(),
            axes: tracking
                .policy
                .evaluator
                .powered_entry()
                .ok_or_else(|| invalid("receiving policy has no qualified powered entry"))?,
            stopped_velocity_rad_per_s: body.stopped_velocity_rad_per_s,
            feedback_limit_margin_rad: body.feedback_limit_margin_rad,
            stop_confirmation: body.stop_confirmation,
            end: preparation_end,
        };
        let mutated = Cell::new(false);
        let mark_mutated = || mutated.set(true);
        let mut prepared = None;
        let generation_result = actuation.prepare_powered_handoff(
            ordinary,
            &preparation,
            &authorize,
            &mark_mutated,
            &mut |batch, state, retag| {
                let (tracking, body) =
                    crate::device::prepare_body(self, owner, Some(state), || Ok(batch)).map_err(
                        |error| {
                            io::Error::new(
                                error.kind(),
                                format!("receiving policy qualification: {error}"),
                            )
                        },
                    )?;
                let qualified = body
                    .as_ref()
                    .ok_or_else(|| invalid("powered handoff requires qualified body feedback"))?;
                // Verify gate, peer liveness, and feedback availability before running
                // blocking multi-bus serial retag without holding Core.gate or BodyFeedback.
                transfer_gate()?;
                peers_open()?;
                if qualified.lock_available().is_err() {
                    return Err(invalid(
                        "powered handoff body feedback expired before retag",
                    ));
                }
                mark_mutated();
                let generation = retag(qualified.valid_through)?;
                // Physical transfer succeeded on hardware: record `owner.device`
                // immediately and transition the gate to Opening(owner) under one lock
                // so any post-retag failure triggers InterruptedHandoff protection.
                owner.device = Some(generation);
                owner.powered_from = linked;
                let post_check = {
                    let mut gate = self.gate.lock().unwrap();
                    let gate_ok = check_transfer_gate(&gate);
                    if let Some(stream) = &prior.scheduler {
                        stream.close();
                    }
                    if let Some(timer) = &prior.expiration {
                        timer.cancel();
                    }
                    gate.last_handback = None;
                    gate.resetting.set_handback_authority(None);
                    gate.powered_handoff = None;
                    gate.phase = Gate::Opening(owner.clone());
                    gate_ok.and_then(|()| {
                        peers_open()?;
                        let _feedback = qualified.lock_available()?;
                        Ok(())
                    })
                };
                post_check?;
                prepared = Some((tracking, body));
                Ok(generation)
            },
        );
        *handoff_mutated = mutated.get();
        let generation =
            generation_result.map_err(|error| stage_error("preparation and transfer", error))?;
        let (prepared_tracking, body) = prepared
            .ok_or_else(|| invalid("powered handoff returned without qualifying the receiver"))?;
        self.record.transfer_powered_occupancy(
            &owner
                .powered_transfer()
                .expect("retagged powered successor"),
        )?;
        owner.scheduler.as_ref().unwrap().confirm_enable();
        Ok((
            Acquired {
                generation,
                fence: None,
                qualification_error: None,
            },
            prepared_tracking,
            body,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_hardware_sdk::joint;
    use onboard_robot_control_sdk::{MotionStage, PolicyObservation, PolicyState};
    use std::sync::{Arc, atomic::AtomicBool};

    struct DummyPolicyState;
    impl PolicyState for DummyPolicyState {
        fn advance(
            &mut self,
            _observation: PolicyObservation<'_>,
            _snapshot: &mut [f64],
        ) -> io::Result<MotionStage> {
            Ok(MotionStage::Actor)
        }
    }

    #[test]
    fn smoothstep_trajectory_enforces_exact_step_bound_for_0_4_rad_and_rejects_infeasible_budget() {
        let period = Duration::from_millis(20);
        let traj = SmoothstepTrajectory::plan(
            vec![0.0],
            vec![0.4],
            vec![0.0],
            vec![0.4],
            period,
            Duration::from_secs(3),
        )
        .expect("0.4 rad ramp should fit inside 3s budget");
        assert!(traj.steps() >= 15, "steps={}", traj.steps());
        let mut prev = traj.nominal_target(0, traj.weight(0));
        let mut max_step = 0.0_f64;
        for step in 1..=traj.steps() {
            let next = traj.nominal_target(0, traj.weight(step));
            max_step = max_step.max((next - prev).abs());
            prev = next;
        }
        assert!(
            max_step <= HANDOFF_MAX_STEP_RAD + 1e-12,
            "max discrete step {max_step} exceeded {HANDOFF_MAX_STEP_RAD}"
        );
        assert!((prev - 0.4).abs() < 1e-12);

        // Infeasible budget must be rejected rather than silently clamped.
        let err = SmoothstepTrajectory::plan(
            vec![0.0],
            vec![2.0],
            vec![0.0],
            vec![2.0],
            period,
            Duration::from_millis(100),
        )
        .expect_err("infeasible budget must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    struct DeterministicBackend {
        step_period: Duration,
        delay_steps: u64,
        source_targets: Vec<f64>,
        position: Vec<f64>,
        velocity: Vec<f64>,
        step: u64,
        clock_ns: u64,
        events: Vec<String>,
        commanded_targets: Vec<Vec<f64>>,
        mode_activated_before_receiver_confirm: bool,
        receiving_mode_active: bool,
    }

    impl DeterministicBackend {
        fn new(step_period: Duration, delay_steps: u64) -> Self {
            Self {
                step_period,
                delay_steps,
                source_targets: vec![0.0, 0.1],
                position: vec![0.0, 0.1],
                velocity: vec![0.0, 0.0],
                step: 0,
                clock_ns: 0,
                events: Vec::new(),
                commanded_targets: Vec::new(),
                mode_activated_before_receiver_confirm: false,
                receiving_mode_active: false,
            }
        }

        fn make_obs(&self) -> HandoffObservation {
            HandoffObservation {
                positions_rad: self.position.clone(),
                velocities_rad_per_s: self.velocity.clone(),
                secondary_positions_rad: None,
                secondary_velocities_rad_per_s: None,
                earliest_ns: self.clock_ns,
                latest_ns: self.clock_ns,
                observed_at: Instant::now(),
                step: self.step,
            }
        }
    }

    impl PoweredHandoffBackend for DeterministicBackend {
        fn step_period(&self) -> Duration {
            self.step_period
        }

        fn initial_state(&mut self, _end: Instant) -> io::Result<(Vec<f64>, HandoffObservation)> {
            Ok((self.source_targets.clone(), self.make_obs()))
        }

        fn settle_source_step(
            &mut self,
            _source_targets_rad: &[f64],
            _limits_rad: &[[f64; 2]],
            _end: Instant,
            _mark_mutated: &dyn Fn(),
        ) -> io::Result<(Instant, HandoffObservation)> {
            let started = Instant::now();
            self.step += 1;
            self.clock_ns += self.step_period.as_nanos() as u64;
            Ok((started, self.make_obs()))
        }

        fn command_step(
            &mut self,
            targets_rad: &[f64],
            _limits_rad: &[[f64; 2]],
            _end: Instant,
        ) -> io::Result<(Instant, HandoffObservation)> {
            let started = Instant::now();
            self.commanded_targets.push(targets_rad.to_vec());
            let dt = self.step_period.as_secs_f64();
            for (i, &target) in targets_rad.iter().enumerate() {
                let prev = self.position[i];
                let next = prev + 0.5 * (target - prev);
                self.velocity[i] = (next - prev) / dt;
                self.position[i] = next;
            }
            self.step += 1;
            self.clock_ns += self.step_period.as_nanos() as u64;
            Ok((started, self.make_obs()))
        }

        fn activate_receiving_mode(&mut self, next_mode: &str, _end: Instant) -> io::Result<u64> {
            self.receiving_mode_active = true;
            self.events.push(format!("activate:{next_mode}"));
            Ok(self.delay_steps)
        }

        fn finalize_handoff(
            &mut self,
            _final_obs: &HandoffObservation,
            _final_targets_rad: &[f64],
        ) -> io::Result<(joint::Batch, Box<dyn PolicyState>)> {
            self.mode_activated_before_receiver_confirm = self.receiving_mode_active;
            self.events.push("finalize".into());
            let now = Instant::now();
            let binding = Arc::new(joint::Binding {
                joints: vec![
                    joint::Joint {
                        id: 1,
                        name: "j1".into(),
                        position_limits_rad: Some([-1.0, 1.0]),
                        identified: true,
                    },
                    joint::Joint {
                        id: 2,
                        name: "j2".into(),
                        position_limits_rad: Some([-1.0, 1.0]),
                        identified: true,
                    },
                ],
            });
            let batch = joint::Batch {
                binding,
                started_at: now,
                finished_at: now,
                synchronized: true,
                samples: vec![],
            };
            Ok((batch, Box::new(DummyPolicyState)))
        }

        fn retag_writer(&mut self, _valid_through: Instant) -> io::Result<u64> {
            self.events.push("retag".into());
            Ok(42)
        }

        fn on_windows(&mut self, windows: &[HandoffWindowRecord]) {
            for w in windows {
                self.events.push(format!("window:{}", w.phase));
            }
        }
    }

    #[test]
    fn unified_handoff_is_deterministic_and_activates_receiving_mode_before_receiver_confirm() {
        let make_prep = || PoweredHandoffPreparation {
            predecessor_generation: 7,
            next_mode: "bipedal_walk".into(),
            axes: vec![
                api::PoweredEntryAxis {
                    joint: "j1".into(),
                    position_rad: 0.25,
                    hold_target_rad: 0.25,
                    limits_rad: [-1.0, 1.0],
                    tolerance_rad: 0.02,
                },
                api::PoweredEntryAxis {
                    joint: "j2".into(),
                    position_rad: -0.15,
                    hold_target_rad: -0.15,
                    limits_rad: [-1.0, 1.0],
                    tolerance_rad: 0.02,
                },
            ],
            stopped_velocity_rad_per_s: 0.5,
            feedback_limit_margin_rad: 0.02,
            stop_confirmation: BodyStopConfirmation {
                minimum_duration: Duration::from_millis(40),
                max_sample_gap: Duration::from_millis(200),
                cancel_settlement_max_wait: None,
            },
            end: Instant::now() + Duration::from_secs(5),
        };

        let mut backend_a = DeterministicBackend::new(Duration::from_millis(20), 2);
        let mut backend_b = DeterministicBackend::new(Duration::from_millis(20), 2);

        let run_one = |backend: &mut DeterministicBackend| {
            let prep = make_prep();
            let mutated = AtomicBool::new(false);
            let mut commit_fn =
                |_: joint::Batch,
                 _: Box<dyn PolicyState>,
                 retag: &mut dyn FnMut(Instant) -> io::Result<u64>| {
                    retag(Instant::now() + Duration::from_secs(1))
                };
            let generation = run_powered_handoff(
                backend,
                &prep,
                &|| Ok(()),
                &|| mutated.store(true, std::sync::atomic::Ordering::Release),
                &mut commit_fn,
            )
            .expect("unified powered handoff should succeed");
            assert_eq!(generation, 42);
            assert!(mutated.load(std::sync::atomic::Ordering::Acquire));
        };

        run_one(&mut backend_a);
        run_one(&mut backend_b);

        // Verify exact event ordering: receiving mode activated BEFORE ReceiverConfirm completes,
        // and all 3 confirmation windows (`source`, `entry`, `receiver`) completed.
        assert!(backend_a.mode_activated_before_receiver_confirm);
        assert_eq!(
            backend_a.events,
            vec![
                "activate:bipedal_walk",
                "window:source",
                "window:entry",
                "window:receiver",
                "finalize",
                "retag",
            ]
        );
        // Identical observable feedback sequences produce bit-for-bit identical commands and events.
        assert_eq!(backend_a.events, backend_b.events);
        assert_eq!(backend_a.commanded_targets, backend_b.commanded_targets);
        // Verify every consecutive commanded step stayed strictly <= HANDOFF_MAX_STEP_RAD.
        let mut prev = vec![0.0, 0.1];
        for step in &backend_a.commanded_targets {
            for (p, n) in prev.iter().zip(step) {
                assert!(
                    (n - p).abs() <= HANDOFF_MAX_STEP_RAD + 1e-12,
                    "step increment {} exceeded {}",
                    (n - p).abs(),
                    HANDOFF_MAX_STEP_RAD
                );
            }
            prev = step.clone();
        }
    }

    #[test]
    fn unified_handoff_enforces_secondary_channel_in_entry_and_receiver_but_not_source_backlash() {
        struct DualChannelBackend {
            step: u64,
            clock_ns: u64,
            pos: f64,
            sec_vel: f64,
            activated: bool,
        }
        impl DualChannelBackend {
            fn obs(&self) -> HandoffObservation {
                HandoffObservation {
                    positions_rad: vec![self.pos],
                    velocities_rad_per_s: vec![0.0],
                    secondary_positions_rad: Some(vec![self.pos]),
                    secondary_velocities_rad_per_s: Some(vec![self.sec_vel]),
                    earliest_ns: self.clock_ns,
                    latest_ns: self.clock_ns,
                    observed_at: Instant::now(),
                    step: self.step,
                }
            }
        }
        impl PoweredHandoffBackend for DualChannelBackend {
            fn step_period(&self) -> Duration {
                Duration::from_millis(5)
            }
            fn initial_state(
                &mut self,
                _end: Instant,
            ) -> io::Result<(Vec<f64>, HandoffObservation)> {
                Ok((vec![0.0], self.obs()))
            }
            fn settle_source_step(
                &mut self,
                _: &[f64],
                _: &[[f64; 2]],
                _: Instant,
                _: &dyn Fn(),
            ) -> io::Result<(Instant, HandoffObservation)> {
                self.step += 1;
                self.clock_ns += 5_000_000;
                Ok((Instant::now(), self.obs()))
            }
            fn command_step(
                &mut self,
                targets: &[f64],
                _: &[[f64; 2]],
                _: Instant,
            ) -> io::Result<(Instant, HandoffObservation)> {
                self.step += 1;
                self.clock_ns += 5_000_000;
                self.pos = targets[0];
                // Secondary backlash chatter persists until receiving ramp reaches target;
                // once settled at target, secondary speed drops to 0.
                if (self.pos - 0.1).abs() < 1e-3 {
                    self.sec_vel = 0.0;
                }
                Ok((Instant::now(), self.obs()))
            }
            fn activate_receiving_mode(&mut self, _: &str, _: Instant) -> io::Result<u64> {
                self.activated = true;
                Ok(0)
            }
            fn finalize_handoff(
                &mut self,
                _: &HandoffObservation,
                _: &[f64],
            ) -> io::Result<(
                onboard_hardware_sdk::joint::Batch,
                Box<dyn onboard_robot_control_sdk::PolicyState>,
            )> {
                let now = Instant::now();
                let binding = Arc::new(joint::Binding {
                    joints: vec![joint::Joint {
                        id: 1,
                        name: "hip".into(),
                        position_limits_rad: Some([-1.0, 1.0]),
                        identified: true,
                    }],
                });
                Ok((
                    joint::Batch {
                        binding,
                        started_at: now,
                        finished_at: now,
                        synchronized: true,
                        samples: Vec::new(),
                    },
                    Box::new(DummyPolicyState),
                ))
            }
            fn retag_writer(&mut self, _: Instant) -> io::Result<u64> {
                Ok(77)
            }
        }

        let prep = PoweredHandoffPreparation {
            predecessor_generation: 1,
            next_mode: "bipedal_walk".into(),
            axes: vec![api::PoweredEntryAxis {
                joint: "hip".into(),
                position_rad: 0.1,
                hold_target_rad: 0.1,
                limits_rad: [-1.0, 1.0],
                tolerance_rad: 0.02,
            }],
            stopped_velocity_rad_per_s: 0.3,
            feedback_limit_margin_rad: 0.05,
            stop_confirmation: BodyStopConfirmation {
                minimum_duration: Duration::from_millis(10),
                max_sample_gap: Duration::from_millis(200),
                cancel_settlement_max_wait: None,
            },
            end: Instant::now() + Duration::from_secs(3),
        };
        let mut backend = DualChannelBackend {
            step: 0,
            clock_ns: 0,
            pos: 0.0,
            sec_vel: 1.5, // Backlash chatter > 0.3 during predecessor hold
            activated: false,
        };
        let mut commit_fn =
            |_: onboard_hardware_sdk::joint::Batch,
             _: Box<dyn onboard_robot_control_sdk::PolicyState>,
             retag: &mut dyn FnMut(Instant) -> io::Result<u64>| {
                retag(Instant::now() + Duration::from_secs(1))
            };
        let generation = run_powered_handoff(&mut backend, &prep, &|| Ok(()), &|| {}, &mut commit_fn)
            .expect("dual-channel handoff must advance past SourceSettling backlash chatter and verify both channels before commit");
        assert_eq!(generation, 77);
        assert!(backend.activated);
        assert_eq!(backend.sec_vel, 0.0);
    }
}
