# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""First-principles sampled-PD DC motor and load-dependent friction model for MuJoCo."""

from dataclasses import dataclass, replace
from math import isclose, isfinite, pi
import mujoco
import numpy as np


_COUNTS_PER_RAD = 4096.0 / (2.0 * pi)
_ENCODER_MIN = -32768
_ENCODER_MAX = 32767
_PWM_MAX = 1000
_P_SHIFT_DIV = 4
_D_SHIFT_DIV = 8
STIFF_SOLREF = (-5.0e4, -2.0e2)
STIFF_SOLIMP = (0.99, 0.9999, 0.001, 0.5, 2.0)

_REQUIRED_PARAMETERS = frozenset({
    "R",
    "alpha",
    "armature",
    "dtheta_stribeck",
    "friction_base",
    "friction_stribeck",
    "friction_viscous",
    "kt",
    "load_friction_external",
    "load_friction_external_stribeck",
    "load_friction_motor",
    "load_friction_motor_stribeck",
})
_OPTIONAL_PARAMETERS = frozenset({
    "actuator",
    "control_law",
    "d_period_seconds",
    "deadzone_counts",
    "model",
    "startup_pwm_counts",
})
_ALLOWED_PARAMETERS = _REQUIRED_PARAMETERS | _OPTIONAL_PARAMETERS


def _finite_number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"Actuator parameter {name!r} must be a finite number")
    return float(value)


def _nonnegative_number(name: str, value) -> float:
    number = _finite_number(name, value)
    if number < 0.0:
        raise ValueError(f"Actuator parameter {name!r} must be nonnegative")
    return number


def _positive_number(name: str, value) -> float:
    number = _finite_number(name, value)
    if number <= 0.0:
        raise ValueError(f"Actuator parameter {name!r} must be positive")
    return number


def _whole_gain_step(name: str, value, upper: int) -> int:
    number = _finite_number(name, value)
    rounded = round(number)
    if not isclose(number, rounded, rel_tol=0.0, abs_tol=1e-9) or not 0 <= rounded <= upper:
        raise ValueError(f"Actuator setting {name!r} must be an integer in 0..={upper}")
    return int(rounded)


def _wrap_i32(values: np.ndarray) -> np.ndarray:
    return ((values + (1 << 31)) % (1 << 32)) - (1 << 31)


def _trunc_div(values: np.ndarray, divisor: int) -> np.ndarray:
    return np.where(values < 0, -((-values) // divisor), values // divisor)


def _deadzone_counts(target_rad: np.ndarray, position_rad: np.ndarray, deadzone: int) -> np.ndarray:
    raw = (
        np.clip(np.rint(target_rad * _COUNTS_PER_RAD), _ENCODER_MIN, _ENCODER_MAX).astype(np.int64)
        - np.clip(np.rint(position_rad * _COUNTS_PER_RAD), _ENCODER_MIN, _ENCODER_MAX).astype(np.int64)
    )
    if deadzone <= 0:
        return raw
    return np.where(np.abs(raw) <= deadzone, 0, raw - np.sign(raw) * deadzone)


def _derivative_steps(period_s: float, dt: float) -> int:
    if not isfinite(period_s) or period_s <= 0.0 or not isfinite(dt) or dt <= 0.0:
        raise ValueError("Derivative sampling period and physics timestep must be positive")
    ratio = period_s / dt
    steps = round(ratio)
    if steps < 1 or not isclose(ratio, steps, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Derivative period {period_s}s must be a positive multiple of dt={dt}s")
    return int(steps)


@dataclass(frozen=True, slots=True)
class ActuatorParameters:
    """Identified electromechanical and friction constants for one joint family."""

    resistance_ohm: float
    torque_constant_nm_per_a: float
    armature_kg_m2: float
    friction_base_nm: float
    friction_stribeck_nm: float
    friction_viscous_nm_s_per_rad: float
    load_friction_motor: float
    load_friction_external: float
    load_friction_motor_stribeck: float
    load_friction_external_stribeck: float
    stribeck_velocity_rad_s: float
    stribeck_exponent: float
    supply_voltage_v: float = 6.0
    kp_gain: float = 32.0
    kd_gain: float = 0.0
    d_period_seconds: float = 0.01
    deadzone_counts: int = 0
    startup_pwm_counts: int = 0

    def nominal_stall_torque_nm(self) -> float:
        return self.supply_voltage_v * self.torque_constant_nm_per_a / self.resistance_ohm

    def extra_inertia(self) -> float:
        return self.armature_kg_m2

    def friction_budget(
        self,
        motor_torque: np.ndarray,
        external_torque: np.ndarray,
        velocity: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        stribeck = np.exp(-np.power(np.abs(velocity / self.stribeck_velocity_rad_s), self.stribeck_exponent))
        load_base = np.abs(
            external_torque * self.load_friction_external
            - motor_torque * self.load_friction_motor
        )
        load_stribeck = np.abs(
            external_torque * self.load_friction_external_stribeck
            - motor_torque * self.load_friction_motor_stribeck
        )
        frictionloss = (
            self.friction_base_nm
            + load_base
            + self.friction_stribeck_nm * stribeck
            + load_stribeck * stribeck
        )
        return frictionloss, self.friction_viscous_nm_s_per_rad


@dataclass(frozen=True, slots=True)
class JointFeedback:
    joint_names: tuple[str, ...]
    motor_position: np.ndarray
    motor_velocity: np.ndarray
    encoder_position: np.ndarray
    encoder_velocity: np.ndarray


@dataclass(frozen=True, slots=True)
class ElectricalTelemetry:
    voltage_v: np.ndarray
    current_a: np.ndarray
    motor_torque_nm: np.ndarray


def load_actuator_parameters(data: dict) -> ActuatorParameters:
    """Validate and construct actuator parameters from a neutral parameter dictionary."""
    if not isinstance(data, dict):
        raise ValueError("Actuator parameters must be a JSON object")
    missing = _REQUIRED_PARAMETERS - data.keys()
    if missing:
        raise ValueError(f"Missing required actuator parameters: {sorted(missing)}")
    unknown = data.keys() - _ALLOWED_PARAMETERS
    if unknown:
        raise ValueError(f"Unsupported actuator parameters: {sorted(unknown)}")
    actuator_name = data.get("actuator", "sampled_pd_motor")
    if actuator_name != "sampled_pd_motor":
        raise ValueError(f"Unsupported actuator family: {actuator_name!r}")
    control_law = data.get("control_law", "sampled_pd_v1")
    if control_law != "sampled_pd_v1":
        raise ValueError(f"Unsupported actuator control law: {control_law!r}")
    model_kind = data.get("model", "stribeck_load_v1")
    if model_kind != "stribeck_load_v1":
        raise ValueError(f"Unsupported actuator friction model: {model_kind!r}")

    resistance = _positive_number("R", data["R"])
    kt = _positive_number("kt", data["kt"])
    stribeck_v = _positive_number("dtheta_stribeck", data["dtheta_stribeck"])
    alpha = _positive_number("alpha", data["alpha"])
    d_period = _positive_number("d_period_seconds", data.get("d_period_seconds", 0.01))
    deadzone = _whole_gain_step("deadzone_counts", data.get("deadzone_counts", 0), 255)
    startup_pwm_counts = _whole_gain_step(
        "startup_pwm_counts", data.get("startup_pwm_counts", 0), 254
    )

    return ActuatorParameters(
        resistance_ohm=resistance,
        torque_constant_nm_per_a=kt,
        armature_kg_m2=_nonnegative_number("armature", data["armature"]),
        friction_base_nm=_nonnegative_number("friction_base", data["friction_base"]),
        friction_stribeck_nm=_nonnegative_number("friction_stribeck", data["friction_stribeck"]),
        friction_viscous_nm_s_per_rad=_nonnegative_number("friction_viscous", data["friction_viscous"]),
        load_friction_motor=_nonnegative_number("load_friction_motor", data["load_friction_motor"]),
        load_friction_external=_nonnegative_number("load_friction_external", data["load_friction_external"]),
        load_friction_motor_stribeck=_nonnegative_number(
            "load_friction_motor_stribeck", data["load_friction_motor_stribeck"]
        ),
        load_friction_external_stribeck=_nonnegative_number(
            "load_friction_external_stribeck", data["load_friction_external_stribeck"]
        ),
        stribeck_velocity_rad_s=stribeck_v,
        stribeck_exponent=alpha,
        d_period_seconds=d_period,
        deadzone_counts=deadzone,
        startup_pwm_counts=startup_pwm_counts,
    )


def configure_actuator(
    params: ActuatorParameters,
    *,
    vin: float | None = None,
    kp_gain: float | None = None,
    kd_gain: float | None = None,
    d_period_seconds: float | None = None,
    deadzone_counts: int | None = None,
    startup_pwm_counts: int | None = None,
) -> ActuatorParameters:
    """Return a configured copy of the actuator parameters for a simulation mode."""
    changes = {}
    if vin is not None:
        changes["supply_voltage_v"] = _positive_number("vin", vin)
    if kp_gain is not None:
        changes["kp_gain"] = float(_whole_gain_step("kp_gain", kp_gain, 254))
    if kd_gain is not None:
        changes["kd_gain"] = float(_whole_gain_step("kd_gain", kd_gain, 254))
    if d_period_seconds is not None:
        changes["d_period_seconds"] = _positive_number("d_period_seconds", d_period_seconds)
    if deadzone_counts is not None:
        changes["deadzone_counts"] = _whole_gain_step("deadzone_counts", deadzone_counts, 255)
    if startup_pwm_counts is not None:
        changes["startup_pwm_counts"] = _whole_gain_step("startup_pwm_counts", startup_pwm_counts, 254)
    return replace(params, **changes)


class MujocoDrive:
    """Apply sampled-PD DC motor torque and dynamic friction to MuJoCo hinge joints."""

    def __init__(
        self,
        params: ActuatorParameters,
        joint_names: tuple[str, ...],
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        backlash_joints: dict[str, str] | None = None,
        stiff_frictionloss: bool = True,
    ):
        self._params = params
        self.joint_names = tuple(joint_names)
        self._model = model
        self._data = data
        self._count = len(self.joint_names)
        self._kp_base = round(self._params.kp_gain)
        self._kd_base = round(self._params.kd_gain)
        self._kp_gain = self._kp_base
        self._kd_gain = self._kd_base

        self._qpos_ids = np.empty(self._count, dtype=np.int64)
        self._dof_ids = np.empty(self._count, dtype=np.int64)
        self._ctrl_ids = np.empty(self._count, dtype=np.int64)
        backlash_map = backlash_joints or {}
        self._backlash_qpos = np.full(self._count, -1, dtype=np.int64)
        self._backlash_dof = np.full(self._count, -1, dtype=np.int64)

        for idx, name in enumerate(self.joint_names):
            joint = model.joint(name)
            act = model.actuator(name)
            if (
                int(act.trntype[0]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                or int(act.trnid[0]) != joint.id
                or act.gear[0] != 1.0
                or np.any(act.gear[1:])
                or bool(act.ctrllimited[0])
            ):
                raise ValueError(f"Actuator {name!r} must be a unit-gear torque motor without ctrl limits")
            self._qpos_ids[idx] = model.jnt_qposadr[joint.id]
            self._dof_ids[idx] = model.jnt_dofadr[joint.id]
            self._ctrl_ids[idx] = act.id
            if name in backlash_map:
                passive = model.joint(backlash_map[name])
                self._backlash_qpos[idx] = model.jnt_qposadr[passive.id]
                self._backlash_dof[idx] = model.jnt_dofadr[passive.id]

        self._has_backlash = bool(np.any(self._backlash_qpos >= 0))
        model.dof_armature[self._dof_ids] = self._params.extra_inertia()
        if stiff_frictionloss:
            model.dof_solref[self._dof_ids] = STIFF_SOLREF
            model.dof_solimp[self._dof_ids] = STIFF_SOLIMP

        self._d_steps = _derivative_steps(self._params.d_period_seconds, float(model.opt.timestep))
        self._prev_error: np.ndarray | None = None
        self._diff: np.ndarray | None = None
        self._d_counter = 0
        self._fresh_after_reset = True

    def reset(self) -> None:
        self._prev_error = None
        self._diff = None
        self._d_counter = 0
        self._fresh_after_reset = True

    def set_gains(self, *, kp_gain: int | None = None, kd_gain: int | None = None) -> None:
        kp = self._kp_gain if kp_gain is None else round(_whole_gain_step("kp_gain", kp_gain, 254))
        kd = self._kd_gain if kd_gain is None else round(_whole_gain_step("kd_gain", kd_gain, 254))
        self._kp_gain = kp
        self._kd_gain = kd

    def update_parameters(self, *, kp_gain: int, kd_gain: int, vin: float) -> ActuatorParameters:
        """Update live actuator gains and supply voltage while preserving controller history."""
        updated = configure_actuator(self._params, kp_gain=kp_gain, kd_gain=kd_gain, vin=vin)
        self._params = updated
        self._kp_base = round(updated.kp_gain)
        self._kd_base = round(updated.kd_gain)
        self._kp_gain = self._kp_base
        self._kd_gain = self._kd_base
        stall = updated.nominal_stall_torque_nm()
        self._model.actuator_forcerange[self._ctrl_ids] = (-stall, stall)
        return updated

    def reset_gains(self) -> None:
        self._kp_gain = self._kp_base
        self._kd_gain = self._kd_base

    def read_feedback(self) -> JointFeedback:
        q = self._data.qpos[self._qpos_ids].copy()
        dq = self._data.qvel[self._dof_ids].copy()
        if self._has_backlash:
            enc_q = q.copy()
            enc_dq = dq.copy()
            mask = self._backlash_qpos >= 0
            enc_q[mask] += self._data.qpos[self._backlash_qpos[mask]]
            enc_dq[mask] += self._data.qvel[self._backlash_dof[mask]]
        else:
            enc_q = q
            enc_dq = dq
        return JointFeedback(self.joint_names, q, dq, enc_q, enc_dq)

    def _validate_target(self, target_position: np.ndarray) -> np.ndarray:
        target = np.asarray(target_position, dtype=np.float64)
        if target.shape != (self._count,):
            raise ValueError("Target shape must match configured joint count")
        if not np.isfinite(target).all():
            raise ValueError("Target positions must be finite")
        return target

    def prime_controller(self, *, target_position: np.ndarray) -> None:
        target = self._validate_target(target_position)
        feedback = self.read_feedback()
        self._prev_error = _deadzone_counts(target, feedback.encoder_position, self._params.deadzone_counts)
        self._diff = np.zeros(self._count, dtype=np.int64)
        self._d_counter = 0

    def _compute_voltage(self, target_rad: np.ndarray, encoder_rad: np.ndarray) -> np.ndarray:
        err = _deadzone_counts(target_rad, encoder_rad, self._params.deadzone_counts)
        if self._prev_error is None or self._diff is None:
            self._prev_error = err.copy()
            self._diff = np.zeros_like(err)
            self._d_counter = 0
        else:
            self._d_counter += 1
            if self._d_counter >= self._d_steps:
                self._diff = _wrap_i32(err - self._prev_error)
                self._prev_error = err.copy()
                self._d_counter = 0

        kp = self._kp_gain
        kd = self._kd_gain
        p_term = _trunc_div(_wrap_i32(kp * err), _P_SHIFT_DIV)
        d_term = _trunc_div(_wrap_i32(kd * self._diff), _D_SHIFT_DIV)
        pwm = _wrap_i32(p_term + d_term)
        if self._params.startup_pwm_counts:
            pwm = pwm + np.where(
                pwm > 0,
                self._params.startup_pwm_counts,
                np.where(pwm < 0, -self._params.startup_pwm_counts, 0),
            )
        pwm = np.clip(pwm, -_PWM_MAX, _PWM_MAX)
        duty = pwm.astype(np.float64) / float(_PWM_MAX)
        return self._params.supply_voltage_v * duty

    def _external_torque(self) -> np.ndarray:
        data = self._data
        external = data.qfrc_constraint[self._dof_ids] - data.qfrc_bias[self._dof_ids]
        constraint_type = data.efc_type[: data.nefc]
        if constraint_type.size:
            friction_rows = constraint_type == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
            if np.any(friction_rows):
                dof_ids = data.efc_id[: data.nefc]
                forces = data.efc_force[: data.nefc]
                for idx, dof in enumerate(self._dof_ids):
                    external[idx] -= forces[friction_rows & (dof_ids == dof)].sum()
        return external

    def update(self, target_position: np.ndarray) -> ElectricalTelemetry:
        target = self._validate_target(target_position)
        feedback = self.read_feedback()
        voltage = self._compute_voltage(target, feedback.encoder_position)
        kt = self._params.torque_constant_nm_per_a
        r_ohm = self._params.resistance_ohm
        torque = kt * voltage / r_ohm - (kt * kt * feedback.motor_velocity) / r_ohm

        if self._fresh_after_reset:
            prev_applied = np.zeros(self._count, dtype=np.float64)
            self._fresh_after_reset = False
        else:
            prev_applied = self._data.qfrc_actuator[self._dof_ids]
        external = self._external_torque()
        friction, damping = self._params.friction_budget(prev_applied, external, feedback.motor_velocity)
        self._model.dof_frictionloss[self._dof_ids] = friction
        self._model.dof_damping[self._dof_ids] = damping
        self._data.ctrl[self._ctrl_ids] = torque

        return ElectricalTelemetry(voltage_v=voltage, current_a=torque / kt, motor_torque_nm=torque)
