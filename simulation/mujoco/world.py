# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""The physics owner for a compiled locomotion scene."""

from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
from time import CLOCK_BOOTTIME, clock_gettime_ns, monotonic_ns
from typing import Any

import mujoco
import numpy as np

from .actuator import (
    MujocoDrive,
    STIFF_SOLIMP,
    STIFF_SOLREF,
    configure_actuator,
    load_actuator_parameters,
)
from .gimbal import HeadDrive, add_head_actuators


@dataclass(frozen=True, slots=True)
class Snapshot:
    step: int
    sampled_ns: int
    sampled_at_boottime_ms: int
    time_s: float
    joint_positions_rad: np.ndarray
    joint_velocities_rad_s: np.ndarray
    angular_velocity_rad_s: np.ndarray
    projected_gravity: np.ndarray
    body_position_m: np.ndarray
    root_orientation_wxyz: np.ndarray
    body_velocity_world_m_s: np.ndarray
    forward_world: np.ndarray


@dataclass(frozen=True, slots=True)
class DriveSettings:
    kp: int
    kd: int
    vin: float


class _TargetTracer:
    """Optional bounded ring capturing target latching, substeps, and handoff frames."""

    def __init__(self) -> None:
        self._trace: dict[str, Any] | None = None
        self._cycle: dict[str, Any] | None = None

    @property
    def enabled(self) -> bool:
        return self._trace is not None

    def enable(self, capacity: int) -> None:
        self._trace = {"capacity": capacity, "overflow": False, "cycles": [], "handoff_steps": []}
        self._cycle = None

    def to_json(self) -> str:
        return json.dumps(self._trace, default=np.ndarray.tolist, allow_nan=False)

    def record_handoff_step(self, record: dict[str, Any]) -> None:
        if self._trace is None:
            return
        records = self._trace["handoff_steps"]
        if len(records) >= self._trace["capacity"]:
            self._trace["overflow"] = True
            return
        records.append(record)

    def begin_cycle(
        self,
        transaction: Any,
        step: int,
        time_s: float,
        before: tuple[Any, ...],
        queue_before: list[tuple[Any, np.ndarray]],
        ground_load: dict[str, float],
    ) -> dict[str, Any] | None:
        self._cycle = None
        if self._trace is None:
            return None
        if len(self._trace["cycles"]) == self._trace["capacity"]:
            self._trace["overflow"] = True
            return None
        return {
            "transaction": transaction,
            "latch_step": step,
            "latch_time_s": time_s,
            "before": before,
            "queue_before": queue_before,
            "steps": [],
            "ground_load_at_latch_n": ground_load,
        }

    def finish_cycle(
        self,
        cycle: dict[str, Any] | None,
        receiver: bool,
        target_rad: np.ndarray,
        after: tuple[Any, ...],
        queue_at_latch: list[tuple[Any, np.ndarray]],
    ) -> None:
        if cycle is None or self._trace is None:
            return
        cycle.update(
            actuation="Receiver" if receiver else "Primary",
            target_rad=target_rad,
            after=after,
            queue_at_latch=queue_at_latch,
        )
        self._trace["cycles"].append(cycle)
        self._cycle = cycle

    def record_step(
        self,
        transaction: Any,
        step: int,
        time_s: float,
        source: Any,
        captured_target: np.ndarray,
        settings: tuple[Any, ...],
    ) -> None:
        if self._trace is None or transaction is None:
            return
        cycle = self._cycle
        if cycle is not None and cycle["transaction"] == transaction:
            cycle["steps"].append((step, time_s, source, captured_target, settings))


def _readonly(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


def _add_backlash_joints(
    spec: mujoco.MjSpec,
    joints: tuple[str, ...],
    extra_inertia: float,
    backlash_rad: float,
) -> dict[str, str]:
    backlash_joints: dict[str, str] = {}
    if not backlash_rad:
        return backlash_joints
    for name in joints:
        driven = spec.joint(name)
        driven.damping = np.zeros((3, 1))
        driven.frictionloss = 0.0
        driven.armature = extra_inertia
        driven.solref_friction = list(STIFF_SOLREF)
        driven.solimp_friction = list(STIFF_SOLIMP)
        passive = driven.parent.add_joint(
            name=f"passive_{name}_backlash",
            type=driven.type,
            pos=driven.pos,
            axis=driven.axis,
        )
        passive.limited = True
        passive.range = [-backlash_rad, backlash_rad]
        passive.armature = 0.001
        passive.damping = [0.01, 0.0, 0.0]
        passive.solref_limit = [0.01, 1.0]
        passive.solimp_limit = [0.95, 0.999, 0.0001, 0.5, 2.0]
        backlash_joints[name] = passive.name
    return backlash_joints


def _add_body_actuators(
    spec: mujoco.MjSpec,
    joints: tuple[str, ...],
    force_limit: float,
) -> None:
    for name in joints:
        drive = spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gear=[1, 0, 0, 0, 0, 0],
            forcelimited=True,
            forcerange=[-force_limit, force_limit],
        )
        drive.set_to_motor()


def _add_stand_weld(
    spec: mujoco.MjSpec,
    initial_xyz: tuple[float, float, float],
    initial_quat: tuple[float, float, float, float],
) -> tuple[Any, Any]:
    free_joints = [joint for joint in spec.joints if joint.type == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_joints) != 1:
        raise ValueError("A locomotion scene requires one floating base")
    base = free_joints[0]
    stand = spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1=spec.worldbody.name,
        name2=base.parent.name,
        active=True,
    )
    # The base anchor is its local origin. Its weld pose is expressed
    # in the first body's (world) frame.
    stand.data[:3] = 0
    stand.data[3:6] = initial_xyz
    stand.data[6:10] = initial_quat
    return base, stand


class World:
    """Advance the world on the hardware provider's thread and copy its state."""

    def __init__(
        self,
        spec: mujoco.MjSpec,
        joints: tuple[str, ...],
        home: np.ndarray,
        initial_xyz: tuple[float, float, float],
        initial_quat: tuple[float, float, float, float],
        actuator_parameters: dict[str, Any],
        actuator_settings: dict[str, Any],
        delay_steps: int,
        head_names: tuple[str, ...] = (),
        head_settings: dict[str, Any] | None = None,
        *,
        body_joint_backlash_rad: float = 0.0,
        support_geoms: tuple[str, ...] = (),
    ) -> None:
        self.joints = (*joints, *head_names)
        self._body_axes = slice(len(joints))
        self._head_axes = slice(len(joints), None)
        self._delay_steps = delay_steps
        self._targets: deque[tuple[Any, np.ndarray]] = deque()
        self._tracer = _TargetTracer()

        settings = dict(actuator_settings)
        voltage = settings.pop("vin")
        if voltage is None:
            raise ValueError("The actuator supply voltage must be specified")
        motor = configure_actuator(
            load_actuator_parameters(actuator_parameters), vin=voltage, **settings
        )
        self._motor_template = motor
        self._default_drive_settings = DriveSettings(
            kp=round(motor.kp_gain), kd=round(motor.kd_gain), vin=float(voltage)
        )
        self._drive_settings = self._default_drive_settings
        self._effective_kp = self._drive_settings.kp
        self._effective_kd = self._drive_settings.kd
        self._default_delay_steps = delay_steps

        backlash_joints = _add_backlash_joints(
            spec, joints, motor.extra_inertia(), body_joint_backlash_rad
        )
        _add_body_actuators(spec, joints, motor.nominal_stall_torque_nm())
        parameters = (
            None if head_settings is None else add_head_actuators(spec, head_names, head_settings)
        )
        base, stand = _add_stand_weld(spec, initial_xyz, initial_quat)

        model = self._model = spec.compile()
        self._initial_dof_frictionloss = model.dof_frictionloss.copy()
        self._initial_dof_damping = model.dof_damping.copy()
        self._floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._contact_geoms = {name: model.geom(name).id for name in support_geoms}
        self._active_support_geoms = set(self._contact_geoms.values())
        self._default_ccd_iterations = model.opt.ccd_iterations
        self._default_disable_flags = model.opt.disableflags
        self._stand = model.bind(stand).id
        self._head_drive = None if parameters is None else HeadDrive(parameters, model.opt.timestep)
        if parameters is not None:
            home = np.concatenate((home, parameters[:, 0]))

        data = self._data = mujoco.MjData(model)
        # Check the floating-point integration fields in place. The equality
        # flags are integral. The views share the lifetime of this MjData.
        self._integration_arrays = tuple(
            values
            for values in (
                data.qpos, data.qvel, data.act, data.history, data.qacc_warmstart,
                data.ctrl, data.qfrc_applied, data.xfrc_applied, data.mocap_pos,
                data.mocap_quat, data.userdata, data.plugin_state, data.plastic,
            )
            if values.size
        )
        base_id = model.bind(base).id
        self._body_id = model.jnt_bodyid[base_id]
        root = self._root_qpos = model.jnt_qposadr[base_id]
        ids = [model.joint(name).id for name in self.joints]
        self._actuator_ids = np.array([model.actuator(name).id for name in self.joints])
        self._position_ids = model.jnt_qposadr[ids]
        self._velocity_ids = model.jnt_dofadr[ids]
        self._body_velocity = np.empty(6)
        gravity_norm = np.linalg.norm(model.opt.gravity)
        if not isfinite(gravity_norm) or gravity_norm == 0:
            raise ValueError("The scene requires finite nonzero gravity")
        self._gravity = model.opt.gravity / gravity_norm
        limits = np.where(
            model.jnt_limited[ids, None].astype(bool),
            model.jnt_range[ids],
            np.array([-np.inf, np.inf]),
        )
        low, high = limits.T
        self.joint_limits_rad = limits.tolist()
        if not (np.isfinite(home).all() and np.all((low <= home) & (home <= high))):
            raise ValueError("The initial joint pose is outside the scene limits")

        data.qpos[root : root + 3] = initial_xyz
        data.qpos[root + 3 : root + 7] = initial_quat
        data.qpos[self._position_ids] = home
        self._initial_qpos = data.qpos.copy()
        mujoco.mj_forward(model, data)
        self._has_backlash = bool(backlash_joints)
        self._backlash_joints = backlash_joints
        self._drive = self._new_drive(motor)
        self._body_current_a = np.zeros(len(joints), dtype=np.float64)
        self.prime(home[self._body_axes])
        self._step = 0

    @property
    def timestep(self) -> float:
        return float(self._model.opt.timestep)

    def ground_plane(self, name: str) -> tuple[list[float], list[float]]:
        geometry = self._model.geom(name)
        if geometry.type[0] != mujoco.mjtGeom.mjGEOM_PLANE or geometry.bodyid[0] != 0:
            raise ValueError("The transition ground reference must be a fixed scene plane")
        rotation = self._data.geom_xmat[geometry.id].reshape(3, 3)
        return self._data.geom_xpos[geometry.id].tolist(), rotation[:, 2].tolist()

    def prime(self, body_target_rad: np.ndarray) -> None:
        self._drive.prime_controller(target_position=body_target_rad)
        self._targets.clear()
        if self._delay_steps:
            self._targets.extend([(None, body_target_rad.copy())] * self._delay_steps)

    def _new_drive(self, motor: Any) -> MujocoDrive:
        return MujocoDrive(
            motor,
            self.joints[self._body_axes],
            self._model,
            self._data,
            backlash_joints=self._backlash_joints,
        )

    def select_actuation(
        self,
        settings: dict[str, Any] | None,
        held_target: np.ndarray,
        *,
        preserve_state: bool = False,
    ) -> None:
        if settings is None:
            drive_settings = self._default_drive_settings
            delay = self._default_delay_steps
        else:
            drive_settings = DriveSettings(
                kp=settings["kp_gain"],
                kd=settings["kd_gain"],
                vin=float(settings.get("vin", self._default_drive_settings.vin)),
            )
            delay = settings["delay_steps"]
        if preserve_state:
            # Live powered handoff: update drive parameters in place to preserve
            # derivative error history, previous torque, and in-flight delay pipeline.
            if drive_settings != self._drive_settings:
                self._drive.update_parameters(
                    kp_gain=drive_settings.kp,
                    kd_gain=drive_settings.kd,
                    vin=drive_settings.vin,
                )
                self._drive_settings = drive_settings
            else:
                self._drive.reset_gains()
            self._select_contacts(None if settings is None else settings.get("contacts"))
            self._effective_kp = drive_settings.kp
            self._effective_kd = drive_settings.kd
            self._delay_steps = delay
            if delay == 0:
                self._targets.clear()
            else:
                while len(self._targets) > delay:
                    self._targets.popleft()
                while len(self._targets) < delay:
                    self._targets.append((None, held_target.copy()))
            return

        if drive_settings != self._drive_settings:
            motor = configure_actuator(
                self._motor_template,
                kp_gain=drive_settings.kp,
                kd_gain=drive_settings.kd,
                vin=drive_settings.vin,
            )
            stall = motor.nominal_stall_torque_nm()
            self._model.actuator_forcerange[self._actuator_ids[self._body_axes]] = (-stall, stall)
            self._drive = self._new_drive(motor)
            self._drive_settings = drive_settings
        else:
            self._drive.reset_gains()
        self._select_contacts(None if settings is None else settings.get("contacts"))
        self._effective_kp = drive_settings.kp
        self._effective_kd = drive_settings.kd
        self._delay_steps = delay
        self.prime(held_target)

    def _select_contacts(self, settings: dict[str, Any] | None) -> None:
        model = self._model
        model.opt.ccd_iterations = self._default_ccd_iterations
        model.opt.disableflags = self._default_disable_flags
        support = self._contact_geoms if settings is None else settings["support_geoms"]
        self._active_support_geoms = {self._contact_geoms[name] for name in support}
        if settings is not None:
            model.opt.ccd_iterations = settings["ccd_iterations"]
            multi_ccd = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
            if settings["multi_ccd"]:
                model.opt.disableflags &= ~multi_ccd
            else:
                model.opt.disableflags |= multi_ccd
        if not self._contact_geoms or self._floor_id < 0:
            return
        floor_priority = model.geom_priority[self._floor_id]
        for name, index in self._contact_geoms.items():
            enabled = name in support
            model.geom_condim[index] = 3 if enabled else 1
            model.geom_priority[index] = floor_priority + 1 if enabled else 0

    def set_body_gains(self, kp: int, kd: int) -> None:
        self._drive.set_gains(kp_gain=kp, kd_gain=kd)
        self._effective_kp = kp
        self._effective_kd = kd

    def disable_torque(
        self,
        body_off: np.ndarray,
        head_off: np.ndarray | None = None,
    ) -> None:
        self._data.ctrl[self._actuator_ids[self._body_axes][body_off]] = 0.0
        self._body_current_a[body_off] = 0.0
        if head_off is not None and self._head_drive is not None:
            self._data.ctrl[self._actuator_ids[self._head_axes][head_off]] = 0.0

    def reset_head_drive(self) -> None:
        """Re-anchor head slew reference to current joint positions without disturbing Body delay state."""
        if self._head_drive is not None:
            self._head_drive.reference[:] = self._data.qpos[self._position_ids[self._head_axes]]

    def build_reset_pose(
        self,
        home: np.ndarray,
        xyz: np.ndarray,
        quat: np.ndarray,
    ) -> np.ndarray:
        expected = self._initial_qpos.copy()
        limits = np.asarray(self.joint_limits_rad)[self._body_axes]
        if not (np.isfinite(home).all() and np.all((limits[:, 0] <= home) & (home <= limits[:, 1]))):
            raise ValueError("The reset pose exceeds the scene joint limits")
        root = self._root_qpos
        expected[root : root + 3] = xyz
        expected[root + 3 : root + 7] = quat
        expected[self._position_ids[self._body_axes]] = home
        return expected

    def apply_reset_pose(self, pose: np.ndarray | None = None) -> np.ndarray:
        expected = self._initial_qpos if pose is None else pose
        data = self._data
        elapsed = data.time
        self._model.dof_frictionloss[:] = self._initial_dof_frictionloss
        self._model.dof_damping[:] = self._initial_dof_damping
        mujoco.mj_resetData(self._model, data)
        data.time = elapsed
        root = self._root_qpos
        self._model.eq_data[self._stand, 3:10] = expected[root : root + 7]
        data.qpos[:] = expected
        mujoco.mj_forward(self._model, data)
        home = data.qpos[self._position_ids]
        self._drive.reset()
        self._body_current_a[:] = 0.0
        self.prime(home[self._body_axes])
        if self._head_drive is not None:
            self._head_drive.reference[:] = home[self._head_axes]
        self.verify_reset_pose(expected)
        return home

    def verify_reset_pose(self, pose: np.ndarray | None = None) -> None:
        data = self._data
        expected = self._initial_qpos if pose is None else pose
        root = self._root_qpos
        if (
            not data.eq_active[self._stand]
            or not np.array_equal(data.qpos, expected)
            or not np.array_equal(self._model.eq_data[self._stand, 3:10], expected[root : root + 7])
            or not np.array_equal(self._model.dof_frictionloss, self._initial_dof_frictionloss)
            or not np.array_equal(self._model.dof_damping, self._initial_dof_damping)
            or np.any(data.qvel)
            or np.any(data.ctrl)
        ):
            raise RuntimeError(
                "The simulation did not confirm the requested reset pose with torque off"
            )

    def has_support_contact(self) -> bool:
        """Confirm positive normal force between floor and a configured support geom."""
        model, data = self._model, self._data
        if data.eq_active[self._stand] or self._floor_id < 0:
            return False
        floor = self._floor_id
        support = self._active_support_geoms
        force = np.empty(6)
        for index, contact in enumerate(data.contact):
            if not (
                (contact.geom1 == floor and contact.geom2 in support)
                or (contact.geom2 == floor and contact.geom1 in support)
            ):
                continue
            mujoco.mj_contactForce(model, data, index, force)
            if np.isfinite(force[0]) and force[0] > 0.0:
                return True
        return False

    def enable_target_trace(self, capacity: int) -> None:
        self._tracer.enable(capacity)

    def target_trace_json(self) -> str:
        return self._tracer.to_json()

    def _target_settings(self) -> tuple[int, int, float, int, float]:
        return (
            self._effective_kp,
            self._effective_kd,
            self._drive_settings.vin,
            self._delay_steps,
            self.timestep,
        )

    def ground_contacts(self) -> list[list[float]]:
        """World coordinates of active collision constraints against the floor."""
        if self._floor_id < 0:
            return []
        contacts = self._data.contact
        active = (contacts.efc_address >= 0) & (contacts.geom == self._floor_id).any(axis=1)
        return contacts.pos[active].tolist()

    def _ground_normal_forces(self) -> dict[str, float]:
        if self._floor_id < 0:
            return {}
        data, model = self._data, self._model
        floor = self._floor_id
        forces: dict[str, float] = {}
        for index, contact in enumerate(data.contact):
            if floor not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == floor else contact.geom1
            name = model.geom(other).name
            force = np.empty(6)
            mujoco.mj_contactForce(model, data, index, force)
            forces[name] = forces.get(name, 0.0) + float(force[0])
        return forces

    def trace_handoff_step(
        self,
        previous: np.ndarray,
        command: np.ndarray,
        limits: np.ndarray,
    ) -> None:
        if not self._tracer.enabled:
            return
        data = self._data
        body = self._body_axes
        feedback = self._drive.read_feedback()
        applied = self._targets[0][1] if self._delay_steps else command
        self._tracer.record_handoff_step({
            "step": self._step,
            "time_s": data.time,
            "joint_position_rad": data.qpos[self._position_ids[body]].copy(),
            "joint_velocity_rad_s": data.qvel[self._velocity_ids[body]].copy(),
            "encoder_position_rad": feedback.encoder_position.copy(),
            "encoder_velocity_rad_s": feedback.encoder_velocity.copy(),
            "latched_target_rad": previous.copy(),
            "next_target_rad": command.copy(),
            "next_applied_target_rad": applied.copy(),
            "at_target_bound": np.any(command[:, None] == limits, axis=1),
            "ground_normal_force_n": self._ground_normal_forces(),
        })

    def begin_target_trace(self, transaction: Any) -> dict[str, Any] | None:
        return self._tracer.begin_cycle(
            transaction=transaction,
            step=self._step,
            time_s=self._data.time,
            before=self._target_settings(),
            queue_before=list(self._targets),
            ground_load=self._ground_normal_forces(),
        )

    def finish_target_trace(
        self,
        cycle: dict[str, Any] | None,
        body_target_rad: np.ndarray,
        receiver: bool,
    ) -> None:
        self._tracer.finish_cycle(
            cycle=cycle,
            receiver=receiver,
            target_rad=body_target_rad.copy(),
            after=self._target_settings(),
            queue_at_latch=list(self._targets),
        )

    def advance(
        self,
        body_target: np.ndarray,
        body_off: np.ndarray,
        release_stand: bool = False,
        transaction: Any = None,
        *,
        head_target: np.ndarray | None = None,
        head_off: np.ndarray | None = None,
    ) -> None:
        """Apply adopted body and head targets for one native physics tick."""
        model, data = self._model, self._data
        expected_time = data.time + model.opt.timestep
        if self._delay_steps:
            self._targets.append((transaction, body_target.copy()))
            source, body_target = self._targets.popleft()
        else:
            source = transaction
        telemetry = self._drive.update(target_position=body_target)
        self._body_current_a = np.where(body_off, 0.0, telemetry.current_a)
        if self._head_drive is not None and head_target is not None and head_off is not None:
            head = self._head_axes
            data.ctrl[self._actuator_ids[head]] = self._head_drive.update(
                head_target,
                head_off,
                data.qpos[self._position_ids[head]],
                data.qvel[self._velocity_ids[head]],
            )
        self.disable_torque(body_off, head_off)
        if release_stand:
            data.eq_active[self._stand] = False
        mujoco.mj_step(model, data)
        if data.time != expected_time:
            raise RuntimeError("MuJoCo did not advance by the configured timestep")
        # mj_step has integrated qpos and qvel but derived transforms can still
        # be from before integration. Refresh them before reading inertial data.
        mujoco.mj_forward(model, data)
        self._step += 1
        captured_target = body_target if self._delay_steps else body_target.copy()
        self._tracer.record_step(
            transaction, self._step, data.time, source, captured_target, self._target_settings()
        )

    def snapshot(self) -> Snapshot:
        """Read joints, body feedback, and display state from one observed step."""
        model, data = self._model, self._data
        sampled_at_boottime_ms = clock_gettime_ns(CLOCK_BOOTTIME) // 1_000_000
        sampled_ns = monotonic_ns()
        if not (
            isfinite(data.time)
            and all(np.isfinite(values).all() for values in self._integration_arrays)
        ):
            raise RuntimeError("MuJoCo produced a nonfinite simulation state")
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_XBODY, self._body_id, self._body_velocity, 1
        )
        rotation = data.xmat[self._body_id].reshape(3, 3)
        return Snapshot(
            step=self._step,
            sampled_ns=sampled_ns,
            sampled_at_boottime_ms=sampled_at_boottime_ms,
            time_s=data.time,
            joint_positions_rad=_readonly(data.qpos[self._position_ids]),
            joint_velocities_rad_s=_readonly(data.qvel[self._velocity_ids]),
            angular_velocity_rad_s=_readonly(self._body_velocity[:3].copy()),
            projected_gravity=_readonly(rotation.T @ self._gravity),
            body_position_m=_readonly(data.xpos[self._body_id].copy()),
            root_orientation_wxyz=_readonly(
                data.qpos[self._root_qpos + 3 : self._root_qpos + 7].copy()
            ),
            body_velocity_world_m_s=_readonly(rotation @ self._body_velocity[3:]),
            forward_world=_readonly(rotation[:, 0].copy()),
        )

    def encoder_feedback(self) -> tuple[list[float], list[float]] | None:
        if not self._has_backlash:
            return None
        feedback = self._drive.read_feedback()
        return feedback.encoder_position.tolist(), feedback.encoder_velocity.tolist()

    def electrical_telemetry(self) -> tuple[list[float | None], list[float | None]]:
        body_count = self._body_axes.stop
        vin = float(self._drive_settings.vin)
        return [vin] * body_count, [float(val) for val in self._body_current_a]
