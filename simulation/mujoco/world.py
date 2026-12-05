# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""The physics owner for a compiled locomotion scene."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json
from math import isfinite
from time import CLOCK_BOOTTIME, clock_gettime_ns, monotonic_ns

import mujoco
import numpy as np
from actuator_model import configure_model, load_model_from_dict
from actuator_model.mujoco import MujocoController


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


def _readonly(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


class World:
    """Advance the world on the hardware provider's thread and copy its state."""

    def __init__(
        self,
        spec: mujoco.MjSpec,
        joints: tuple[str, ...],
        home: np.ndarray,
        initial_xyz: tuple[float, float, float],
        initial_quat: tuple[float, float, float, float],
        actuator_parameters: dict,
        actuator_settings: dict,
        delay_steps: int,
        head_names: tuple[str, ...] = (),
        head_settings: dict | None = None,
        *,
        body_joint_backlash_rad: float = 0.0,
        support_geoms: tuple[str, ...] = (),
    ):
        self.joints = (*joints, *head_names)
        self._body_axes = slice(len(joints))
        self._head_axes = slice(len(joints), None)
        self._delay_steps = delay_steps
        self._targets = deque()
        self._target_trace = None
        settings = dict(actuator_settings)
        voltage = settings.pop("vin")
        if voltage is None:
            raise ValueError("The actuator supply voltage must be specified")
        motor = load_model_from_dict(actuator_parameters)
        configure_model(motor, vin=voltage, **settings)
        self._motor_template = motor
        self._default_drive_settings = (motor.actuator.kp, motor.actuator.kd, voltage)
        self._drive_settings = self._default_drive_settings
        self._effective_kp = self._drive_settings[0]
        self._default_delay_steps = delay_steps
        force_limit = motor.nominal_stall_torque_nm()
        backlash_joints = {}
        if body_joint_backlash_rad:
            for name in joints:
                driven = spec.joint(name)
                driven.damping = np.zeros((3, 1))
                driven.frictionloss = 0.0
                driven.armature = motor.actuator.get_extra_inertia()
                driven.solref_friction = [-5.0e4, -2.0e2]
                driven.solimp_friction = [0.99, 0.9999, 0.001, 0.5, 2.0]
                passive = driven.parent.add_joint(
                    name=f"passive_{name}_backlash", type=driven.type,
                    pos=driven.pos, axis=driven.axis,
                )
                passive.limited = True
                passive.range = [-body_joint_backlash_rad, body_joint_backlash_rad]
                passive.armature = 0.001
                passive.damping = [0.01, 0.0, 0.0]
                passive.solref_limit = [0.01, 1.0]
                passive.solimp_limit = [0.95, 0.999, 0.0001, 0.5, 2.0]
                backlash_joints[name] = passive.name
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
        parameters = None if head_settings is None else add_head_actuators(spec, head_names, head_settings)
        free_joints = [joint for joint in spec.joints if joint.type == mujoco.mjtJoint.mjJNT_FREE]
        if len(free_joints) != 1:
            raise ValueError("A locomotion scene requires one floating base")
        base = free_joints[0]
        stand = spec.add_equality(
            type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=spec.worldbody.name, name2=base.parent.name, active=True,
        )
        # The base anchor is its local origin. Its weld pose is expressed
        # in the first body's (world) frame.
        stand.data[:3] = 0
        stand.data[3:6] = initial_xyz
        stand.data[6:10] = initial_quat
        model = self._model = spec.compile()
        self._contact_geoms = {name: model.geom(name).id for name in support_geoms}
        self._default_ccd_iterations = model.opt.ccd_iterations
        self._default_disable_flags = model.opt.disableflags
        self._stand = model.bind(stand).id
        self._head_drive = None if parameters is None else HeadDrive(parameters, model.opt.timestep)
        if parameters is not None:
            home = np.concatenate((home, parameters[:, 0]))
        data = self._data = mujoco.MjData(model)
        # Check the floating-point integration fields in place. The equality
        # flags are integral. The views share the lifetime of this MjData.
        self._integration_arrays = tuple(values for values in (
            data.qpos, data.qvel, data.act, data.history, data.qacc_warmstart,
            data.ctrl, data.qfrc_applied, data.xfrc_applied, data.mocap_pos,
            data.mocap_quat, data.userdata, data.plugin_state, data.plastic,
        ) if values.size)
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
        low, high = model.jnt_range[ids].T
        self.joint_limits_rad = model.jnt_range[ids].tolist()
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
        self.prime(home)
        self._step = 0

    @property
    def timestep(self) -> float:
        return self._model.opt.timestep

    def ground_plane(self, name: str) -> tuple[list[float], list[float]]:
        geometry = self._model.geom(name)
        if geometry.type[0] != mujoco.mjtGeom.mjGEOM_PLANE or geometry.bodyid[0] != 0:
            raise ValueError("The transition ground reference must be a fixed scene plane")
        rotation = self._data.geom_xmat[geometry.id].reshape(3, 3)
        return self._data.geom_xpos[geometry.id].tolist(), rotation[:, 2].tolist()

    def prime(self, target_rad: np.ndarray) -> None:
        self._drive.prime_controller(target_position=target_rad[self._body_axes])
        self._targets.clear()
        if self._delay_steps:
            self._targets.extend([(None, target_rad.copy())] * self._delay_steps)

    def _new_drive(self, motor) -> MujocoController:
        return MujocoController(
            motor, self.joints[self._body_axes], self._model, self._data,
            backlash_joints=self._backlash_joints,
        )

    def select_actuation(self, settings: dict | None, held_target: np.ndarray) -> None:
        if settings is None:
            drive_settings = self._default_drive_settings
            delay = self._default_delay_steps
        else:
            _, _, default_voltage = self._default_drive_settings
            drive_settings = (settings["kp_fw"], settings["kd_fw"], settings.get("vin", default_voltage))
            delay = settings["delay_steps"]
        if drive_settings != self._drive_settings:
            kp, kd, voltage = drive_settings
            motor = configure_model(deepcopy(self._motor_template), kp_fw=kp, kd_fw=kd, vin=voltage)
            self._drive = self._new_drive(motor)
            self._drive_settings = drive_settings
        else:
            self._drive.reset_gains()
        self._select_contacts(None if settings is None else settings.get("contacts"))
        self._effective_kp = drive_settings[0]
        self._delay_steps = delay
        self.prime(held_target)

    def _select_contacts(self, settings: dict | None) -> None:
        model = self._model
        model.opt.ccd_iterations = self._default_ccd_iterations
        model.opt.disableflags = self._default_disable_flags
        support = self._contact_geoms if settings is None else settings["support_geoms"]
        if settings is not None:
            model.opt.ccd_iterations = settings["ccd_iterations"]
            multi_ccd = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
            if settings["multi_ccd"]:
                model.opt.disableflags &= ~multi_ccd
            else:
                model.opt.disableflags |= multi_ccd
        if not self._contact_geoms:
            return
        floor_priority = model.geom_priority[model.geom("floor").id]
        for name, index in self._contact_geoms.items():
            enabled = name in support
            model.geom_condim[index] = 3 if enabled else 1
            model.geom_priority[index] = floor_priority + 1 if enabled else 0

    def set_body_kp(self, kp: int) -> None:
        base_kp = self._drive_settings[0]
        if base_kp:
            self._drive.set_gains(kp_scale=kp / base_kp)
        elif kp != 0:
            raise ValueError("An enabled controller cannot scale a zero proportional gain")
        self._effective_kp = kp

    def disable_torque(self, torque_off: np.ndarray) -> None:
        self._data.ctrl[self._actuator_ids[torque_off]] = 0.0

    def return_to_stand(self) -> np.ndarray:
        data = self._data
        elapsed = data.time
        mujoco.mj_resetData(self._model, data)
        data.time = elapsed
        data.qpos[:] = self._initial_qpos
        mujoco.mj_forward(self._model, data)
        home = data.qpos[self._position_ids]
        self._drive.reset()
        self.prime(home)
        if self._head_drive is not None:
            self._head_drive.reference[:] = home[self._head_axes]
        self.verify_initial_stand()
        return home

    def verify_initial_stand(self) -> None:
        data = self._data
        if (not data.eq_active[self._stand] or not np.array_equal(data.qpos, self._initial_qpos)
                or np.any(data.qvel) or np.any(data.ctrl)):
            raise RuntimeError("The simulation did not confirm its initial stand pose with torque off")

    def enable_target_trace(self, capacity: int) -> None:
        self._target_trace = {"capacity": capacity, "overflow": False, "cycles": []}
        self._traced_cycle = None

    def target_trace_json(self) -> str:
        return json.dumps(self._target_trace, default=np.ndarray.tolist, allow_nan=False)

    def _target_settings(self) -> tuple:
        _, kd, vin = self._drive_settings
        return self._effective_kp, kd, vin, self._delay_steps, self.timestep

    def begin_target_trace(self, transaction):
        trace = self._target_trace
        self._traced_cycle = None
        if len(trace["cycles"]) == trace["capacity"]:
            trace["overflow"] = True
            return
        return {
            "transaction": transaction,
            "latch_step": self._step,
            "latch_time_s": self._data.time,
            "before": self._target_settings(),
            "queue_before": [(source, target[self._body_axes]) for source, target in self._targets],
            "steps": [],
        }

    def finish_target_trace(self, cycle: dict | None, target_rad: np.ndarray, receiver: bool) -> None:
        if cycle is None:
            return
        cycle.update(
            actuation="Receiver" if receiver else "Primary",
            target_rad=target_rad[self._body_axes].copy(),
            after=self._target_settings(),
            queue_at_latch=[(source, target[self._body_axes]) for source, target in self._targets],
        )
        self._target_trace["cycles"].append(cycle)
        self._traced_cycle = cycle

    def advance(self, target_rad: np.ndarray, torque_off: np.ndarray, release_stand: bool = False,
                transaction=None) -> None:
        """Apply the adopted target for one native physics tick."""
        model, data = self._model, self._data
        expected_time = data.time + model.opt.timestep
        if self._delay_steps:
            self._targets.append((transaction, target_rad.copy()))
            source, target_rad = self._targets.popleft()
        else:
            source = transaction
        body_target = target_rad[self._body_axes]
        self._drive.update(target_position=body_target)
        if self._head_drive is not None:
            head = self._head_axes
            data.ctrl[self._actuator_ids[head]] = self._head_drive.update(
                target_rad[head], torque_off[head], data.qpos[self._position_ids[head]],
                data.qvel[self._velocity_ids[head]],
            )
        self.disable_torque(torque_off)
        if release_stand:
            data.eq_active[self._stand] = False
        mujoco.mj_step(model, data)
        if data.time != expected_time:
            raise RuntimeError("MuJoCo did not advance by the configured timestep")
        # mj_step has integrated qpos and qvel but derived transforms can still
        # be from before integration. Refresh them before reading inertial data.
        mujoco.mj_forward(model, data)
        self._step += 1
        if self._target_trace is not None and transaction is not None:
            cycle = self._traced_cycle
            if cycle is not None and cycle["transaction"] == transaction:
                captured_target = body_target if self._delay_steps else body_target.copy()
                cycle["steps"].append(
                    (self._step, data.time, source, captured_target, self._target_settings()),
                )

    def snapshot(self) -> Snapshot:
        """Read joints, body feedback, and display state from one observed step."""
        model, data = self._model, self._data
        sampled_at_boottime_ms = clock_gettime_ns(CLOCK_BOOTTIME) // 1_000_000
        sampled_ns = monotonic_ns()
        if not (isfinite(data.time) and all(np.isfinite(values).all() for values in self._integration_arrays)):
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
            root_orientation_wxyz=_readonly(data.qpos[self._root_qpos + 3 : self._root_qpos + 7].copy()),
            body_velocity_world_m_s=_readonly(rotation @ self._body_velocity[3:]),
            forward_world=_readonly(rotation[:, 0].copy()),
        )

    def encoder_feedback(self) -> tuple[list[float], list[float]] | None:
        if not self._has_backlash:
            return None
        feedback = self._drive.read_feedback()
        head_positions = self._position_ids[self._head_axes]
        head_velocities = self._velocity_ids[self._head_axes]
        return (
            np.concatenate((feedback.encoder_position, self._data.qpos[head_positions])).tolist(),
            np.concatenate((feedback.encoder_velocity, self._data.qvel[head_velocities])).tolist(),
        )
