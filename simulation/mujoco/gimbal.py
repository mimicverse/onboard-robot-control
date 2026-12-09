# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Bounded head actuators for the shared MuJoCo world."""

from collections.abc import Sequence
from math import isfinite
from typing import Any

import mujoco
import numpy as np


def add_head_actuators(
    spec: mujoco.MjSpec,
    names: Sequence[str],
    settings: dict[str, Any],
) -> np.ndarray:
    axes = ("pitch", "yaw", "roll")
    if (not isinstance(settings, dict) or settings.keys() != {"schema_version", *axes}
            or type(settings["schema_version"]) is not int or settings["schema_version"] != 1
            or len(names) != len(axes)):
        raise ValueError("Invalid simulation head actuator settings")
    motor_fields = ("home_rad", "kp_nm_per_rad", "kd_nm_s_per_rad", "max_torque_nm", "max_speed_rad_s")
    passive_fields = ("centering_stiffness_nm_per_rad", "passive_damping_nm_s_per_rad")
    parameters: list[tuple[float, ...]] = []
    chain: list[str] = []
    for name, axis in zip(names, axes, strict=True):
        config = settings[axis]
        if not isinstance(config, dict) or config.keys() != {*motor_fields, *passive_fields, "range_rad"}:
            raise ValueError("Invalid simulation head axis settings")
        limits = config["range_rad"]
        values = tuple(config[key] for key in motor_fields)
        stiffness, damping = (config[key] for key in passive_fields)
        if (not isinstance(limits, list) or len(limits) != 2
                or not all(type(value) in (int, float) and isfinite(value) for value in (*limits, *values, stiffness, damping))):
            raise ValueError("Head axis settings must be finite")
        home, kp, kd, torque, speed = values
        lo, hi = limits
        joint = spec.joint(name)
        body = joint.parent
        if (joint.type != mujoco.mjtJoint.mjJNT_HINGE or body.parent is None or len(body.joints) != 1
                or (chain and body.parent.name != chain[-1])
                or (not chain
                    and not any(part.type == mujoco.mjtJoint.mjJNT_FREE for part in body.parent.joints))):
            raise ValueError("The scene must declare a pitch, yaw, roll hinge chain on the floating base")
        if not (joint.range[0] <= lo <= home <= hi <= joint.range[1] and lo < hi
                and kp > 0 and kd >= 0 and torque > 0 and speed > 0 and stiffness >= 0 and damping >= 0):
            raise ValueError("Head actuator settings exceed the frozen model's limits")
        joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        joint.range = (lo, hi)
        joint.springref = home
        joint.stiffness[0] = stiffness
        joint.damping[0] = damping
        actuator = spec.add_actuator(
            name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gear=[1, 0, 0, 0, 0, 0], forcelimited=True, forcerange=[-torque, torque],
        )
        actuator.set_to_motor()
        if not chain:
            chain.append(body.parent.name)
        # Connected assembly shells overlap internally in the neutral pose.
        # MuJoCo already filters adjacent bodies. Keep other world contacts.
        for earlier in chain[:-1]:
            spec.add_exclude(bodyname1=earlier, bodyname2=body.name)
        chain.append(body.name)
        parameters.append(values)
    return np.asarray(parameters, dtype=np.float64)


class HeadDrive:
    def __init__(self, parameters: np.ndarray, timestep: float) -> None:
        home, self.kp, self.kd, self.torque, speed = parameters.T
        self.reference: np.ndarray = home.copy()
        self.step_limit: np.ndarray = speed * timestep

    def update(
        self,
        targets: np.ndarray,
        off: np.ndarray,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> np.ndarray:
        self.reference[off] = position[off]
        active = ~off
        error = targets[active] - self.reference[active]
        self.reference[active] += np.clip(error, -self.step_limit[active], self.step_limit[active])
        return np.clip(
            self.kp * (self.reference - position) - self.kd * velocity,
            -self.torque,
            self.torque,
        )
