# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""MuJoCo plant used by the in-process Hardware Interface backend."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from .scene_assets import read_scene, read_simulation_settings
from .world import World


def checked_pose_input(path: Path, digest: str):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("The simulation initial pose input SHA-256 differs from the Profile")
    return data


def root_pose(xyz, quat):
    xyz, quat = np.asarray(xyz), np.asarray(quat)
    norm = np.linalg.norm(quat)
    if (xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(xyz).all()
            or not np.isfinite(norm) or norm <= 0):
        raise ValueError("An initial pose requires a finite translation and nonzero quaternion")
    return xyz, quat / norm


def initial_pose(path: Path, digest: str, joints: tuple[str, ...]):
    fields = {"joint_positions_rad", "root_position_m", "root_orientation_wxyz"}

    def object_from(pairs):
        value = dict(pairs)
        if len(pairs) != len(value):
            raise ValueError("A frozen pose requires distinct field and joint names")
        return value

    pose = json.loads(checked_pose_input(path, digest), object_pairs_hook=object_from)
    if not isinstance(pose, dict) or pose.keys() != fields:
        raise ValueError("Invalid frozen pose fields")
    positions = pose["joint_positions_rad"]
    if not isinstance(positions, dict) or positions.keys() != set(joints):
        raise ValueError("A frozen pose must define the complete scene body")
    home = [positions[name] for name in joints]
    xyz, quat = pose["root_position_m"], pose["root_orientation_wxyz"]
    if (not isinstance(xyz, list) or not isinstance(quat, list)
            or not all(type(value) in (int, float) for value in (*home, *xyz, *quat))):
        raise ValueError("A frozen pose requires numeric joint and root vectors")
    xyz, quat = root_pose(xyz, quat)
    return joints, np.asarray(home, dtype=np.float64), xyz, quat


def physics_grid(simulation: dict, period_ns: int) -> tuple[int, int]:
    quantum = Fraction(str(simulation["physics_dt"])) * 1_000_000_000
    substeps = simulation["decimation"]
    if (quantum.denominator != 1 or quantum <= 0
            or type(substeps) is not int or substeps <= 0 or period_ns != quantum * substeps):
        raise ValueError("The Control period does not match the frozen physics grid")
    return int(quantum), substeps


def frozen_timestep_ns(scene_path: str, scene_sha256: str, period_ns: int) -> int:
    settings = read_simulation_settings(Path(scene_path), scene_sha256)
    return physics_grid(settings, period_ns)[0]


class Plant:
    """One physical model. Robot Control owns admission and calls the ticks."""

    def __init__(
        self, scene_path: str, scene_sha256: str, period_ns: int,
        scenario_json: str, pose_path: str, pose_sha256: str,
        head_json: str | None = None,
    ):
        if mujoco.mj_versionString() != "4.0.1":
            raise RuntimeError("Simulation requires MuJoCo 4.0.1")
        scene = read_scene(Path(scene_path), scene_sha256)
        sim = scene.simulation
        self.timestep_ns, self.substeps = physics_grid(sim, period_ns)
        head_names = tuple(sim.get("gimbal_joints", ())) if head_json is not None else ()
        spec = scene.spec(enable_gimbal=head_json is not None)
        body_joints, home, xyz, quat = initial_pose(Path(pose_path), pose_sha256, scene.joint_order)
        scenario = json.loads(scenario_json)
        expected = {"actuator", "support_geoms", "self_collision", "actuation_delay_steps"}
        if (not isinstance(scenario, dict)
                or not expected <= scenario.keys() <= expected | {"mode_actuation"}):
            raise ValueError("Invalid simulation scenario fields")
        delay_steps = scenario["actuation_delay_steps"]
        if type(delay_steps) is not int or not 0 <= delay_steps <= sim["decimation"]:
            raise ValueError("Actuation delay must be within one Control period")
        self._configure_contacts(spec, scenario["support_geoms"], scenario["self_collision"])
        world = self._world = World(
            spec, body_joints, home, xyz, quat,
            scene.actuator_parameters, scenario["actuator"], delay_steps, head_names,
            None if head_json is None else json.loads(head_json),
            body_joint_backlash_rad=sim.get("body_joint_backlash_rad", 0.0),
            support_geoms=scenario["support_geoms"],
        )
        if Fraction(str(world.timestep)) * 1_000_000_000 != self.timestep_ns:
            raise ValueError("The MuJoCo model timestep differs from the frozen physics grid")
        self.joints = world.joints
        self._locomotion_scope = list(range(len(body_joints)))
        self.joint_limits_rad = world.joint_limits_rad
        self._mode_actuation = (
            self._read_mode_actuation(scenario["mode_actuation"], scenario["support_geoms"])
            if "mode_actuation" in scenario else {}
        )
        self._receiver_kp = None
        self._receiver_active = False
        self._entry_targets = None
        self._target_transaction = None
        self._off = np.ones(len(self.joints), dtype=bool)
        self._target = world.snapshot().joint_positions_rad.copy()
        self._reset_poses = {}

    def _read_mode_actuation(self, modes, support_geoms):
        gains = {"kp_gain", "kd_gain"}
        required = gains | {"delay_steps"}
        if not isinstance(modes, dict) or not modes:
            raise ValueError("Mode actuation must be keyed by Control mode")
        for name, entry in modes.items():
            if (not isinstance(name, str) or not name.strip()
                    or not isinstance(entry, dict)
                    or not required <= entry.keys() <= required | {
                        "receiver_mode", "vin", "contacts", "entry_targets_rad",
                    }
                    or type(entry["delay_steps"]) is not int
                    or not 0 <= entry["delay_steps"] <= self.substeps):
                raise ValueError("Invalid mode gains or actuation delay")
            if "vin" in entry and (
                type(entry["vin"]) not in (int, float) or not 5.5 <= entry["vin"] <= 8.2
            ):
                raise ValueError("Invalid mode supply voltage")
            contacts = entry.get("contacts")
            if "contacts" in entry and (
                not isinstance(contacts, dict)
                or contacts.keys() != {"support_geoms", "ccd_iterations", "multi_ccd"}
                or not isinstance(contacts["support_geoms"], list)
                or not all(isinstance(geom, str) and geom in support_geoms
                           for geom in contacts["support_geoms"])
                or len(set(contacts["support_geoms"])) != len(contacts["support_geoms"])
                or type(contacts["ccd_iterations"]) is not int
                or contacts["ccd_iterations"] <= 0
                or type(contacts["multi_ccd"]) is not bool
            ):
                raise ValueError("Invalid mode contact settings")
            if any(type(entry[gain]) is not int or not 0 <= entry[gain] <= 254 for gain in gains):
                raise ValueError("Invalid proportional or derivative gain")
        prepared = {}
        for name, entry in modes.items():
            receiver_kp = None
            if "receiver_mode" in entry:
                receiver_name = entry["receiver_mode"]
                if (not isinstance(receiver_name, str) or receiver_name == name
                        or receiver_name not in modes):
                    raise ValueError("Invalid receiver mode")
                receiver = modes[receiver_name]
                if receiver["kd_gain"] != entry["kd_gain"]:
                    raise ValueError("An enabled handoff requires a shared derivative gain")
                source_kp, receiver_kp = entry["kp_gain"], receiver["kp_gain"]
                effective = source_kp * (receiver_kp / source_kp) if source_kp else 0
                if effective != receiver_kp:
                    raise ValueError("Receiver gain cannot be represented by the enabled controller")
            targets = (
                self._entry_targets_for(entry["entry_targets_rad"])
                if "entry_targets_rad" in entry else None
            )
            prepared[name] = (entry, receiver_kp, targets)
        return prepared

    def _entry_targets_for(self, targets):
        count = len(self._locomotion_scope)
        names = self.joints[:count]
        if not isinstance(targets, dict) or targets.keys() != set(names):
            raise ValueError("Entry targets must match the locomotion joint names")
        values = [targets[name] for name in names]
        if not all(
            type(value) in (int, float) and low <= value <= high
            for value, (low, high) in zip(values, self.joint_limits_rad[:count], strict=True)
        ):
            raise ValueError("Entry targets must stay within the physical joint limits")
        return values

    def select_mode(self, mode: str | None) -> None:
        if not self._mode_actuation:
            return
        if not self._off.all():
            raise RuntimeError("Mode actuation can change only with torque off")
        if mode is None:
            settings, receiver_kp, targets = None, None, None
        else:
            if mode not in self._mode_actuation:
                raise ValueError(f"Missing actuation for tracking mode {mode!r}")
            settings, receiver_kp, targets = self._mode_actuation[mode]
        self._world.select_actuation(settings, self._target)
        self._receiver_kp = receiver_kp
        self._receiver_active = False
        self._entry_targets = targets

    @staticmethod
    def _configure_contacts(spec, support_geoms, self_collision):
        if (not isinstance(support_geoms, list) or not support_geoms
                or not all(isinstance(name, str) for name in support_geoms)
                or len(set(support_geoms)) != len(support_geoms)
                or type(self_collision) is not bool):
            raise ValueError("Scenario contact settings are invalid")
        floor = spec.geom("floor")
        active = {geom.name: geom for geom in spec.geoms if geom.name != floor.name
                  and (geom.contype or geom.conaffinity)}
        if not set(support_geoms) <= active.keys():
            raise ValueError("Scenario support geometry is absent or inactive")
        for geom in active.values():
            geom.conaffinity = 3 if self_collision else 1
            geom.condim = 1
        for name in support_geoms:
            geom = active[name]
            geom.condim = 3
            geom.priority = floor.priority + 1
            geom.friction = floor.friction

    def ground_plane(self, name: str) -> tuple[list[float], list[float]]:
        return self._world.ground_plane(name)

    def hold(self, indices: list[int], positions: list[float]) -> None:
        self._target_transaction = None
        self._target[indices] = positions
        self._world.prime(self._target)
        self._off[indices] = False

    def enable_target_trace(self, capacity: int) -> None:
        self._world.enable_target_trace(capacity)

    def target_trace_json(self) -> str:
        return self._world.target_trace_json()

    def set_target(self, indices: list[int], positions: list[float], receiver: bool = False,
                   transaction=None) -> None:
        if self._off[indices].any():
            raise RuntimeError("A position target requires an enabled actuator")
        cycle = self._world.begin_target_trace(transaction) if transaction is not None else None
        if receiver:
            if self._receiver_kp is None or indices != self._locomotion_scope:
                raise RuntimeError("Receiver gains require the selected locomotion mode and scope")
            if not self._receiver_active:
                self._world.set_body_kp(self._receiver_kp)
                self._receiver_active = True
        self._target[indices] = positions
        self._target_transaction = transaction
        if cycle is not None:
            self._world.finish_target_trace(cycle, self._target, receiver)

    def tick(self, tracking_indices: list[int] | None = None) -> None:
        tracking = tracking_indices == self._locomotion_scope
        if tracking and self._entry_targets is not None:
            seeded = self._target.copy()
            seeded[self._locomotion_scope] = self._entry_targets
            self._world.prime(seeded)
            self._entry_targets = None
        self._world.advance(self._target, self._off, tracking, self._target_transaction)

    def powered_handoff_support(self) -> bool:
        """Confirm live actuator support in the unconstrained current world."""
        if self._off[self._locomotion_scope].any():
            return False
        return self._world.has_support_contact()

    def powered_handoff_step(self, target, limits) -> None:
        """Apply the bounded target derived from the measured handoff frame."""
        if not self.powered_handoff_support():
            raise RuntimeError("Powered handoff lost physical support")
        scope = self._locomotion_scope
        target, limits = np.asarray(target), np.asarray(limits)
        if (target.shape != (len(scope),) or limits.shape != (len(scope), 2)
                or not np.isfinite(target).all()
                or not np.all((limits[:, 0] <= target) & (target <= limits[:, 1]))):
            raise ValueError("Invalid powered handoff target")
        self._world.trace_handoff_step(self._target, target, limits)
        self._target[scope] = target
        self._target_transaction = None
        self._world.advance(self._target, self._off)

    def powered_handoff_targets(self):
        """Read the still-latched source targets at the physics boundary."""
        return self._target[self._locomotion_scope].tolist()

    def select_powered_handoff_mode(self, mode: str) -> int:
        """Select the qualified next actuation while retaining the actual support target."""
        if not self.powered_handoff_support():
            raise RuntimeError("Powered handoff has no verified support")
        settings, receiver_kp, _ = self._mode_actuation[mode]
        self._world.select_actuation(settings, self._target)
        self._receiver_kp = receiver_kp
        self._receiver_active = False
        # The live queue is qualified during the powered handoff.
        self._entry_targets = None
        return settings["delay_steps"]

    def bind_reset_pose(self, mode: str, path: str, digest: str) -> None:
        joints = self.joints[:len(self._locomotion_scope)]
        _, home, xyz, quat = initial_pose(Path(path), digest, joints)
        self._reset_poses[mode, digest] = self._world.build_reset_pose(home, xyz, quat)

    def reset_pose(self, mode: str, digest: str) -> np.ndarray:
        pose = self._reset_poses.get((mode, digest))
        if pose is None:
            raise ValueError("The reset target does not match the installed mode and pose digest")
        return pose

    def apply_reset_pose(self, pose: np.ndarray | None = None) -> None:
        if not self._off.all():
            raise RuntimeError("The simulation can apply a reset pose only with torque off")
        self._target[:] = self._world.apply_reset_pose(pose)

    def verify_fresh_world(self) -> None:
        if not self._off.all() or self._world.snapshot().step != 0:
            raise RuntimeError("The simulation world has already been used")
        self._world.verify_reset_pose()

    def disable(self) -> None:
        self._target_transaction = None
        self._world.disable_torque(np.ones_like(self._off))
        self._off[:] = True

    def sample(self):
        snapshot = self._world.snapshot()
        return (
            snapshot.sampled_ns,
            snapshot.sampled_at_boottime_ms,
            snapshot.step,
            snapshot.joint_positions_rad.tolist(),
            snapshot.joint_velocities_rad_s.tolist(),
            np.logical_not(self._off).tolist(),
            snapshot.angular_velocity_rad_s.tolist(),
            snapshot.projected_gravity.tolist(),
            snapshot.body_position_m.tolist(),
            snapshot.body_velocity_world_m_s.tolist(),
            snapshot.forward_world.tolist(),
            snapshot.root_orientation_wxyz.tolist(),
        )

    def ground_contacts(self):
        return self._world.ground_contacts()

    def sample_with_encoder(self):
        return self.sample(), self._world.encoder_feedback()
