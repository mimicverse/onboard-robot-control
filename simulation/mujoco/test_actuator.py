# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Unit tests for the sampled-PD DC motor and load-dependent friction model."""

import math
import unittest

import mujoco
import numpy as np

from simulation.mujoco.actuator import (
    MujocoDrive,
    _deadzone_counts,
    _derivative_steps,
    configure_actuator,
    load_actuator_parameters,
)

SAMPLE_PARAMS = {
    "actuator": "sampled_pd_motor",
    "control_law": "sampled_pd_v1",
    "model": "stribeck_load_v1",
    "R": 1.8,
    "kt": 0.42,
    "armature": 0.002,
    "friction_base": 0.004,
    "friction_stribeck": 0.018,
    "friction_viscous": 0.008,
    "load_friction_motor": 0.05,
    "load_friction_external": 0.02,
    "load_friction_motor_stribeck": 0.03,
    "load_friction_external_stribeck": 0.01,
    "dtheta_stribeck": 0.05,
    "alpha": 1.5,
    "d_period_seconds": 0.01,
    "deadzone_counts": 1,
    "startup_pwm_counts": 12,
}

SINGLE_JOINT_XML = """
<mujoco model="test">
  <option timestep="0.005"/>
  <worldbody>
    <body name="link" pos="0 0 0">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0.1 0 0" mass="0.5"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="j0" joint="j0" gear="1"/>
  </actuator>
</mujoco>
"""


class ActuatorTest(unittest.TestCase):
    def test_deadzone_counts_preserves_multiturn_error_within_signed_16bit_range(self):
        theta = np.array(
            [-1e20, -math.pi - 0.1, -math.pi, math.pi - 2 * math.pi / 4096, math.pi, math.pi + 0.1, 1e20]
        )
        counts = _deadzone_counts(theta, np.zeros(7), 0)
        self.assertEqual(counts.tolist(), [-32768, -2113, -2048, 2047, 2048, 2113, 32767])
        # Overshooting past +-pi while commanding +-pi retains restoring error sign.
        overshoot_err = _deadzone_counts(
            np.array([-math.pi, math.pi]),
            np.array([-math.pi - 0.1, math.pi + 0.1]),
            0,
        )
        self.assertEqual(overshoot_err.tolist(), [65, -65])

    def test_derivative_steps_rejects_inexact_ratio(self):
        self.assertEqual(_derivative_steps(0.01, 0.005), 2)
        with self.assertRaises(ValueError):
            _derivative_steps(0.0100000025, 0.005)

    def test_loader_rejects_unphysical_parameters(self):
        for field, bad_value in (
            ("R", 0.0),
            ("kt", float("inf")),
            ("armature", -0.001),
            ("friction_viscous", -0.001),
            ("friction_base", -0.001),
            ("d_period_seconds", 0.0),
            ("alpha", 0.0),
            ("model", "m5"),
        ):
            candidate = dict(SAMPLE_PARAMS, **{field: bad_value})
            with self.subTest(field=field, bad_value=bad_value):
                with self.assertRaises(ValueError):
                    load_actuator_parameters(candidate)

    def test_nonfinite_targets_rejected_in_prime_and_update(self):
        model = mujoco.MjModel.from_xml_string(SINGLE_JOINT_XML)
        data = mujoco.MjData(model)
        params = configure_actuator(load_actuator_parameters(SAMPLE_PARAMS), vin=8.2, kp_gain=16, kd_gain=4)
        drive = MujocoDrive(params, ("j0",), model, data)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                drive.prime_controller(target_position=np.array([bad]))
            with self.assertRaises(ValueError):
                drive.update(np.array([bad]))

    def test_reset_uses_zero_previous_torque_on_first_tick(self):
        model = mujoco.MjModel.from_xml_string(SINGLE_JOINT_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        params = configure_actuator(load_actuator_parameters(SAMPLE_PARAMS), vin=8.2, kp_gain=16, kd_gain=0)
        drive = MujocoDrive(params, ("j0",), model, data)
        data.qfrc_actuator[drive._dof_ids] = 5.0
        drive.reset()
        drive.update(np.array([0.0]))
        expected_fric, _ = params.friction_budget(np.array([0.0]), drive._external_torque(), np.array([0.0]))
        self.assertAlmostEqual(float(model.dof_frictionloss[drive._dof_ids[0]]), float(expected_fric[0]), places=15)

    def test_set_gains_updates_kp_and_kd_and_resets(self):
        model = mujoco.MjModel.from_xml_string(SINGLE_JOINT_XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        params = configure_actuator(load_actuator_parameters(SAMPLE_PARAMS), vin=8.2, kp_gain=8, kd_gain=5)
        drive = MujocoDrive(params, ("j0",), model, data)
        drive.prime_controller(target_position=np.array([0.0]))
        v_kd5 = drive._compute_voltage(np.array([0.2]), np.array([0.0]))
        drive.set_gains(kp_gain=4, kd_gain=0)
        drive.prime_controller(target_position=np.array([0.0]))
        v_kd0 = drive._compute_voltage(np.array([0.2]), np.array([0.0]))
        self.assertLess(abs(float(v_kd0[0])), abs(float(v_kd5[0])))
        drive.reset_gains()
        self.assertEqual((drive._kp_gain, drive._kd_gain), (8, 5))
        with self.assertRaises(ValueError):
            drive.set_gains(kd_gain=255)

    def test_world_select_actuation_preserves_head_gimbal_forcerange(self):
        from simulation.mujoco.world import World

        xml = """
        <mujoco model="body_and_head">
          <option timestep="0.005"/>
          <worldbody>
            <body name="base" pos="0 0 0.5">
              <freejoint name="root"/>
              <geom type="box" size="0.05 0.05 0.05" mass="1.0"/>
              <body name="leg" pos="0 0 -0.1">
                <joint name="j0" type="hinge" axis="0 1 0" range="-1 1"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.1" mass="0.3"/>
              </body>
              <body name="head_pitch" pos="0 0 0.1">
                <joint name="head_pitch_joint" type="hinge" axis="0 1 0" range="-1 1"/>
                <geom type="sphere" size="0.02" mass="0.05"/>
                <body name="head_yaw" pos="0 0 0.03">
                  <joint name="head_yaw_joint" type="hinge" axis="0 0 1" range="-1 1"/>
                  <geom type="sphere" size="0.02" mass="0.05"/>
                  <body name="head_roll" pos="0 0 0.03">
                    <joint name="head_roll_joint" type="hinge" axis="1 0 0" range="-1 1"/>
                    <geom type="sphere" size="0.02" mass="0.05"/>
                  </body>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        spec = mujoco.MjSpec.from_string(xml)
        axis_cfg = {
            "home_rad": 0.0,
            "range_rad": [-0.5, 0.5],
            "kp_nm_per_rad": 2.0,
            "kd_nm_s_per_rad": 0.1,
            "max_torque_nm": 0.18,
            "max_speed_rad_s": 5.0,
            "centering_stiffness_nm_per_rad": 0.01,
            "passive_damping_nm_s_per_rad": 0.005,
        }
        head_settings = {
            "schema_version": 1,
            "pitch": dict(axis_cfg),
            "yaw": dict(axis_cfg),
            "roll": dict(axis_cfg),
        }
        world = World(
            spec,
            ("j0",),
            np.array([0.0]),
            np.array([0.0, 0.0, 0.5]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            SAMPLE_PARAMS,
            {"vin": 8.2, "kp_gain": 4, "kd_gain": 0},
            0,
            head_names=("head_pitch_joint", "head_yaw_joint", "head_roll_joint"),
            head_settings=head_settings,
        )
        head_acts = world._actuator_ids[world._head_axes]
        body_act = int(world._actuator_ids[world._body_axes][0])
        np.testing.assert_allclose(world._model.actuator_forcerange[head_acts], [[-0.18, 0.18]] * 3)
        world.select_actuation({"kp_gain": 8, "kd_gain": 5, "vin": 7.4, "delay_steps": 0}, np.zeros(1))
        np.testing.assert_allclose(world._model.actuator_forcerange[head_acts], [[-0.18, 0.18]] * 3)
        self.assertGreater(float(world._model.actuator_forcerange[body_act, 1]), 1.0)

    def test_world_accepts_unlimited_continuous_hinge_joints(self):
        from simulation.mujoco.world import World

        xml = """
        <mujoco model="mixed_limits">
          <compiler angle="radian"/>
          <option timestep="0.005"/>
          <worldbody>
            <body name="base" pos="0 0 0.5">
              <freejoint name="root"/>
              <geom type="box" size="0.05 0.05 0.05" mass="1.0"/>
              <body name="arm" pos="0 0.1 0">
                <joint name="continuous_joint" type="hinge" axis="0 0 1" limited="false"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0.1 0 0" mass="0.2"/>
              </body>
              <body name="leg" pos="0 0 -0.1">
                <joint name="bounded_joint" type="hinge" axis="0 1 0" limited="true" range="-0.5 0.75"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.1" mass="0.3"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        world = World(
            mujoco.MjSpec.from_string(xml),
            ("continuous_joint", "bounded_joint"),
            np.array([1.571, 0.25]),
            np.array([0.0, 0.0, 0.5]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            SAMPLE_PARAMS,
            {"vin": 8.2, "kp_gain": 4, "kd_gain": 0},
            0,
        )
        self.assertEqual(world.joint_limits_rad[0], [-math.inf, math.inf])
        self.assertEqual(world.joint_limits_rad[1], [-0.5, 0.75])
        world.build_reset_pose(
            np.array([-2.5, -0.5]),
            np.array([0.0, 0.0, 0.5]),
            np.array([1.0, 0.0, 0.0, 0.0]),
        )
        with self.assertRaises(ValueError):
            world.build_reset_pose(
                np.array([math.inf, 0.0]),
                np.array([0.0, 0.0, 0.5]),
                np.array([1.0, 0.0, 0.0, 0.0]),
            )
        with self.assertRaises(ValueError):
            world.build_reset_pose(
                np.array([0.0, 0.8]),
                np.array([0.0, 0.0, 0.5]),
                np.array([1.0, 0.0, 0.0, 0.0]),
            )

    def test_continuous_joint_boundary_slams_stay_within_compliance_margin(self):
        from simulation.mujoco.world import World

        xml = """
        <mujoco model="continuous_boundary">
          <compiler angle="radian"/>
          <option timestep="0.005"/>
          <worldbody>
            <body name="base" pos="0 0 0.5">
              <freejoint name="root"/>
              <geom type="box" size="0.05 0.05 0.05" mass="1.0"/>
              <body name="arm" pos="0 0.1 0">
                <joint name="shoulder_pitch" type="hinge" axis="0 1 0" limited="false"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.15" mass="0.18"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        world = World(
            mujoco.MjSpec.from_string(xml),
            ("shoulder_pitch",),
            np.array([0.0]),
            np.array([0.0, 0.0, 0.5]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            dict(SAMPLE_PARAMS, deadzone_counts=0, startup_pwm_counts=0),
            {"vin": 8.2, "kp_gain": 48, "kd_gain": 160},
            0,
            body_joint_backlash_rad=0.004363323129985824,
        )
        off = np.array([False])
        for seq in ([math.pi, -math.pi, math.pi], [-math.pi, math.pi, -math.pi]):
            world.apply_reset_pose()
            target = np.array([0.0])
            world.prime(target)
            for _ in range(4):
                world.advance(target, off)
            max_phys_over = 0.0
            max_enc_over = 0.0
            for goal in seq:
                target = np.array([goal])
                for _ in range(200):
                    world.advance(target, off)
                    snap = world.snapshot()
                    enc_pos, _ = world.encoder_feedback()
                    max_phys_over = max(max_phys_over, abs(float(snap.joint_positions_rad[0])) - math.pi)
                    max_enc_over = max(max_enc_over, abs(float(enc_pos[0])) - math.pi)
            self.assertLess(max_phys_over, 0.02)
            self.assertLess(max_enc_over, 0.02)

    def test_world_apply_reset_pose_restores_friction_for_identical_repeat_trajectories(self):
        from simulation.mujoco.world import World

        xml = """
        <mujoco model="reset_determinism">
          <compiler angle="radian"/>
          <option timestep="0.005"/>
          <worldbody>
            <body name="base" pos="0 0 0.5">
              <freejoint name="root"/>
              <geom type="box" size="0.05 0.05 0.05" mass="1.0"/>
              <body name="arm" pos="0 0.1 0">
                <joint name="shoulder_pitch" type="hinge" axis="0 1 0" limited="false"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.15" mass="0.18"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        world = World(
            mujoco.MjSpec.from_string(xml),
            ("shoulder_pitch",),
            np.array([0.0]),
            np.array([0.0, 0.0, 0.5]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            dict(SAMPLE_PARAMS, deadzone_counts=0, startup_pwm_counts=0),
            {"vin": 8.2, "kp_gain": 48, "kd_gain": 160},
            0,
            body_joint_backlash_rad=0.004363323129985824,
        )
        initial_friction = world._model.dof_frictionloss.copy()
        initial_damping = world._model.dof_damping.copy()
        off = np.array([False])

        def run_sequence() -> tuple[list[float], list[float]]:
            world.apply_reset_pose()
            np.testing.assert_array_equal(world._model.dof_frictionloss, initial_friction)
            np.testing.assert_array_equal(world._model.dof_damping, initial_damping)
            target = np.array([0.0])
            world.prime(target)
            phys_trace: list[float] = []
            enc_trace: list[float] = []
            for _ in range(4):
                world.advance(target, off)
            for goal in (-math.pi, math.pi, -math.pi):
                target = np.array([goal])
                for _ in range(120):
                    world.advance(target, off)
                    phys_trace.append(float(world.snapshot().joint_positions_rad[0]))
                    enc_pos, _ = world.encoder_feedback()
                    enc_trace.append(float(enc_pos[0]))
            return phys_trace, enc_trace

        phys_1, enc_1 = run_sequence()
        self.assertFalse(np.array_equal(world._model.dof_frictionloss, initial_friction))
        phys_2, enc_2 = run_sequence()
        np.testing.assert_array_equal(phys_1, phys_2)
        np.testing.assert_array_equal(enc_1, enc_2)

    def test_select_actuation_preserve_state_keeps_drive_history_and_active_support_geoms(self) -> None:
        from simulation.mujoco.world import World

        xml = """
        <mujoco model="handoff_state_test">
          <option timestep="0.002"/>
          <worldbody>
            <geom name="floor" type="plane" size="2 2 0.1" priority="1" friction="1.0 0.005 0.0001"/>
            <body name="base" pos="0 0 0.1">
              <freejoint name="root"/>
              <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
              <geom name="foot_geom" type="sphere" size="0.1" pos="0 0 0"/>
              <geom name="hand_geom" type="sphere" size="0.05" pos="0.2 0 0.05"/>
              <body name="link1" pos="0 0 0.1">
                <joint name="arm_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
                <inertial pos="0 0 0.05" mass="0.2" diaginertia="0.001 0.001 0.001"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.02"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        spec = mujoco.MjSpec.from_string(xml)
        world = World(
            spec,
            ("arm_joint",),
            np.array([0.0]),
            (0.0, 0.0, 0.1),
            (1.0, 0.0, 0.0, 0.0),
            SAMPLE_PARAMS,
            {"vin": 7.4, "kp_gain": 10.0, "kd_gain": 2.0, "d_period_seconds": 0.01},
            delay_steps=2,
            support_geoms=("foot_geom", "hand_geom"),
        )
        off = np.array([False])
        target = np.array([0.3])
        # Advance 3 steps so _d_counter=3, _prev_error is populated, and _fresh_after_reset=False.
        for _ in range(3):
            world.advance(target, off)
        prev_error_before = world._drive._prev_error.copy()
        d_counter_before = world._drive._d_counter
        self.assertFalse(world._drive._fresh_after_reset)

        # Live powered handoff mode switch must preserve drive history and update active support geoms.
        world.select_actuation(
            {
                "kp_gain": 4,
                "kd_gain": 0,
                "vin": 8.2,
                "delay_steps": 1,
                "contacts": {
                    "support_geoms": ["hand_geom"],
                    "ccd_iterations": 100,
                    "multi_ccd": True,
                },
            },
            target,
            preserve_state=True,
        )
        np.testing.assert_array_equal(world._drive._prev_error, prev_error_before)
        self.assertEqual(world._drive._d_counter, d_counter_before)
        self.assertFalse(world._drive._fresh_after_reset)
        self.assertEqual(world._effective_kp, 4)
        self.assertEqual(world._effective_kd, 0)
        # Only hand_geom is active support now; foot_geom is touching floor but hand_geom is not.
        self.assertEqual(world._active_support_geoms, {world._contact_geoms["hand_geom"]})
        world._data.eq_active[world._stand] = 0
        mujoco.mj_forward(world._model, world._data)
        self.assertFalse(world.has_support_contact())

        # Switching active support to foot_geom makes has_support_contact() true.
        world._select_contacts(
            {"support_geoms": ["foot_geom"], "ccd_iterations": 100, "multi_ccd": True}
        )
        self.assertEqual(world._active_support_geoms, {world._contact_geoms["foot_geom"]})

    def test_preview_manifest_emits_and_validates_gimbal_joints(self) -> None:
        from simulation.mujoco.scene_assets import Scene

        urdf = b"""
        <robot name="tiny">
          <link name="base"/>
          <link name="leg"/>
          <link name="head_p"/>
          <link name="head_y"/>
          <link name="head_r"/>
          <joint name="leg_joint" type="revolute">
            <parent link="base"/><child link="leg"/>
          </joint>
          <joint name="head_pitch" type="revolute">
            <parent link="base"/><child link="head_p"/>
          </joint>
          <joint name="head_yaw" type="revolute">
            <parent link="head_p"/><child link="head_y"/>
          </joint>
          <joint name="head_roll" type="revolute">
            <parent link="head_y"/><child link="head_r"/>
          </joint>
        </robot>
        """
        scene = Scene(
            joint_order=("leg_joint",),
            simulation={"gimbal_joints": ["head_pitch", "head_yaw", "head_roll"]},
            actuator_parameters={},
            _files={"urdf/robot.urdf": urdf},
        )
        all_joints = ["leg_joint", "head_pitch", "head_yaw", "head_roll"]
        without = scene.preview_manifest("assets", "sim/test", all_joints)
        self.assertNotIn("gimbal_joints", without)
        with_gimbal = scene.preview_manifest(
            "assets",
            "sim/test",
            all_joints,
            gimbal_joints=("head_pitch", "head_yaw", "head_roll"),
        )
        self.assertEqual(
            with_gimbal["gimbal_joints"],
            ["head_pitch", "head_yaw", "head_roll"],
        )
        with self.assertRaises(ValueError):
            scene.preview_manifest("assets", "sim/test", ["leg_joint"], gimbal_joints=("head_pitch",))
        with self.assertRaises(ValueError):
            scene.preview_manifest(
                "assets",
                "sim/test",
                all_joints,
                gimbal_joints=("head_pitch", "head_pitch"),
            )

    def test_plant_separates_body_and_head_gimbal_channels(self) -> None:
        import hashlib
        import json
        import struct
        import tempfile
        from pathlib import Path
        from simulation.mujoco.plant import Plant

        # Minimal valid 4-triangle tetrahedron binary STL (MuJoCo requires >= 4 vertices).
        tris = [
            ((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.02, 0.0)),
            ((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.0, 0.02)),
            ((0.0, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)),
            ((0.02, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)),
        ]
        stl_bytes = b"\x00" * 80 + struct.pack("<I", len(tris)) + b"".join(
            struct.pack("<12fH", 0.0, 0.0, 1.0, *v0, *v1, *v2, 0) for v0, v1, v2 in tris
        )
        urdf = b"""<robot name="tiny">
          <link name="base">
            <visual><geometry><mesh filename="../meshes/visual/tri.stl"/></geometry></visual>
          </link>
          <link name="arm"/>
          <link name="hp"/>
          <link name="hy"/>
          <link name="hr"/>
          <joint name="arm_joint" type="revolute"><parent link="base"/><child link="arm"/></joint>
          <joint name="head_pitch" type="revolute"><parent link="base"/><child link="hp"/></joint>
          <joint name="head_yaw" type="revolute"><parent link="hp"/><child link="hy"/></joint>
          <joint name="head_roll" type="revolute"><parent link="hy"/><child link="hr"/></joint>
        </robot>"""
        mjcf = b"""<mujoco model="tiny">
          <compiler angle="radian" meshdir="../meshes/visual"/>
          <asset><mesh name="tri" file="tri.stl"/></asset>
          <worldbody>
            <body name="base" pos="0 0 0.2">
              <freejoint name="root"/>
              <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
              <geom name="foot_geom" type="sphere" size="0.1" pos="0 0 0"/>
              <body name="arm" pos="0 0 0.05">
                <joint name="arm_joint" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
                <inertial pos="0 0 0.05" mass="0.2" diaginertia="0.001 0.001 0.001"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.02"/>
              </body>
              <body name="hp" pos="0 0 0.15">
                <joint name="head_pitch" type="hinge" axis="0 1 0" range="-0.6 0.6"/>
                <inertial pos="0 0 0" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
                <body name="hy" pos="0 0 0.02">
                  <joint name="head_yaw" type="hinge" axis="0 0 1" range="-0.8 0.8"/>
                  <inertial pos="0 0 0" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
                  <body name="hr" pos="0 0 0.02">
                    <joint name="head_roll" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
                    <inertial pos="0 0 0" mass="0.05" diaginertia="0.0005 0.0005 0.0005"/>
                    <geom type="sphere" size="0.03"/>
                  </body>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>"""
        act_bytes = json.dumps(SAMPLE_PARAMS).encode()
        sha = lambda b: hashlib.sha256(b).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_dir = root / "scene"
            (scene_dir / "urdf").mkdir(parents=True)
            (scene_dir / "mjcf").mkdir(parents=True)
            (scene_dir / "actuator").mkdir(parents=True)
            (scene_dir / "meshes/visual").mkdir(parents=True)
            (scene_dir / "urdf/robot.urdf").write_bytes(urdf)
            (scene_dir / "mjcf/robot.xml").write_bytes(mjcf)
            (scene_dir / "actuator/parameters.json").write_bytes(act_bytes)
            (scene_dir / "meshes/visual/tri.stl").write_bytes(stl_bytes)
            manifest_bytes = json.dumps({
                "schema_version": 1,
                "id": "tiny-23plus3-test",
                "source": {"kind": "test"},
                "joint_order": ["arm_joint"],
                "simulation": {
                    "fixed_joints": [],
                    "gimbal_joints": ["head_pitch", "head_yaw", "head_roll"],
                    "physics_dt": 0.002,
                    "decimation": 10,
                    "integrator": "implicitfast",
                    "iterations": 20,
                    "ls_iterations": 20,
                    "ccd_iterations": 20,
                    "floor_friction": [1.0, 0.005, 0.0001],
                },
                "assets": {
                    "urdf": {"path": "urdf/robot.urdf", "sha256": sha(urdf)},
                    "mjcf": {"path": "mjcf/robot.xml", "sha256": sha(mjcf)},
                    "actuator_parameters": {
                        "path": "actuator/parameters.json",
                        "sha256": sha(act_bytes),
                    },
                    "visual_meshes": [{"path": "meshes/visual/tri.stl", "sha256": sha(stl_bytes)}],
                },
            }).encode()
            manifest_path = scene_dir / "scene.json"
            manifest_path.write_bytes(manifest_bytes)

            pose_bytes = json.dumps({
                "joint_positions_rad": {"arm_joint": 0.0},
                "root_position_m": [0.0, 0.0, 0.2],
                "root_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            }).encode()
            pose_path = root / "pose.json"
            pose_path.write_bytes(pose_bytes)

            def head_axis(lo: float, hi: float) -> dict:
                return {
                    "home_rad": 0.0,
                    "range_rad": [lo, hi],
                    "kp_nm_per_rad": 4.0,
                    "kd_nm_s_per_rad": 0.2,
                    "max_torque_nm": 1.0,
                    "max_speed_rad_s": 6.0,
                    "centering_stiffness_nm_per_rad": 0.05,
                    "passive_damping_nm_s_per_rad": 0.01,
                }

            head_json = json.dumps({
                "schema_version": 1,
                "pitch": head_axis(-0.5, 0.5),
                "yaw": head_axis(-0.7, 0.7),
                "roll": head_axis(-0.4, 0.4),
            })

            def open_plant(delay_steps: int) -> Plant:
                scenario = json.dumps({
                    "actuator": {"vin": 7.4, "kp_gain": 10.0, "kd_gain": 2.0, "d_period_seconds": 0.01},
                    "support_geoms": ["foot_geom"],
                    "self_collision": False,
                    "actuation_delay_steps": delay_steps,
                })
                return Plant(
                    str(manifest_path),
                    sha(manifest_bytes),
                    20_000_000,
                    scenario,
                    str(pose_path),
                    sha(pose_bytes),
                    head_json,
                )

            plant = open_plant(1)
            self.assertEqual(plant.joints, ("arm_joint",))
            self.assertEqual(plant.head_joints, ("head_pitch", "head_yaw", "head_roll"))
            self.assertEqual(
                plant.pose_joints,
                ("arm_joint", "head_pitch", "head_yaw", "head_roll"),
            )

            # Driving the head gimbal works while Body torque remains off.
            plant.set_head_target([0.2, -0.3, 0.1])
            for _ in range(40):
                plant.tick()
            physical, _, electrical, pose_positions, (head_pos, head_vel, head_enabled), contacts = (
                plant.sample_with_encoder()
            )
            self.assertIsNone(contacts)
            self.assertIsInstance(plant.sample_with_encoder(True)[5], list)
            self.assertEqual(plant.torque_enabled(), (False, True))
            self.assertEqual(len(physical[3]), 1)
            self.assertEqual(physical[5], [False])
            self.assertEqual(len(electrical[0]), 1)
            self.assertEqual(len(pose_positions), 4)
            self.assertTrue(head_enabled)
            self.assertEqual((len(head_pos), len(head_vel)), (3, 3))
            self.assertGreater(head_pos[0], 0.05)
            self.assertLess(head_pos[1], -0.05)

            # Body disable() leaves head torque on; reset pose fails while head torque is on.
            plant.disable()
            self.assertTrue(plant.sample_with_encoder()[4][2])
            with self.assertRaises(RuntimeError):
                plant.apply_reset_pose()
            plant.disable_head()
            self.assertFalse(plant.sample_with_encoder()[4][2])

            # Cross-generation head isolation across delay=0 and delay=3,
            # both without and with world reset, with Body delay queue strictly Body-only.
            for delay_steps in (0, 3):
                for with_reset in (False, True):
                    p = open_plant(delay_steps)
                    if delay_steps > 0 and not with_reset:
                        p.hold([0], [0.0])
                        p.set_target([0], [0.2])
                    p.set_head_target([0.0, 0.0, 0.0])
                    p.tick()
                    p.set_head_target([0.0, 0.0, math.radians(10.0)])
                    for _ in range(max(delay_steps, 1)):
                        p.tick()
                    if delay_steps > 0:
                        self.assertEqual(len(p._world._targets), delay_steps)
                        for _, queued in p._world._targets:
                            self.assertEqual(len(queued), len(p.joints))
                    p.disable_head()
                    for _, queued in p._world._targets:
                        self.assertEqual(len(queued), len(p.joints))
                        if delay_steps > 0 and not with_reset:
                            self.assertAlmostEqual(queued[0], 0.2, places=6)
                    if with_reset:
                        for _ in range(10):
                            p.tick()
                        p.apply_reset_pose()
                    roll_before_deg = abs(math.degrees(p.sample_with_encoder()[4][0][2]))
                    p.set_head_target([0.0, 0.0, 0.0])
                    peak_roll_deg = 0.0
                    final_roll_deg = 0.0
                    for _ in range(80):
                        p.tick()
                        hpos, _, henab = p.sample_with_encoder()[4]
                        self.assertTrue(henab)
                        final_roll_deg = abs(math.degrees(hpos[2]))
                        peak_roll_deg = max(peak_roll_deg, final_roll_deg)
                    self.assertLessEqual(peak_roll_deg, roll_before_deg + 0.05)
                    self.assertLess(final_roll_deg, 0.05)
                    if with_reset:
                        self.assertLess(peak_roll_deg, 0.05)


if __name__ == "__main__":
    unittest.main()
