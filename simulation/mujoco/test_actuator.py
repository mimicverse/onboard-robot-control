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
    def test_deadzone_counts_clamps_to_signed_12bit_range(self):
        theta = np.array([-math.pi - 0.01, math.pi - 2 * math.pi / 4096, math.pi, math.pi + 0.01])
        counts = _deadzone_counts(theta, np.zeros(4), 0)
        self.assertEqual(counts.tolist(), [-2048, 2047, 2047, 2047])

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


if __name__ == "__main__":
    unittest.main()
