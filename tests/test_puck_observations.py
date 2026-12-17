# Copyright (c) 2026 JD Apolista
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for compact planar-pushing observations."""

import math
from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_planar_pushing.tasks.planar_pushing.mdp.observations import (
    puck_goal_displacement_b,
    puck_jaw_contact_flag,
    puck_jaw_contact_force_b,
    puck_linear_velocity_b,
    puck_position_b,
)


def _field(value: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(torch=value)


class _Scene(dict):
    pass


def _state_env() -> SimpleNamespace:
    half_sqrt_two = math.sqrt(0.5)
    base = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=_field(torch.tensor([[10.0, 20.0, 0.0]])),
            root_quat_w=_field(torch.tensor([[0.0, 0.0, half_sqrt_two, half_sqrt_two]])),
        )
    )
    puck = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=_field(torch.tensor([[10.2, 20.1, 0.045]])),
            root_lin_vel_w=_field(torch.tensor([[0.0, 2.0, 0.5]])),
        )
    )
    scene = _Scene(robot=base, puck=puck)
    scene.env_origins = torch.tensor([[10.0, 20.0, 0.0]])
    scene.sensors = {}
    return SimpleNamespace(scene=scene)


def test_puck_state_and_goal_displacement_use_robot_base_frame():
    env = _state_env()
    puck_cfg = SceneEntityCfg("puck")
    base_cfg = SceneEntityCfg("robot")

    torch.testing.assert_close(
        puck_position_b(env, puck_cfg, base_cfg),
        torch.tensor([[0.1, -0.2, 0.045]]),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        puck_linear_velocity_b(env, puck_cfg, base_cfg),
        torch.tensor([[2.0, 0.0, 0.5]]),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        puck_goal_displacement_b(env, puck_cfg, base_cfg, (0.1, 0.0, 0.0355)),
        torch.tensor([[-0.1, 0.1, -0.0095]]),
        atol=1e-6,
        rtol=1e-6,
    )


def _contact_env(force_matrix_w: torch.Tensor) -> SimpleNamespace:
    count = force_matrix_w.shape[0]
    base = SimpleNamespace(
        data=SimpleNamespace(root_quat_w=_field(torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(count, 1)))
    )
    sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=_field(force_matrix_w)))
    scene = _Scene(robot=base)
    scene.sensors = {"puck_jaw_contact": sensor}
    return SimpleNamespace(scene=scene)


def test_contact_force_sums_jaws_but_flag_survives_force_cancellation():
    forces = torch.tensor(
        [
            [[[1.0, 2.0, 3.0], [-0.5, 1.0, -1.0]]],
            [[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]],
        ]
    )
    env = _contact_env(forces)
    sensor_cfg = SceneEntityCfg("puck_jaw_contact")
    base_cfg = SceneEntityCfg("robot")

    torch.testing.assert_close(
        puck_jaw_contact_force_b(env, sensor_cfg, base_cfg),
        torch.tensor([[0.5, 3.0, 2.0], [0.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(
        puck_jaw_contact_flag(env, sensor_cfg),
        torch.tensor([[1.0], [1.0]]),
    )


def test_contact_flag_uses_strict_per_jaw_threshold():
    forces = torch.zeros(3, 1, 2, 3)
    forces[0, 0, 0, 0] = 0.04
    forces[1, 0, 0, 0] = 0.05
    forces[2, 0, 0, 0] = 0.0501
    env = _contact_env(forces)

    torch.testing.assert_close(
        puck_jaw_contact_flag(env, SceneEntityCfg("puck_jaw_contact"), threshold=0.05),
        torch.tensor([[0.0], [0.0], [1.0]]),
    )
