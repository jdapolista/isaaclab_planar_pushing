# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for project-specific event terms."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_planar_pushing.tasks.planar_pushing.mdp.events import reset_joints_to_default


def _field(value: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(torch=value)


def test_reset_joints_to_default_synchronizes_state_and_targets_for_selected_ids():
    default_position = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    default_velocity = -default_position
    robot = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=_field(default_position),
            default_joint_vel=_field(default_velocity),
        ),
        write_joint_position_to_sim_index=MagicMock(),
        write_joint_velocity_to_sim_index=MagicMock(),
        set_joint_position_target_index=MagicMock(),
        set_joint_velocity_target_index=MagicMock(),
    )
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": robot})
    env_ids = torch.tensor([3, 1])
    joint_ids = torch.tensor([4, 2, 0])
    asset_cfg = SceneEntityCfg("robot", joint_ids=joint_ids)

    reset_joints_to_default(env, env_ids, asset_cfg)

    expected_position = default_position[env_ids][:, joint_ids]
    expected_velocity = default_velocity[env_ids][:, joint_ids]
    calls = (
        (robot.write_joint_position_to_sim_index, "position", expected_position),
        (robot.write_joint_velocity_to_sim_index, "velocity", expected_velocity),
        (robot.set_joint_position_target_index, "target", expected_position),
        (robot.set_joint_velocity_target_index, "target", expected_velocity),
    )
    for method, value_name, expected in calls:
        method.assert_called_once()
        kwargs = method.call_args.kwargs
        torch.testing.assert_close(kwargs[value_name], expected)
        torch.testing.assert_close(kwargs["env_ids"], env_ids)
        torch.testing.assert_close(kwargs["joint_ids"], joint_ids)
