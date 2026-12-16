# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for project-specific event terms."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from isaaclab.managers import EventTermCfg, SceneEntityCfg

from isaaclab_planar_pushing.tasks.planar_pushing.mdp import events
from isaaclab_planar_pushing.tasks.planar_pushing.mdp.events import ResetFromDataset, reset_joints_to_default
from isaaclab_planar_pushing.tasks.planar_pushing.reset.dataset import save_reset_dataset


def _field(value: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(torch=value)


def _reset_states() -> dict[str, torch.Tensor]:
    rows = 768
    base = torch.arange(rows * 6, dtype=torch.float32).reshape(rows, 6)
    puck_pose = torch.zeros(rows, 7)
    puck_pose[:, :3] = torch.arange(rows, dtype=torch.float32)[:, None] + torch.tensor([0.1, 0.2, 0.3])
    puck_pose[:, 6] = 1.0
    return {
        "joint_position": base,
        "joint_velocity": base + 100.0,
        "joint_target": base + 200.0,
        "puck_pose": puck_pose,
        "puck_velocity": base + 300.0,
        "phase": torch.cat((torch.zeros(128, dtype=torch.long), torch.arange(1, 6).repeat(128))),
        "difficulty": torch.linspace(0.0, 1.0, rows),
        "source_id": torch.cat((torch.arange(128), torch.arange(128, 256).repeat_interleave(5))),
    }


class _Scene(dict):
    def __init__(self, *args, env_origins: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.env_origins = env_origins


def _reset_term(tmp_path, phase_weights):
    path = tmp_path / "resets.pt"
    save_reset_dataset(path, _reset_states(), generator={"seed": 7}, validation={"passed": True})
    robot = SimpleNamespace(
        write_joint_position_to_sim_index=MagicMock(),
        write_joint_velocity_to_sim_index=MagicMock(),
        set_joint_position_target_index=MagicMock(),
        set_joint_velocity_target_index=MagicMock(),
    )
    puck = SimpleNamespace(
        write_root_pose_to_sim_index=MagicMock(),
        write_root_velocity_to_sim_index=MagicMock(),
    )
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 100.0, 1000.0], [20.0, 200.0, 2000.0]])
    scene = _Scene(robot=robot, puck=puck, env_origins=origins)
    env = SimpleNamespace(num_envs=3, device="cpu", scene=scene)
    params = {"dataset_path": str(path), "phase_weights": phase_weights}
    cfg = EventTermCfg(func=ResetFromDataset, mode="reset", params=params)
    return ResetFromDataset(cfg, env), env, params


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


def test_dataset_reset_sequentially_restores_one_complete_row_and_only_selected_envs(tmp_path):
    term, env, params = _reset_term(tmp_path, (0.0, 1.0, 0.0, 1.0, 0.0, 0.0))
    ids = torch.tensor([2, 0])
    env._so101_reset_row = torch.full((3,), -1, dtype=torch.long)
    env._so101_reset_phase = torch.full((3,), -1, dtype=torch.long)
    env._so101_reset_puck_pose = torch.full((3, 7), -1.0)

    term(env, ids, **params, sequential=True)

    rows = torch.tensor([128, 130])
    states = term.states
    robot = env.scene["robot"]
    expected_robot_calls = (
        (robot.write_joint_position_to_sim_index, "position", states["joint_position"][rows]),
        (robot.write_joint_velocity_to_sim_index, "velocity", states["joint_velocity"][rows]),
        (robot.set_joint_position_target_index, "target", states["joint_target"][rows]),
        (robot.set_joint_velocity_target_index, "target", states["joint_velocity"][rows]),
    )
    for method, argument, expected in expected_robot_calls:
        torch.testing.assert_close(method.call_args.kwargs[argument], expected)
        torch.testing.assert_close(method.call_args.kwargs["env_ids"], ids)

    local_pose = states["puck_pose"][rows]
    expected_world_pose = local_pose.clone()
    expected_world_pose[:, :3] += env.scene.env_origins[ids]
    pose_call = env.scene["puck"].write_root_pose_to_sim_index.call_args.kwargs
    velocity_call = env.scene["puck"].write_root_velocity_to_sim_index.call_args.kwargs
    torch.testing.assert_close(pose_call["root_pose"], expected_world_pose)
    torch.testing.assert_close(pose_call["root_pose"][:, 3:], local_pose[:, 3:])
    torch.testing.assert_close(velocity_call["root_velocity"], states["puck_velocity"][rows])
    torch.testing.assert_close(pose_call["env_ids"], ids)
    torch.testing.assert_close(velocity_call["env_ids"], ids)

    torch.testing.assert_close(env._so101_reset_row[ids], rows)
    torch.testing.assert_close(env._so101_reset_phase[ids], states["phase"][rows])
    assert env._so101_reset_artifact_metadata == {
        "schema_version": 2,
        "source_schema_version": 2,
        "known": True,
        "layout": "phase0_bank_then_phase1_5_groups",
        "start_semantics": "independent_measured_variable_home",
        "phase0_connected_to_later": False,
        "later_phases_connected": True,
    }
    torch.testing.assert_close(env._so101_reset_puck_pose[ids], local_pose)
    assert env._so101_reset_row[1].item() == -1
    assert env._so101_reset_phase[1].item() == -1
    torch.testing.assert_close(env._so101_reset_puck_pose[1], torch.full((7,), -1.0))

    term(env, torch.tensor([1]), **params, sequential=True)
    assert env._so101_reset_row[1].item() == 133


def test_dataset_reset_random_sampling_uses_balanced_weights(tmp_path, monkeypatch):
    term, env, params = _reset_term(tmp_path, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    sampled_rows = torch.tensor([5, 0])
    multinomial = MagicMock(return_value=sampled_rows)
    monkeypatch.setattr(events.torch, "multinomial", multinomial)

    term(env, torch.tensor([0, 2]), **params)

    multinomial.assert_called_once()
    torch.testing.assert_close(multinomial.call_args.args[0], term.row_weights)
    assert multinomial.call_args.args[1] == 2
    assert multinomial.call_args.kwargs == {"replacement": True}
    torch.testing.assert_close(env._so101_reset_row[[0, 2]], sampled_rows)
