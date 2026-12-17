# Copyright (c) 2026 JD Apolista
# SPDX-License-Identifier: BSD-3-Clause

"""Behavioral tests for the minimal-hybrid planar-pushing rewards and success contract."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab_planar_pushing.tasks.planar_pushing.mdp import rewards, task, terminations


def _field(value: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(torch=value)


class _Scene(dict):
    def __init__(self, values, env_origins):
        super().__init__(values)
        self.env_origins = env_origins


def test_planar_goal_distance_and_behind_target_use_environment_local_goal():
    puck_position_w = torch.tensor([[10.20, 20.14, 0.045]])
    scene = _Scene(
        {"puck": SimpleNamespace(data=SimpleNamespace(root_pos_w=_field(puck_position_w)))},
        env_origins=torch.tensor([[10.0, 20.0, 0.0]]),
    )
    env = SimpleNamespace(scene=scene)
    goal = (0.10, 0.00, 0.0355)

    assert task.puck_goal_distance(env, goal).item() == pytest.approx(math.hypot(0.10, 0.14), abs=2.0e-6)
    direction = torch.tensor([[-0.10, -0.14]])
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    torch.testing.assert_close(task.behind_puck_target_w(env, goal), puck_position_w[:, :2] - 0.05 * direction)


def _behind_reward(monkeypatch, count=2):
    reward = rewards.behind_puck_progress.__new__(rewards.behind_puck_progress)
    reward.previous_distance = torch.full((count,), float("nan"))
    pusher = torch.zeros(count, 3)
    target = torch.full((count, 2), 0.20)
    monkeypatch.setattr(rewards, "grasp_center_w", lambda env: pusher)
    monkeypatch.setattr(rewards, "behind_puck_target_w", lambda env, goal_position, offset: target)
    return reward, pusher


def test_behind_puck_progress_is_an_exact_cycle_safe_potential(monkeypatch):
    reward, pusher = _behind_reward(monkeypatch)

    assert reward(None, (0.1, 0.0, 0.0355)).tolist() == [0.0, 0.0]
    pusher[:, :2] += 0.005
    toward = reward(None, (0.1, 0.0, 0.0355))
    pusher[:, :2] -= 0.005
    away = reward(None, (0.1, 0.0, 0.0355))
    assert toward.tolist() == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)], abs=2.0e-6)
    torch.testing.assert_close(toward + away, torch.zeros(2), atol=2.0e-6, rtol=0.0)

    pusher[:, :2] -= 0.02
    assert bool((reward(None, (0.1, 0.0, 0.0355)) < -1.0).all()), "transitions are not clipped"


def test_behind_puck_progress_partial_reset_clears_only_selected_history(monkeypatch):
    reward, pusher = _behind_reward(monkeypatch, count=3)
    reward(None, (0.1, 0.0, 0.0355))
    reward.reset(torch.tensor([1]))
    pusher[:, :2] += 0.005

    values = reward(None, (0.1, 0.0, 0.0355))
    assert values.tolist() == pytest.approx([math.sqrt(0.5), 0.0, math.sqrt(0.5)], abs=2.0e-6)


def test_puck_goal_proximity_is_positive_exponential(monkeypatch):
    monkeypatch.setattr(rewards, "puck_goal_distance", lambda env, goal_position: torch.tensor([0.0, 0.10, 0.20]))
    values = rewards.puck_goal_proximity(None, (0.1, 0.0, 0.0355), std=0.10)
    torch.testing.assert_close(values, torch.tensor([1.0, math.exp(-1.0), math.exp(-2.0)]))


def test_terminal_reward_reads_selected_flag_even_when_timeout_is_simultaneous():
    flags = {"success": torch.tensor([True, False]), "puck_out_of_bounds": torch.tensor([False, True])}
    manager = SimpleNamespace(
        get_term=lambda name: flags[name],
        time_outs=torch.tensor([True, True]),
    )
    env = SimpleNamespace(termination_manager=manager)

    assert rewards.termination_term(env, "success").tolist() == [1.0, 0.0]
    assert rewards.termination_term(env, "puck_out_of_bounds").tolist() == [0.0, 1.0]


def _success_term(count=2):
    term = terminations.puck_goal_success.__new__(terminations.puck_goal_success)
    term.stable_count = torch.zeros(count, dtype=torch.long)
    return term


def test_puck_goal_success_requires_ten_stable_steps_and_resets_on_violation(monkeypatch):
    distance = torch.tensor([0.010, 0.010])
    velocity = torch.zeros(2, 3)
    puck = SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=_field(velocity)))
    env = SimpleNamespace(scene={"puck": puck}, extras={})
    monkeypatch.setattr(terminations, "puck_goal_distance", lambda env, goal_position: distance)
    term = _success_term()

    for _ in range(9):
        assert not term(env, (0.1, 0.0, 0.0355)).any()
    assert term(env, (0.1, 0.0, 0.0355)).tolist() == [True, True]

    velocity[0, 0] = 0.05
    distance[1] = 0.016
    assert term(env, (0.1, 0.0, 0.0355)).tolist() == [False, False]
    assert term.stable_count.tolist() == [0, 0]


def test_puck_goal_success_partial_reset_clears_only_selected_count():
    term = _success_term(count=3)
    term.stable_count[:] = torch.tensor([4, 5, 6])
    term.reset(torch.tensor([1]))
    assert term.stable_count.tolist() == [4, 0, 6]
