# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Positive contract for the baseline task registration."""

import gymnasium as gym

import isaaclab_planar_pushing.tasks  # noqa: F401

TASK_ID = "Isaac-Planar-Pushing-SO101-v0"


def test_baseline_task_registration():
    spec = gym.spec(TASK_ID)

    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == (
        "isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg:SO101PlanarPushingEnvCfg"
    )
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == (
        "isaaclab_planar_pushing.tasks.planar_pushing.config.so101.agents.rsl_rl_ppo_cfg:SO101PlanarPushingPPORunnerCfg"
    )
    assert spec.kwargs["default_agent"] == "rsl_rl"
