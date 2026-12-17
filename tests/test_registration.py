# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Positive contracts for task and command-line registration."""

import tomllib
from pathlib import Path

import gymnasium as gym

import isaaclab_planar_pushing.tasks  # noqa: F401

TASK_ID = "Isaac-Planar-Pushing-SO101-v0"


def test_planar_pushing_task_registration():
    spec = gym.spec(TASK_ID)

    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == (
        "isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg:SO101PlanarPushingEnvCfg"
    )
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == (
        "isaaclab_planar_pushing.tasks.planar_pushing.config.so101.agents.rsl_rl_ppo_cfg:SO101PlanarPushingPPORunnerCfg"
    )
    assert spec.kwargs["default_agent"] == "rsl_rl"


def test_planar_pushing_reset_cli_registrations_replace_legacy_names():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    scripts = project["project"]["scripts"]

    assert scripts["generate-planar-pushing-resets"].endswith("reset.generator:generate_main")
    assert scripts["view-planar-pushing-resets"].endswith("reset.generator:view_main")
    assert "generate-so101-resets" not in scripts
    assert "view-so101-resets" not in scripts
