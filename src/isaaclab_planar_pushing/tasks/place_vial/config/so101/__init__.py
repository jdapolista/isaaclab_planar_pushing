# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""SO-101 state vial-placement task registration."""

import gymnasium as gym

_PACKAGE = "isaaclab_planar_pushing.tasks.place_vial.config.so101"

gym.register(
    id="Isaac-Place-Vial-SO101-Baseline-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_PACKAGE}.env_cfg:SO101VialEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_PACKAGE}.agents.rsl_rl_ppo_cfg:SO101StatePPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
