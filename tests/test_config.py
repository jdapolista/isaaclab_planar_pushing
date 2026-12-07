# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Configuration contracts for the state task, with and without the ``sim2real`` preset."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab_tasks.utils.hydra import resolve_presets

import isaaclab_planar_pushing.tasks  # noqa: F401  (registers the tasks)
from isaaclab_planar_pushing.assets import VIAL_USD
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.agents.rsl_rl_ppo_cfg import (
    SO101PlanarPushingPPORunnerCfg,
)
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    BASE_HEIGHT_CORRECTION,
    PREGRASP_GRIPPER_POSITION,
    EventsCfg,
    Sim2RealEventsCfg,
    SO101PlanarPushingEnvCfg,
    _remove_non_gripper_colliders,
)
from isaaclab_planar_pushing.tasks.planar_pushing.reset.curriculum import ALL_PHASES, CANONICAL_START
from isaaclab_planar_pushing.utils import evaluation

TASK_ID = "Isaac-Planar-Pushing-SO101-v0"


def _state(*presets):
    return resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp", *presets])


def test_only_baseline_task_is_registered_with_state_rsl_rl_entry_point():
    ids = sorted(
        spec.id
        for spec in gym.registry.values()
        if str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("isaaclab_planar_pushing.tasks")
    )
    assert ids == [TASK_ID]
    state = gym.spec(TASK_ID).kwargs
    assert state["env_cfg_entry_point"].endswith("env_cfg:SO101PlanarPushingEnvCfg")
    assert state["rsl_rl_cfg_entry_point"].endswith("rsl_rl_ppo_cfg:SO101PlanarPushingPPORunnerCfg")


def test_nominal_state_task():
    cfg = _state()
    assert cfg.scene.num_envs == 4096
    assert cfg.decimation == 4
    assert cfg.sim.dt == pytest.approx(1.0 / 120.0)
    assert cfg.episode_length_s == 20.0
    assert type(cfg.events) is EventsCfg
    assert cfg.events.vial_material.mode == "startup"
    assert cfg.events.reset_from_dataset.params["phase_weights"] == ALL_PHASES
    assert cfg.actions.arm_action.scale == pytest.approx(0.033)
    assert cfg.actions.gripper_action.scale == pytest.approx(0.02)
    assert cfg.scene.robot.init_state.pos == (-0.05, 0.0, 0.0)
    assert cfg.scene.robot.init_state.joint_pos["gripper"] == pytest.approx(PREGRASP_GRIPPER_POSITION)
    assert cfg.scene.robot.spawn.shoulder_response is None
    assert cfg.scene.robot.spawn.hide_camera_housing is False
    assert cfg.scene.vial.spawn.usd_path == str(VIAL_USD)
    assert cfg.scene.vial.spawn.randomize_diameters is False
    for name in ("support", "fixed_jaw_support", "moving_jaw_support"):
        assert getattr(cfg.scene, name) is None
    assert cfg.rewards.jaw_support_force is None
    assert cfg.rewards.approach_progress.params["height_offset"] == 0.0
    assert cfg.rewards.joint_limits.weight < 0


def test_sim2real_state_task():
    cfg = _state("sim2real")
    assert cfg.episode_length_s == 30.0
    assert type(cfg.events) is Sim2RealEventsCfg
    assert cfg.events.vial_material.mode == "reset"
    assert cfg.events.vial_mass.mode == "reset"
    # The dataset's held rows were generated with the base 5 mm lower, so sim2real trains from home only.
    assert cfg.events.reset_from_dataset.params["phase_weights"] == CANONICAL_START
    assert cfg.actions.arm_action.scale["shoulder_lift"] == pytest.approx(0.12)
    assert cfg.actions.arm_action.scale["elbow_flex"] == pytest.approx(0.07)
    assert cfg.scene.robot.init_state.pos == (-0.05, 0.0, BASE_HEIGHT_CORRECTION)
    assert cfg.scene.robot.spawn.shoulder_response == (0.22, 0.1, 0.4)
    assert cfg.scene.vial.spawn.randomize_diameters is True
    assert cfg.scene.support is not None
    assert cfg.scene.fixed_jaw_support.filter_prim_paths_expr == ["{ENV_REGEX_NS}/Desk", "{ENV_REGEX_NS}/Support"]
    assert cfg.rewards.jaw_support_force is not None
    assert cfg.rewards.approach_progress.params["height_offset"] == 0.008


def test_state_runner_observation_groups_exist():
    state = _state()
    for groups in SO101PlanarPushingPPORunnerCfg().obs_groups.values():
        assert all(hasattr(state.observations, group) for group in groups)


@pytest.mark.parametrize("presets", [(), ("sim2real",)])
def test_play_uses_home_starts_and_pins_vial_only_without_sim2real(monkeypatch, presets):
    monkeypatch.setattr(evaluation, "EXACT_EVALUATION_ACTIVE", True)
    cfg = _state(*presets)
    cfg.scene.num_envs = 1024
    material = cfg.events.vial_material.params["static_friction_range"]
    cfg.play_mode()
    assert cfg.scene.num_envs == 1024
    assert cfg.events.reset_from_dataset.params["sequential"] is True
    assert cfg.events.reset_from_dataset.params["phase_weights"] == CANONICAL_START
    expected = material if presets else (0.7, 0.7)
    assert cfg.events.vial_material.params["static_friction_range"] == expected


def test_reset_generator_uses_the_nominal_state_scene():
    from isaaclab_planar_pushing.tasks.planar_pushing.reset.generator import _generator_env_cfg

    cfg = _generator_env_cfg(8, "cpu", "newton_mjwarp")
    assert cfg.scene.num_envs == 8
    assert cfg.events.reset_from_dataset is None
    assert cfg.events.vial_mass.params["mass_distribution_params"] == (0.02, 0.02)
    assert cfg.rewards is None and cfg.terminations is None


def test_only_jaw_and_camera_mount_colliders_remain():
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    for link in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"):
        body = UsdGeom.Xform.Define(stage, f"/Robot/{link}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        mesh = UsdGeom.Mesh.Define(stage, f"/Robot/{link}/collisions/mesh").GetPrim()
        UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
    camera = UsdGeom.Cube.Define(stage, "/Robot/gripper/collisions/camera_mount/Cube").GetPrim()
    UsdPhysics.CollisionAPI.Apply(camera)
    _remove_non_gripper_colliders(root)
    kept = {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    assert kept == {
        "/Robot/gripper/collisions/mesh",
        "/Robot/moving_jaw_so101_v1/collisions/mesh",
        "/Robot/gripper/collisions/camera_mount/Cube",
    }


def test_rolling_resistance_only_enables_support_contacts():
    from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import configure_support_rolling_contacts

    builder = SimpleNamespace(
        shape_label=[
            "/env_0/Support/geometry",
            "/env_0/Desk/collision",
            "/env_0/Vial/body_collider",
            "/env_0/Robot/gripper/collision",
            "/env_0/Rack/collision",
            "/env_1/Support/geometry",
        ],
        shape_world=[0, 0, 0, 0, 0, 1],
        shape_material_mu_rolling=[0.05] * 6,
        shape_material_mu_torsional=[0.005] * 6,
        custom_attributes={"mujoco:condim": SimpleNamespace(values={i: 3 for i in range(6)})},
    )
    configure_support_rolling_contacts(builder, (0.0002, 0.002), (0.001, 0.005))
    assert list(builder.custom_attributes["mujoco:condim"].values.values()) == [6, 6, 3, 3, 3, 6]
    assert 0.0002 <= builder.shape_material_mu_rolling[0] <= 0.002
    assert builder.shape_material_mu_rolling[2:5] == [0.0, 0.0, 0.0]
