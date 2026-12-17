# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Configuration contracts for nominal wrist-camera policy distillation."""

import importlib
from types import ModuleType, SimpleNamespace

import pytest
import torch

from isaaclab_tasks.utils.hydra import resolve_presets

from isaaclab_planar_pushing.tasks.planar_pushing import mdp
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.agents.rsl_rl_ppo_cfg import (
    SO101PlanarPushingPPORunnerCfg,
)
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    ARM_JOINTS,
    JOINTS,
    PolicyStateGroupCfg,
    SO101PlanarPushingEnvCfg,
)
from isaaclab_planar_pushing.tasks.planar_pushing.reset.curriculum import HOME_START

CAMERA_MODULE = "isaaclab_planar_pushing.tasks.planar_pushing.config.so101.camera_env_cfg"
DISTILLATION_MODULE = "isaaclab_planar_pushing.tasks.planar_pushing.config.so101.agents.rsl_rl_distillation_cfg"
CAMERA_PRIM_PATH = "{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole"
POLICY_STATE_TERMS = (
    "joint_pos",
    "joint_vel",
    "joint_target",
    "previous_action",
    "end_effector",
    "puck_position",
    "puck_linear_velocity",
    "puck_goal_displacement",
    "puck_jaw_contact_force",
    "puck_jaw_contact_flag",
)


def _production_module(name: str) -> ModuleType:
    if importlib.util.find_spec(name) is None:
        pytest.fail(f"Camera distillation production module is not implemented: {name}", pytrace=False)
    return importlib.import_module(name)


def _camera():
    module = _production_module(CAMERA_MODULE)
    cfg_type = getattr(module, "SO101PlanarPushingCameraEnvCfg", None)
    assert cfg_type is not None, "camera_env_cfg must expose SO101PlanarPushingCameraEnvCfg"
    return resolve_presets(cfg_type(), ["newton_mjwarp", "newton_renderer"])


def _distillation():
    module = _production_module(DISTILLATION_MODULE)
    cfg_type = getattr(module, "SO101CameraDistillationRunnerCfg", None)
    assert cfg_type is not None, "rsl_rl_distillation_cfg must expose SO101CameraDistillationRunnerCfg"
    return module, cfg_type()


def _observation_term_names(group) -> tuple[str, ...]:
    return tuple(name for name, value in vars(group).items() if hasattr(value, "func"))


def test_nominal_camera_is_persistent_rgb_overscan_at_policy_rate():
    cfg = _camera()
    camera = cfg.scene.wrist_camera

    assert camera.prim_path == CAMERA_PRIM_PATH
    assert camera.data_types == ["rgb"]
    assert (camera.width, camera.height) == (80, 60)
    assert camera.update_period == pytest.approx(1.0 / 30.0)
    assert camera.update_latest_camera_pose is True

    image = cfg.observations.wrist_rgb.image
    assert image.func is mdp.wrist_rgb
    assert image.params["sensor_cfg"].name == "wrist_camera"
    assert image.params["projection_size"] == (48, 64)
    assert image.params["history_length"] == 2


def test_student_observations_are_rgb_and_23_value_deployable_proprioception():
    cfg = _camera()
    observations = cfg.observations

    assert _observation_term_names(observations.wrist_rgb) == ("image",)
    assert _observation_term_names(observations.proprioception) == (
        "joint_pos",
        "joint_vel",
        "joint_target",
        "previous_action",
    )
    assert observations.proprioception.concatenate_terms is True

    proprioception = observations.proprioception
    assert proprioception.joint_pos.func is mdp.encoder_joint_pos
    assert proprioception.joint_vel.func is mdp.joint_vel
    assert proprioception.joint_target.func is mdp.encoder_joint_target
    assert proprioception.previous_action.func is mdp.last_action
    for term in (proprioception.joint_pos, proprioception.joint_vel, proprioception.joint_target):
        assert term.params["asset_cfg"].joint_names == JOINTS
    assert (len(JOINTS), len(JOINTS), len(JOINTS), len(ARM_JOINTS)) == (6, 6, 6, 5)
    assert sum((len(JOINTS), len(JOINTS), len(JOINTS), len(ARM_JOINTS))) == 23


def test_teacher_state_exactly_preserves_the_state_policy_terms_and_order():
    camera = _camera()
    state = resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp"])
    teacher_state = camera.observations.teacher_state

    assert type(teacher_state) is PolicyStateGroupCfg
    assert _observation_term_names(teacher_state) == POLICY_STATE_TERMS
    assert _observation_term_names(state.observations.policy) == POLICY_STATE_TERMS
    assert teacher_state.to_dict() == state.observations.policy.to_dict()


def test_camera_play_mode_is_clean_and_retains_state_home_start_contract():
    cfg = _camera()
    cfg.scene.num_envs = 1024

    cfg.play_mode()

    assert cfg.observations.wrist_rgb.enable_corruption is False
    assert cfg.observations.proprioception.enable_corruption is False
    assert cfg.events.reset_from_dataset.params["phase_weights"] == HOME_START
    assert cfg.events.reset_from_dataset.params["sequential"] is False
    assert cfg.scene.num_envs == 16


def test_distillation_runner_matches_model_400_and_tutorial_student_contract():
    _, cfg = _distillation()
    teacher_actor = SO101PlanarPushingPPORunnerCfg().actor

    assert cfg.obs_groups == {
        "student": ["wrist_rgb", "proprioception"],
        "teacher": ["teacher_state"],
    }
    assert cfg.clip_actions == pytest.approx(1.0)
    assert len(ARM_JOINTS) == 5
    assert cfg.teacher.to_dict() == teacher_actor.to_dict()

    assert cfg.student.class_name == "CNNModel"
    assert cfg.student.cnn_cfg.output_channels == [16, 32, 32]
    assert cfg.student.cnn_cfg.kernel_size == [5, 3, 3]
    assert cfg.student.cnn_cfg.stride == [2, 2, 2]
    assert cfg.student.cnn_cfg.activation == "elu"
    assert cfg.student.hidden_dims == [256, 128]
    assert cfg.student.activation == "elu"
    assert cfg.student.obs_normalization is True
    assert cfg.student.distribution_cfg.init_std == pytest.approx(0.05)
    assert cfg.student.distribution_cfg.std_type == "log"

    assert cfg.seed == 42
    assert cfg.num_steps_per_env == 32
    assert cfg.max_iterations == 1600
    assert cfg.save_interval == 100
    assert cfg.experiment_name == "so101_planar_pushing_camera_distillation"
    assert cfg.run_name == ""
    assert cfg.algorithm.class_name.endswith(":BoundedTeacherDistillation")
    assert cfg.algorithm.num_learning_epochs == 4
    assert cfg.algorithm.learning_rate == pytest.approx(5.0e-4)
    assert cfg.algorithm.gradient_length == 1
    assert cfg.algorithm.max_grad_norm == pytest.approx(1.0)
    assert cfg.algorithm.loss_type == "mse"


def test_distillation_labels_are_bounded_to_the_executed_five_action_range():
    module, cfg = _distillation()
    algorithm_type = getattr(module, "BoundedTeacherDistillation", None)
    assert algorithm_type is not None
    assert cfg.algorithm.class_name.endswith(":BoundedTeacherDistillation")

    algorithm = object.__new__(algorithm_type)
    algorithm.student = lambda obs, stochastic_output: torch.full((obs.shape[0], 5), 0.25)
    algorithm.teacher = lambda obs: torch.tensor([[4.0, -3.0, 2.0, -2.0, 0.5]]).expand(obs.shape[0], -1)
    algorithm.transition = SimpleNamespace()

    actions = algorithm.act(torch.zeros(3, 1))

    assert torch.equal(actions, torch.full((3, 5), 0.25))
    expected_labels = torch.tensor([[1.0, -1.0, 1.0, -1.0, 0.5]]).expand(3, -1)
    assert torch.equal(algorithm.transition.privileged_actions, expected_labels)
