import pytest

from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg

from isaaclab_tasks.utils.hydra import resolve_presets

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing import mdp
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    GOAL_HEIGHT,
    GOAL_POSITION,
    GOAL_RADIUS,
    PUCK_HEIGHT,
    PUCK_IN_BOUNDS_RANGE,
    PUCK_INITIAL_POSITION,
    PUCK_MASS,
    PUCK_RADIUS,
    PUCK_SUCCESS_TOLERANCE,
    SO101PlanarPushingEnvCfg,
)
from isaaclab_planar_pushing.tasks.planar_pushing.reset.curriculum import ALL_PHASES


def _term_names(cfg, term_type):
    return {name for name, value in vars(cfg).items() if isinstance(value, term_type)}


def test_puck_and_goal_configuration():
    cfg = resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp"])

    puck = cfg.scene.puck
    assert PUCK_INITIAL_POSITION == (0.20, 0.14, 0.045)
    assert puck.init_state.pos == (0.20, 0.14, 0.045)
    assert puck.spawn.radius == pytest.approx(PUCK_RADIUS)
    assert puck.spawn.height == pytest.approx(PUCK_HEIGHT)
    assert puck.spawn.mass_props.mass == pytest.approx(PUCK_MASS)
    assert puck.spawn.rigid_props is not None
    assert puck.spawn.collision_props is not None
    assert puck.spawn.activate_contact_sensors is True
    assert puck.spawn.visual_material.diffuse_color == pytest.approx((0.05, 0.20, 0.90))

    goal = cfg.scene.goal_marker
    assert goal.init_state.pos == GOAL_POSITION
    assert goal.spawn.radius == pytest.approx(GOAL_RADIUS)
    assert goal.spawn.height == pytest.approx(GOAL_HEIGHT)
    assert goal.spawn.rigid_props is None
    assert goal.spawn.collision_props is None
    assert goal.spawn.mass_props is None
    assert goal.spawn.visual_material.diffuse_color == pytest.approx((0.10, 0.80, 0.10))


def test_scene_is_puck_only():
    cfg = resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp"])

    assert not hasattr(cfg.scene, "vial")
    assert not hasattr(cfg.scene, "rack")
    assert not hasattr(cfg.scene, "moving_jaw_contact")
    assert not hasattr(cfg.scene, "vial_rack_contact")
    for name in ("robot", "puck", "goal_marker", "desk", "puck_jaw_contact", "light", "key_light"):
        assert getattr(cfg.scene, name) is not None
    sensor = cfg.scene.puck_jaw_contact
    assert sensor.prim_path == "{ENV_REGEX_NS}/Puck"
    assert sensor.filter_prim_paths_expr == [
        "{ENV_REGEX_NS}/Robot/gripper",
        "{ENV_REGEX_NS}/Robot/moving_jaw_so101_v1",
    ]
    assert sensor.history_length == 0


def test_observations_include_compact_puck_and_contact_state():
    cfg = resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp"])
    expected = {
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
    }

    assert _term_names(cfg.observations.policy, ObservationTermCfg) == expected
    assert _term_names(cfg.observations.critic, ObservationTermCfg) == expected
    assert cfg.observations.policy.puck_goal_displacement.params["goal_position"] == GOAL_POSITION
    assert cfg.observations.policy.puck_jaw_contact_flag.params["threshold"] == pytest.approx(0.05)


def test_resets_rewards_and_terminations_match_minimal_hybrid_design():
    cfg = resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp"])

    assert _term_names(cfg.events, EventTermCfg) == {"reset_from_dataset"}
    assert cfg.events.reset_from_dataset.func is mdp.ResetFromDataset
    assert cfg.events.reset_from_dataset.params == {
        "dataset_path": str(PLANAR_PUSHING_RESET_DATASET),
        "phase_weights": ALL_PHASES,
        "sequential": False,
    }

    assert _term_names(cfg.rewards, RewardTermCfg) == {
        "behind_puck_progress",
        "puck_goal_proximity",
        "success",
        "puck_lost",
        "action_rate",
        "joint_limits",
    }
    assert cfg.rewards.behind_puck_progress.weight == pytest.approx(1.0)
    assert cfg.rewards.behind_puck_progress.params == {
        "goal_position": GOAL_POSITION,
        "behind_offset": 0.05,
        "scale": 0.01,
    }
    assert cfg.rewards.puck_goal_proximity.weight == pytest.approx(0.1)
    assert cfg.rewards.success.func is mdp.termination_term
    assert cfg.rewards.success.weight == pytest.approx(200.0)
    assert cfg.rewards.puck_lost.func is mdp.termination_term
    assert cfg.rewards.puck_lost.weight == pytest.approx(-50.0)
    assert cfg.rewards.action_rate.weight == pytest.approx(-0.002)
    assert cfg.rewards.joint_limits.weight == pytest.approx(-1.0)

    assert _term_names(cfg.terminations, TerminationTermCfg) == {
        "success",
        "puck_out_of_bounds",
        "unstable_robot",
        "time_out",
    }
    assert cfg.terminations.success.params == {
        "goal_position": GOAL_POSITION,
        "tolerance": PUCK_SUCCESS_TOLERANCE,
        "max_speed": 0.05,
        "stable_steps": 10,
    }
    assert cfg.terminations.puck_out_of_bounds.params["in_bound_range"] == PUCK_IN_BOUNDS_RANGE
    assert cfg.terminations.time_out.time_out is True
