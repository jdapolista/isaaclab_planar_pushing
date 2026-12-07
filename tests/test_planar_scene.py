import pytest

from isaaclab_tasks.utils.hydra import resolve_presets

from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    GOAL_HEIGHT,
    GOAL_POSITION,
    GOAL_RADIUS,
    PUCK_HEIGHT,
    PUCK_INITIAL_POSITION,
    PUCK_MASS,
    PUCK_RADIUS,
    SO101PlanarPushingEnvCfg,
)


def test_preview_puck_and_goal_configuration():
    cfg = resolve_presets(SO101PlanarPushingEnvCfg(), ["newton_mjwarp"])

    puck = cfg.scene.puck
    assert puck.init_state.pos == PUCK_INITIAL_POSITION
    assert puck.spawn.radius == pytest.approx(PUCK_RADIUS)
    assert puck.spawn.height == pytest.approx(PUCK_HEIGHT)
    assert puck.spawn.mass_props.mass == pytest.approx(PUCK_MASS)
    assert puck.spawn.rigid_props is not None
    assert puck.spawn.collision_props is not None
    assert puck.spawn.activate_contact_sensors is True
    assert puck.spawn.visual_material.diffuse_color == pytest.approx(
        (0.05, 0.20, 0.90)
    )

    goal = cfg.scene.goal_marker
    assert goal.init_state.pos == GOAL_POSITION
    assert goal.spawn.radius == pytest.approx(GOAL_RADIUS)
    assert goal.spawn.height == pytest.approx(GOAL_HEIGHT)
    assert goal.spawn.rigid_props is None
    assert goal.spawn.collision_props is None
    assert goal.spawn.mass_props is None
    assert goal.spawn.visual_material.diffuse_color == pytest.approx(
        (0.10, 0.80, 0.10)
    )