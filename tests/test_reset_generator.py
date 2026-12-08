# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

import pytest
import torch

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    PLANAR_PUSHING_INITIAL_JOINT_POSITION,
    PUCK_INITIAL_POSITION,
)
from isaaclab_planar_pushing.tasks.planar_pushing.reset.generator import (
    CANONICAL_PUCK_XY_HALF_RANGE,
    GeneratorCfg,
    _build_parser,
    _build_view_parser,
    _cfg_from_args,
    _parse_args,
    _validate_view_args,
    _viewer_env_cfg,
    active_rollout_mask,
    canonical_phase_states,
    canonical_post_restore_mask,
    canonical_post_restore_metrics,
    classify_push_phase,
    consecutive_counts,
    control_step_ratio,
    is_control_boundary,
    local_tcp_targets,
    progress_geometry,
    update_force_envelope,
)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"seed": -1}, "seed"),
        ({"rows_per_phase": 0}, "rows_per_phase"),
        ({"batch_size": True}, "batch_size"),
        ({"tcp_height": 0.0}, "tcp_height"),
        ({"ik_noise_std": float("nan")}, "ik_noise_std"),
        ({"ik_joint_margin": -0.1}, "ik_joint_margin"),
        ({"contact_force_threshold": 0.0}, "contact_force_threshold"),
        ({"max_contact_force": 0.04}, "max_contact_force"),
        ({"canonical_joint_position_drift_max": 0.0}, "canonical_joint_position_drift_max"),
        ({"canonical_puck_orientation_drift_max": -0.1}, "canonical_puck_orientation_drift_max"),
        ({"canonical_joint_speed_max": 0.0}, "canonical_joint_speed_max"),
        ({"canonical_puck_linear_speed_max": float("nan")}, "canonical_puck_linear_speed_max"),
        ({"batch_size": 2, "max_attempts": 3}, "must cover"),
        ({"early_progress": (0.4, 0.2)}, "early_progress"),
        ({"late_progress": (0.3, 0.5)}, "nonoverlapping"),
        ({"near_goal_progress": (float("nan"), 1.0)}, "near_goal_progress"),
    ),
)
def test_generator_config_rejects_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GeneratorCfg(**kwargs)


def test_generator_defaults_are_small_canonical_feasibility_controls():
    cfg = GeneratorCfg()

    assert cfg.rows_per_phase == 128
    assert cfg.batch_size < cfg.rows_per_phase
    assert pytest.approx(0.010) == CANONICAL_PUCK_XY_HALF_RANGE
    assert cfg.puck_xy_half_range == pytest.approx(0.010)
    assert cfg.tcp_height == pytest.approx(0.055)
    assert cfg.approach_step == pytest.approx(0.002)
    assert cfg.contact_force_threshold == pytest.approx(0.05)
    assert cfg.canonical_joint_position_drift_max == pytest.approx(0.005)
    assert cfg.canonical_puck_position_drift_max == pytest.approx(0.0001)
    assert cfg.canonical_puck_orientation_drift_max == pytest.approx(0.001)
    assert cfg.canonical_joint_speed_max == pytest.approx(0.020)
    assert cfg.canonical_puck_linear_speed_max == pytest.approx(0.001)
    assert cfg.canonical_puck_angular_speed_max == pytest.approx(0.005)
    assert cfg.max_attempts == 256
    assert cfg.batch_size * cfg.max_attempts == 16 * cfg.rows_per_phase
    assert cfg.early_progress[1] < cfg.late_progress[0] < cfg.late_progress[1] < cfg.near_goal_progress[0]


def test_canonical_phase_state_is_exact_fixed_home_with_zero_velocities():
    target = torch.tensor([PLANAR_PUSHING_INITIAL_JOINT_POSITION])
    puck_quaternion = torch.tensor([[0.0, 0.0, 0.0, 2.0]])

    states = canonical_phase_states(target, puck_quaternion)

    torch.testing.assert_close(states["joint_position"], target)
    torch.testing.assert_close(states["joint_target"], target)
    torch.testing.assert_close(states["joint_velocity"], torch.zeros_like(target))
    torch.testing.assert_close(states["puck_pose"][0, :3], torch.tensor(PUCK_INITIAL_POSITION))
    torch.testing.assert_close(states["puck_pose"][0, 3:7], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(states["puck_velocity"], torch.zeros(1, 6))
    assert states["phase"].tolist() == [0]
    assert states["difficulty"].tolist() == [0.0]


def test_post_restore_validation_rejects_pose_drift_and_residual_motion():
    canonical_joint = torch.zeros(3, 6)
    canonical_puck = torch.tensor([[0.2, 0.14, 0.045, 0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
    measured_joint = canonical_joint.clone()
    measured_joint[1, 0] = 0.02
    joint_velocity = torch.zeros(3, 6)
    measured_puck = canonical_puck.clone()
    measured_puck[2, 0] += 0.003
    puck_velocity = torch.zeros(3, 6)

    metrics = canonical_post_restore_metrics(
        measured_joint,
        joint_velocity,
        measured_puck,
        puck_velocity,
        canonical_joint,
        canonical_puck,
    )
    valid = canonical_post_restore_mask(
        metrics,
        joint_position_drift_max=0.01,
        puck_position_drift_max=0.001,
        puck_orientation_drift_max=0.01,
        joint_speed_max=0.02,
        puck_linear_speed_max=0.001,
        puck_angular_speed_max=0.005,
    )

    torch.testing.assert_close(metrics["joint_position_drift"], torch.tensor([0.0, 0.02, 0.0]))
    torch.testing.assert_close(metrics["puck_position_drift"], torch.tensor([0.0, 0.0, 0.003]))
    assert valid.tolist() == [True, False, False]


def test_local_tcp_targets_do_not_include_clone_world_origins():
    local_xy = torch.tensor([[0.20, 0.14], [0.20, 0.14]])
    clone_origins = torch.tensor([[0.0, 0.0], [0.9, 0.0]])

    targets = local_tcp_targets(local_xy, 0.055)

    torch.testing.assert_close(targets, torch.tensor([[0.20, 0.14, 0.055], [0.20, 0.14, 0.055]]))
    assert not torch.equal(targets[:, :2], local_xy + clone_origins)


def test_active_rollout_mask_freezes_completed_and_exhausted_clones():
    valid = torch.tensor([True, True, True, False])
    completed = torch.tensor([True, False, False, False])
    travelled = torch.tensor([0.2, 0.4, 0.5, 0.1])
    path_distance = torch.tensor([0.5, 0.5, 0.5, 0.5])

    assert active_rollout_mask(valid, completed, travelled, path_distance).tolist() == [False, True, False, False]


def test_consecutive_counts_match_resetting_success_predicate():
    counts = torch.tensor([2, 2, 0])
    predicate = torch.tensor([True, False, True])

    assert consecutive_counts(counts, predicate).tolist() == [3, 0, 1]


def test_separate_five_sample_windows_never_form_ten_consecutive_samples():
    count = torch.zeros(1, dtype=torch.long)
    maximum = 0
    for stable in [True] * 5 + [False] + [True] * 5:
        count = consecutive_counts(count, torch.tensor([stable]))
        maximum = max(maximum, int(count.item()))

    assert maximum == 5
    assert count.item() == 5


def test_control_boundary_schedule_uses_derived_decimation():
    ratio = control_step_ratio(1.0 / 30.0, 1.0 / 120.0)

    assert ratio == 4
    assert [step for step in range(1, 13) if is_control_boundary(step, ratio)] == [4, 8, 12]
    with pytest.raises(ValueError, match="positive integer"):
        control_step_ratio(0.03, 0.008)


def test_force_envelope_checks_every_monitored_physics_frame():
    maximum = torch.tensor([1.0, 2.0])
    observed = torch.tensor([6.0, 100.0])
    monitored = torch.tensor([True, False])

    updated, rejected = update_force_envelope(maximum, observed, monitored, limit=5.0)

    torch.testing.assert_close(updated, torch.tensor([6.0, 2.0]))
    assert rejected.tolist() == [True, False]


def test_progress_geometry_projects_and_measures_lateral_error():
    start = torch.tensor([[0.20, 0.14], [0.0, 0.0]])
    goal = torch.tensor([[0.10, 0.00], [2.0, 0.0]])
    current = torch.tensor([[0.15, 0.07], [0.5, -0.2]])

    progress, lateral = progress_geometry(start, goal, current)

    torch.testing.assert_close(progress, torch.tensor([0.5, 0.25]))
    torch.testing.assert_close(lateral, torch.tensor([0.0, 0.2]), atol=1.0e-6, rtol=0.0)


def test_progress_geometry_rejects_degenerate_path():
    with pytest.raises(ValueError, match="must differ"):
        progress_geometry(torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2))


def test_phase_classification_has_stable_contact_and_disjoint_progress_bands():
    cfg = GeneratorCfg()

    assert classify_push_phase(0.0, False, cfg) is None
    assert classify_push_phase(0.2, False, cfg, puck_displacement=0.02) == 3
    assert classify_push_phase(0.0, True, cfg, puck_displacement=0.001) == 2
    assert classify_push_phase(0.0, True, cfg, puck_displacement=0.02) is None
    assert classify_push_phase(0.2, True, cfg, puck_displacement=0.02) == 3
    assert classify_push_phase(0.5, True, cfg, puck_displacement=0.02) == 4
    assert classify_push_phase(0.9, True, cfg, puck_displacement=0.02) == 5
    assert classify_push_phase(0.4, True, cfg, puck_displacement=0.02) is None


@pytest.mark.parametrize(
    ("argv", "expected"),
    ((["presets=newton_mjwarp"], "newton_mjwarp"), (["--presets", "physx"], "physx"), ([], "newton_mjwarp")),
)
def test_reset_scripts_accept_the_isaaclab_presets_syntax(argv, expected):
    parser = argparse.ArgumentParser()
    parser.add_argument("--presets", default="newton_mjwarp")

    assert _parse_args(parser, argv).presets == expected
    with pytest.raises(SystemExit):
        _parse_args(parser, ["--bogus"])


def test_cli_builds_valid_one_rollout_feasibility_config(tmp_path):
    args = _parse_args(
        _build_parser(launcher=False),
        [
            "--output",
            str(tmp_path / "spike.pt"),
            "--rows-per-phase=1",
            "--batch-size=1",
            "--tcp-height=0.047",
            "--max-attempts=1",
            "presets=newton_mjwarp",
        ],
    )
    cfg = _cfg_from_args(args)

    assert cfg.output == tmp_path / "spike.pt"
    assert cfg.rows_per_phase == cfg.batch_size == 1
    assert cfg.tcp_height == pytest.approx(0.047)
    assert cfg.max_attempts == 1
    assert args.presets == "newton_mjwarp"


def test_viewer_parser_defaults_to_bundled_artifact_and_accepts_bounds():
    defaults = _parse_args(_build_view_parser(launcher=False), [])
    assert defaults.dataset == PLANAR_PUSHING_RESET_DATASET
    assert defaults.num_envs == 1
    assert defaults.dwell_steps == 30
    assert defaults.max_states == 0
    assert _validate_view_args(defaults, 768) == 768

    bounded = _parse_args(
        _build_view_parser(launcher=False),
        ["--dataset", "custom.pt", "--num-envs", "4", "--dwell-steps", "2", "--max-states", "7"],
    )
    assert bounded.dataset == Path("custom.pt")
    assert _validate_view_args(bounded, 768) == 7


@pytest.mark.parametrize(
    ("argv", "message"),
    (
        (["--num-envs", "0"], "num_envs"),
        (["--dwell-steps", "0"], "dwell_steps"),
        (["--max-states", "-1"], "max_states"),
    ),
)
def test_viewer_rejects_invalid_bounds(argv, message):
    args = _parse_args(_build_view_parser(launcher=False), argv)
    with pytest.raises(ValueError, match=message):
        _validate_view_args(args, 768)


def test_viewer_env_uses_selected_dataset_in_sequential_all_phase_order(tmp_path):
    args = _parse_args(
        _build_view_parser(launcher=False),
        ["--dataset", str(tmp_path / "selected.pt"), "--num-envs", "3", "--device", "cpu"],
    )
    cfg = _viewer_env_cfg(args)

    assert cfg.scene.num_envs == 3
    assert cfg.sim.device == "cpu"
    assert cfg.events.reset_from_dataset.params == {
        "dataset_path": str((tmp_path / "selected.pt").resolve()),
        "phase_weights": (1.0,) * 6,
        "sequential": True,
    }
    assert all(value is None for value in vars(cfg.terminations).values())
    assert all(value is None for value in vars(cfg.rewards).values())
