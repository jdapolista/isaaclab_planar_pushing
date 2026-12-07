# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

import argparse

import pytest
import torch

from isaaclab_planar_pushing.tasks.planar_pushing.reset.generator import (
    CANONICAL_PUCK_XY_HALF_RANGE,
    GeneratorCfg,
    _build_parser,
    _cfg_from_args,
    _parse_args,
    active_rollout_mask,
    classify_push_phase,
    consecutive_counts,
    control_step_ratio,
    is_control_boundary,
    local_tcp_targets,
    progress_geometry,
    update_force_envelope,
    view_main,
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
    assert cfg.contact_force_threshold == pytest.approx(0.05)
    assert cfg.max_attempts == 48
    assert cfg.batch_size * cfg.max_attempts >= 3 * cfg.rows_per_phase
    assert cfg.early_progress[1] < cfg.late_progress[0] < cfg.late_progress[1] < cfg.near_goal_progress[0]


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


def test_viewer_clearly_waits_for_bundled_artifact(capsys):
    assert view_main([]) == 0
    assert "awaits the validated bundled six-phase artifact" in capsys.readouterr().out
