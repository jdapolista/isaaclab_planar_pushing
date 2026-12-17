# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

import pytest
import torch

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing.reset.generator import (
    CAMERA_FOCAL_LENGTH,
    CAMERA_HORIZONTAL_APERTURE,
    CAMERA_IMAGE_SIZE,
    CANONICAL_PUCK_XY_HALF_RANGE,
    GeneratorCfg,
    _build_parser,
    _build_view_parser,
    _cfg_from_args,
    _generator_env_cfg,
    _parse_args,
    _validate_view_args,
    _viewer_env_cfg,
    active_rollout_mask,
    audit_decoupled_states,
    canonical_post_restore_mask,
    canonical_post_restore_metrics,
    classify_push_phase,
    consecutive_counts,
    control_step_ratio,
    eligible_region_bin_ids,
    equal_bin_quotas,
    fixed_bin_census,
    image_bin_ids,
    is_control_boundary,
    local_tcp_targets,
    oriented_image_bin_ids,
    policy_crop_visibility,
    principled_proposal_mask,
    progress_geometry,
    project_sphere_bounds,
    rendered_visibility,
    select_successes_by_quota,
    semantic_label_ids,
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
        ({"visibility_min_coverage_ratio": 1.1}, "visibility_min_coverage_ratio"),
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
    assert pytest.approx(0.080) == CANONICAL_PUCK_XY_HALF_RANGE
    assert cfg.puck_xy_half_range == pytest.approx(0.080)
    assert cfg.tcp_height == pytest.approx(0.055)
    assert cfg.approach_step == pytest.approx(0.002)
    assert cfg.contact_force_threshold == pytest.approx(0.05)
    assert cfg.canonical_joint_position_drift_max == pytest.approx(0.005)
    assert cfg.canonical_puck_position_drift_max == pytest.approx(0.0001)
    assert cfg.canonical_puck_orientation_drift_max == pytest.approx(0.001)
    assert cfg.canonical_joint_speed_max == pytest.approx(0.020)
    assert cfg.canonical_puck_linear_speed_max == pytest.approx(0.001)
    assert cfg.canonical_puck_angular_speed_max == pytest.approx(0.005)
    assert cfg.image_bins == (4, 4)
    assert cfg.candidates_per_bin == 128
    assert cfg.visibility_margin_pixels == 8
    assert cfg.visibility_min_pixels == 24
    assert cfg.visibility_min_coverage_ratio == pytest.approx(0.65)
    assert cfg.minimum_goal_separation == pytest.approx(0.10)
    assert cfg.max_attempts == 256
    assert cfg.batch_size * cfg.max_attempts == 16 * cfg.candidates_per_bin
    assert cfg.early_progress[1] < cfg.late_progress[0] < cfg.late_progress[1] < cfg.near_goal_progress[0]


def test_projection_and_policy_crop_visibility_enforce_full_sphere_margin():
    center = torch.tensor([[0.0, 0.0, 0.30], [0.20, 0.0, 0.30], [0.0, 0.0, -0.1]])
    bounds, in_front = project_sphere_bounds(center, 0.025)

    assert in_front.tolist() == [True, True, False]
    assert policy_crop_visibility(bounds, 8).tolist() == [True, False, False]


def test_projection_matches_numerical_off_axis_tangent_extrema_and_boundary():
    center = torch.tensor([[0.17, -0.11, 0.31]], dtype=torch.float64)
    radius = 0.025
    bounds, valid = project_sphere_bounds(center, radius, focal_length_pixels=53.0, image_size=(60, 80))
    angles = torch.linspace(0.0, 2.0 * torch.pi, 200_001, dtype=torch.float64)

    def sampled_extrema(axis: float) -> tuple[float, float]:
        numerator = axis + radius * torch.sin(angles)
        denominator = center[0, 2] + radius * torch.cos(angles)
        projected = 53.0 * numerator / denominator
        return float(projected.min()), float(projected.max())

    x_lower, x_upper = sampled_extrema(float(center[0, 0]))
    y_lower, y_upper = sampled_extrema(float(center[0, 1]))
    expected = torch.tensor([x_lower + 40, y_lower + 30, x_upper + 40, y_upper + 30], dtype=torch.float64)
    assert valid.tolist() == [True]
    torch.testing.assert_close(bounds[0], expected, atol=2.0e-8, rtol=0.0)
    just_inside = bounds.clone()
    just_inside[:, 0] = 16.0
    just_inside[:, 1] = 14.0
    just_inside[:, 2] = 64.0
    just_inside[:, 3] = 46.0
    assert policy_crop_visibility(just_inside, 8).item()
    just_inside[0, 2] += 1.0e-4
    assert not policy_crop_visibility(just_inside, 8).item()


def test_rendered_visibility_rejects_edges_small_fragments_and_occluded_silhouettes():
    segmentation = torch.zeros((4, *CAMERA_IMAGE_SIZE), dtype=torch.int32)
    segmentation[0, 20:30, 30:40] = 7
    segmentation[1, 6:16, 8:18] = 7
    segmentation[2, 20:22, 30:40] = 7
    segmentation[3, 20:28, 30:38] = 7

    visible, metrics = rendered_visibility(
        segmentation,
        {7},
        torch.full((4,), 100.0),
        margin_pixels=8,
        min_pixels=8,
        min_coverage_ratio=0.65,
    )

    assert visible.tolist() == [True, False, False, False]
    assert metrics["pixel_count"].tolist() == [100, 100, 20, 64]
    torch.testing.assert_close(metrics["coverage_ratio"], torch.tensor([1.0, 1.0, 0.2, 0.64]))
    assert semantic_label_ids({"7": {"class": "puck"}, 8: {"class": "desk"}}, "class", "puck") == {7}


def test_principled_task_domain_requires_bounds_and_goal_separation():
    xy = torch.tensor([[0.22, 0.10], [0.10, 0.00]])
    mask = principled_proposal_mask(
        xy,
        goal_xy=(0.10, 0.00),
        in_bounds_range={"x": (0.02, 0.40), "y": (-0.22, 0.22)},
        minimum_goal_separation=0.10,
    )
    assert mask.tolist() == [True, False]


def test_image_region_census_and_equal_quotas_are_deterministic_without_transfer():
    uv = torch.tensor([[x, y] for y in range(4) for x in range(4)], dtype=torch.float32)
    eligible = torch.ones(16, dtype=torch.bool)
    bins, region = eligible_region_bin_ids(uv, eligible, (2, 2))
    candidates = torch.arange(32, dtype=torch.float32).reshape(16, 2)
    selected, eligible_bins = fixed_bin_census(candidates, bins, eligible, bin_count=4, budget=4)
    quotas = equal_bin_quotas(eligible_bins, 8)

    assert region.tolist() == [0.0, 0.0, 3.0, 3.0]
    assert sorted(selected.tolist()) == list(range(16))
    assert quotas.tolist() == [2, 2, 2, 2]
    source_ids = torch.arange(16)
    first = select_successes_by_quota(source_ids, bins, quotas, seed=9)
    second = select_successes_by_quota(source_ids, bins, quotas, seed=9)
    assert torch.equal(first, second)
    with pytest.raises(RuntimeError, match="fixed quota"):
        select_successes_by_quota(source_ids[:10], bins[:10], quotas, seed=9)


def test_oriented_image_bins_cover_a_rotated_eligible_region():
    axis = torch.linspace(-1.0, 1.0, 40)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack((x.flatten(), y.flatten()), dim=-1)
    angle = torch.tensor(0.7)
    rotation = torch.tensor([[torch.cos(angle), -torch.sin(angle)], [torch.sin(angle), torch.cos(angle)]])
    uv = points @ rotation.T + torch.tensor([40.0, 30.0])
    eligible = torch.ones(len(uv), dtype=torch.bool)

    bins, frame = oriented_image_bin_ids(uv, eligible, (4, 4))
    _, eligible_bins = fixed_bin_census(points, bins, eligible, bin_count=16, budget=50)

    assert bool(eligible_bins.all())
    assert frame.shape == (4,)


def test_policy_image_bin_ids_reject_outside_crop():
    assert image_bin_ids(torch.tensor([[8.0, 6.0], [71.9, 53.9], [7.9, 6.0]]), (4, 4)).tolist() == [0, 15, -1]


def test_decoupled_bank_order_and_source_provenance():
    states = {
        "phase": torch.cat((torch.zeros(128, dtype=torch.long), torch.arange(1, 6).repeat(128))),
        "source_id": torch.cat((torch.arange(128), torch.arange(128, 256).repeat_interleave(5))),
    }
    assert audit_decoupled_states(states) == (128, 128)
    states["source_id"][129] = 4
    with pytest.raises(ValueError, match="source_id"):
        audit_decoupled_states(states)


def test_post_restore_validation_rejects_pose_drift_and_residual_motion():
    canonical_joint = torch.zeros(3, 6)
    canonical_puck = torch.tensor([[0.2, 0.14, 0.045, 0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
    measured_joint = canonical_joint.clone()
    measured_joint[1, 0] = 0.02
    joint_velocity = torch.zeros(3, 6)
    measured_puck = canonical_puck.clone()
    measured_puck[2, 0] += 0.003
    measured_puck[0, 5] = torch.sin(torch.tensor(0.01))
    measured_puck[0, 6] = torch.cos(torch.tensor(0.01))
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
    assert metrics["puck_orientation_drift"][0] == pytest.approx(0.02, abs=1.0e-5)
    assert valid.tolist() == [False, False, False]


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


def test_generator_camera_is_child_pinhole_with_lesson_geometry_and_newton_segmentation():
    cfg = _generator_env_cfg(2, "cpu", "newton_mjwarp,newton_renderer")
    camera = cfg.scene.generator_camera

    assert camera.prim_path == "{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole"
    assert (camera.height, camera.width) == CAMERA_IMAGE_SIZE
    assert camera.update_period == pytest.approx(1.0 / 30.0)
    assert camera.data_types == ["semantic_segmentation"]
    assert camera.spawn.focal_length == pytest.approx(CAMERA_FOCAL_LENGTH)
    assert camera.spawn.horizontal_aperture == pytest.approx(CAMERA_HORIZONTAL_APERTURE)
    assert camera.renderer_cfg.renderer_type == "newton_warp"
    assert camera.renderer_cfg.semantic_filter == "class:puck"
    assert camera.renderer_cfg.colorize_semantic_segmentation is False
    assert cfg.scene.robot.spawn.hide_camera_housing is False


def test_cli_builds_valid_one_rollout_feasibility_config(tmp_path):
    args = _parse_args(
        _build_parser(launcher=False),
        [
            "--output",
            str(tmp_path / "spike.pt"),
            "--rows-per-phase=1",
            "--batch-size=1",
            "--image-bins",
            "1",
            "1",
            "--candidates-per-bin=1",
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
