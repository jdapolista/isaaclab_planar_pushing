# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Physics-validated decoupled reset-bank generation for SO-101 planar pushing.

Phase 0 is an independent broad camera-visible home bank. Phases 1–5 are
separate connected physically successful trajectory groups.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    GOAL_POSITION,
    GRASP_GRIPPER_POSITION,
    PLANAR_PUSHING_INITIAL_JOINT_POSITION,
    PUCK_HEIGHT,
    PUCK_IN_BOUNDS_RANGE,
    PUCK_INITIAL_POSITION,
    PUCK_RADIUS,
    PUCK_SUCCESS_TOLERANCE,
)
from isaaclab_planar_pushing.tasks.planar_pushing.mdp.task import grasp_center_w
from isaaclab_planar_pushing.tasks.planar_pushing.reset.dataset import (
    BANK_ROWS,
    PHASE_NAMES,
    STATE_SHAPES,
    load_reset_dataset,
    save_reset_dataset,
    validate_decoupled_provenance,
)

START_PUCK_XY_HALF_RANGE = 0.080
POLICY_IMAGE_SIZE = (48, 64)
CAMERA_IMAGE_SIZE = (60, 80)
CAMERA_FOCAL_LENGTH = 13.6
CAMERA_HORIZONTAL_APERTURE = 20.955 * CAMERA_IMAGE_SIZE[1] / POLICY_IMAGE_SIZE[1]
CAMERA_FOCAL_LENGTH_PIXELS = CAMERA_IMAGE_SIZE[1] * CAMERA_FOCAL_LENGTH / CAMERA_HORIZONTAL_APERTURE
POLICY_CROP_OFFSET = (
    (CAMERA_IMAGE_SIZE[0] - POLICY_IMAGE_SIZE[0]) // 2,
    (CAMERA_IMAGE_SIZE[1] - POLICY_IMAGE_SIZE[1]) // 2,
)
# Compatibility for callers importing the former constant; semantics are now variable starts.
CANONICAL_PUCK_XY_HALF_RANGE = START_PUCK_XY_HALF_RANGE


def _finite_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class GeneratorCfg:
    """Validated controls for the small feasibility sweep."""

    output: Path = PLANAR_PUSHING_RESET_DATASET
    rows_per_phase: int = 128
    batch_size: int = 8
    seed: int = 42
    puck_xy_half_range: float = START_PUCK_XY_HALF_RANGE
    image_bins: tuple[int, int] = (4, 4)
    candidates_per_bin: int = 128
    visibility_margin_pixels: int = 8
    visibility_min_pixels: int = 24
    visibility_min_coverage_ratio: float = 0.65
    minimum_goal_separation: float = 0.10
    tcp_height: float = 0.055
    behind_offset: float = 0.050
    approach_step: float = 0.002
    push_step: float = 0.004
    through_goal: float = 0.020
    reset_settle_steps: int = 20
    close_steps: int = 45
    move_steps: int = 18
    contact_settle_steps: int = 4
    success_stable_steps: int = 10
    max_attempts: int = 256
    ik_seeds: int = 48
    ik_iterations: int = 100
    ik_noise_std: float = 0.55
    ik_position_tolerance: float = 0.008
    ik_joint_margin: float = 0.005
    contact_force_threshold: float = 0.05
    max_contact_force: float = 25.0
    canonical_joint_position_drift_max: float = 0.005
    canonical_puck_position_drift_max: float = 0.0001
    canonical_puck_orientation_drift_max: float = 0.001
    canonical_joint_speed_max: float = 0.020
    canonical_puck_linear_speed_max: float = 0.001
    canonical_puck_angular_speed_max: float = 0.005
    monotonic_tolerance: float = 0.005
    lateral_tolerance: float = 0.050
    success_tolerance: float = PUCK_SUCCESS_TOLERANCE
    success_max_speed: float = 0.05
    early_progress: tuple[float, float] = (0.10, 0.38)
    late_progress: tuple[float, float] = (0.45, 0.72)
    near_goal_progress: tuple[float, float] = (0.80, 1.08)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output", Path(self.output))
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in (
            "rows_per_phase",
            "batch_size",
            "reset_settle_steps",
            "close_steps",
            "move_steps",
            "contact_settle_steps",
            "success_stable_steps",
            "max_attempts",
            "ik_seeds",
            "ik_iterations",
            "candidates_per_bin",
            "visibility_min_pixels",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "puck_xy_half_range",
            "tcp_height",
            "behind_offset",
            "approach_step",
            "push_step",
            "through_goal",
            "ik_position_tolerance",
            "contact_force_threshold",
            "max_contact_force",
            "canonical_joint_position_drift_max",
            "canonical_puck_position_drift_max",
            "canonical_puck_orientation_drift_max",
            "canonical_joint_speed_max",
            "canonical_puck_linear_speed_max",
            "canonical_puck_angular_speed_max",
            "lateral_tolerance",
            "success_tolerance",
            "success_max_speed",
            "visibility_min_coverage_ratio",
            "minimum_goal_separation",
        ):
            value = getattr(self, name)
            if not _finite_number(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number")
        for name in ("ik_noise_std", "ik_joint_margin", "monotonic_tolerance"):
            value = getattr(self, name)
            if not _finite_number(value) or value < 0.0:
                raise ValueError(f"{name} must be a nonnegative finite number")
        if (
            not isinstance(self.image_bins, tuple)
            or len(self.image_bins) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in self.image_bins)
        ):
            raise ValueError("image_bins must be a pair of positive integers")
        bin_count = self.image_bins[0] * self.image_bins[1]
        if self.rows_per_phase % bin_count:
            raise ValueError("rows_per_phase must be divisible by the image-bin count for equal quotas")
        if self.candidates_per_bin < self.rows_per_phase // bin_count:
            raise ValueError("candidates_per_bin must cover each bin quota")
        if self.batch_size * self.max_attempts < bin_count * self.candidates_per_bin:
            raise ValueError("batch_size * max_attempts must cover the fixed candidate census")
        if (
            not isinstance(self.visibility_margin_pixels, int)
            or isinstance(self.visibility_margin_pixels, bool)
            or self.visibility_margin_pixels < 0
            or 2 * self.visibility_margin_pixels >= min(POLICY_IMAGE_SIZE)
        ):
            raise ValueError("visibility_margin_pixels must fit inside the policy crop")
        if self.visibility_min_coverage_ratio > 1.0:
            raise ValueError("visibility_min_coverage_ratio must not exceed one")
        if self.max_contact_force <= self.contact_force_threshold:
            raise ValueError("max_contact_force must exceed contact_force_threshold")
        bands = (self.early_progress, self.late_progress, self.near_goal_progress)
        for name, band in zip(("early_progress", "late_progress", "near_goal_progress"), bands, strict=True):
            if not isinstance(band, tuple) or len(band) != 2 or not all(_finite_number(v) for v in band):
                raise ValueError(f"{name} must be a finite (lower, upper) pair")
            if band[0] < 0.0 or band[0] >= band[1]:
                raise ValueError(f"{name} must be an ordered nonnegative interval")
        if not (bands[0][1] < bands[1][0] and bands[1][1] < bands[2][0]):
            raise ValueError("progress bands must be nonoverlapping and ordered")


def project_sphere_bounds(
    center_camera: torch.Tensor,
    radius: float,
    *,
    focal_length_pixels: float = CAMERA_FOCAL_LENGTH_PIXELS,
    image_size: tuple[int, int] = CAMERA_IMAGE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project conservative tangent bounds for spheres in ROS optical coordinates."""
    if center_camera.ndim != 2 or center_camera.shape[1] != 3:
        raise ValueError("center_camera must have shape (N, 3)")
    if not _finite_number(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    x, y, z = center_camera.unbind(-1)
    valid = torch.isfinite(center_camera).all(-1) & (z > radius)
    epsilon = torch.finfo(center_camera.dtype).eps

    def tangent_extrema(axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Exact extrema of axis/z over the sphere. The tangent rays satisfy
        # (axis*z - q*(z²-r²))² = r²*(axis²+z²-r²).
        denominator = (z.square() - radius * radius).clamp_min(epsilon)
        radical = (axis.square() + z.square() - radius * radius).clamp_min(0.0).sqrt()
        lower = (axis * z - radius * radical) / denominator
        upper = (axis * z + radius * radical) / denominator
        return lower, upper

    x_lower, x_upper = tangent_extrema(x)
    y_lower, y_upper = tangent_extrema(y)
    bounds = torch.stack(
        (
            focal_length_pixels * x_lower + image_size[1] / 2,
            focal_length_pixels * y_lower + image_size[0] / 2,
            focal_length_pixels * x_upper + image_size[1] / 2,
            focal_length_pixels * y_upper + image_size[0] / 2,
        ),
        dim=-1,
    )
    bounds[~valid] = torch.nan
    return bounds, valid


def policy_crop_clearance(bounds: torch.Tensor) -> torch.Tensor:
    """Return conservative projected sphere clearance from each policy-crop boundary."""
    if bounds.ndim != 2 or bounds.shape[1] != 4:
        raise ValueError("bounds must have shape (N, 4)")
    top, left = POLICY_CROP_OFFSET
    bottom, right = top + POLICY_IMAGE_SIZE[0], left + POLICY_IMAGE_SIZE[1]
    return torch.stack((bounds[:, 0] - left, bounds[:, 1] - top, right - bounds[:, 2], bottom - bounds[:, 3]), dim=-1)


def policy_crop_visibility(bounds: torch.Tensor, margin_pixels: int) -> torch.Tensor:
    """Return projected bounds wholly inside the centered policy crop and its safety margin."""
    return (policy_crop_clearance(bounds) >= margin_pixels).all(dim=-1)


def semantic_label_ids(id_to_labels: dict[Any, Any], semantic_type: str, label: str) -> set[int]:
    """Extract integer IDs whose renderer metadata carries one requested semantic label."""
    result: set[int] = set()
    for key, labels in id_to_labels.items():
        if isinstance(labels, dict) and label in str(labels.get(semantic_type, "")).split(","):
            result.add(int(key))
    return result


def rendered_visibility(
    segmentation: torch.Tensor,
    semantic_ids: set[int],
    expected_projected_area: torch.Tensor,
    *,
    margin_pixels: int,
    min_pixels: int,
    min_coverage_ratio: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Check puck silhouette coverage and four-sided clearance in the centered 64x48 crop."""
    if segmentation.ndim == 4 and segmentation.shape[-1] == 1:
        segmentation = segmentation[..., 0]
    if segmentation.ndim != 3 or tuple(segmentation.shape[1:]) != CAMERA_IMAGE_SIZE:
        raise ValueError(f"segmentation must have shape (N, {CAMERA_IMAGE_SIZE[0]}, {CAMERA_IMAGE_SIZE[1]})")
    top, left = POLICY_CROP_OFFSET
    crop = segmentation[:, top : top + POLICY_IMAGE_SIZE[0], left : left + POLICY_IMAGE_SIZE[1]]
    mask = torch.zeros_like(crop, dtype=torch.bool)
    for semantic_id in semantic_ids:
        mask |= crop == semantic_id
    count = mask.sum(dim=(1, 2))
    if tuple(expected_projected_area.shape) != (len(segmentation),):
        raise ValueError("expected_projected_area must have shape (N,)")
    if not _finite_number(min_coverage_ratio) or not 0.0 < min_coverage_ratio <= 1.0:
        raise ValueError("min_coverage_ratio must lie in (0, 1]")
    expected_projected_area = expected_projected_area.to(device=crop.device, dtype=torch.float32).clamp_min(1.0)
    coverage_ratio = count.float() / expected_projected_area
    rows = torch.arange(POLICY_IMAGE_SIZE[0], device=crop.device)[None, :, None]
    cols = torch.arange(POLICY_IMAGE_SIZE[1], device=crop.device)[None, None, :]
    large = max(POLICY_IMAGE_SIZE)
    min_row = torch.where(mask, rows, large).amin(dim=(1, 2))
    max_row = torch.where(mask, rows, -1).amax(dim=(1, 2))
    min_col = torch.where(mask, cols, large).amin(dim=(1, 2))
    max_col = torch.where(mask, cols, -1).amax(dim=(1, 2))
    clearance = torch.stack(
        (min_col, min_row, POLICY_IMAGE_SIZE[1] - 1 - max_col, POLICY_IMAGE_SIZE[0] - 1 - max_row), dim=-1
    )
    visible = (count >= min_pixels) & (coverage_ratio >= min_coverage_ratio) & (clearance.amin(-1) >= margin_pixels)
    return visible, {
        "pixel_count": count,
        "coverage_ratio": coverage_ratio,
        "expected_projected_area": expected_projected_area,
        "clearance": clearance,
    }


def principled_proposal_mask(
    xy: torch.Tensor,
    *,
    goal_xy: tuple[float, float],
    in_bounds_range: dict[str, tuple[float, float]],
    minimum_goal_separation: float,
) -> torch.Tensor:
    """Apply task legality and nondegenerate start-goal geometry without success-conditioned cutoffs."""
    goal = xy.new_tensor(goal_xy)
    return (
        (xy[:, 0] >= in_bounds_range["x"][0] + PUCK_RADIUS)
        & (xy[:, 0] <= in_bounds_range["x"][1] - PUCK_RADIUS)
        & (xy[:, 1] >= in_bounds_range["y"][0] + PUCK_RADIUS)
        & (xy[:, 1] <= in_bounds_range["y"][1] - PUCK_RADIUS)
        & (torch.linalg.vector_norm(xy - goal, dim=-1) >= minimum_goal_separation)
    )


def image_bin_ids(uv: torch.Tensor, bins: tuple[int, int]) -> torch.Tensor:
    """Assign policy-crop pixel centers to row-major image bins, or -1 outside the crop."""
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv must have shape (N, 2)")
    top, left = POLICY_CROP_OFFSET
    local = uv - uv.new_tensor((left, top))
    x = torch.floor(local[:, 0] * bins[1] / POLICY_IMAGE_SIZE[1]).long()
    y = torch.floor(local[:, 1] * bins[0] / POLICY_IMAGE_SIZE[0]).long()
    valid = (x >= 0) & (x < bins[1]) & (y >= 0) & (y < bins[0])
    return torch.where(valid, y * bins[1] + x, torch.full_like(x, -1))


def eligible_region_bin_ids(
    uv: torch.Tensor, eligible: torch.Tensor, bins: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bin projected centers over the rectangular region spanned by geometrically eligible proposals."""
    if not bool(eligible.any()):
        raise ValueError("at least one geometrically eligible proposal is required")
    lower = uv[eligible].amin(0)
    upper = uv[eligible].amax(0)
    span = upper - lower
    if bool((span <= 0).any()):
        raise ValueError("eligible projected region must have nonzero area")
    normalized = (uv - lower) / span
    x = torch.floor(normalized[:, 0] * bins[1]).long().clamp(max=bins[1] - 1)
    y = torch.floor(normalized[:, 1] * bins[0]).long().clamp(max=bins[0] - 1)
    ids = y * bins[1] + x
    ids[~eligible] = -1
    return ids, torch.cat((lower, upper))


def oriented_image_bin_ids(
    uv: torch.Tensor, eligible: torch.Tensor, bins: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic equal-count strata directly over eligible projected image coordinates."""
    eligible_indices = torch.where(eligible)[0]
    if len(eligible_indices) < bins[0] * bins[1]:
        raise ValueError("eligible projected region has fewer candidates than image bins")
    ids = torch.full((len(uv),), -1, dtype=torch.long, device=uv.device)
    x_order = eligible_indices[torch.argsort(uv[eligible_indices, 0], stable=True)]
    for column, column_indices in enumerate(torch.tensor_split(x_order, bins[1])):
        y_order = column_indices[torch.argsort(uv[column_indices, 1], stable=True)]
        for row, cell_indices in enumerate(torch.tensor_split(y_order, bins[0])):
            ids[cell_indices] = row * bins[1] + column
    bounds = torch.cat((uv[eligible].amin(0), uv[eligible].amax(0)))
    return ids, bounds


def fixed_bin_census(
    candidates: torch.Tensor, bin_ids: torch.Tensor, geometrically_visible: torch.Tensor, *, bin_count: int, budget: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Take the first fixed seeded-proposal budget in every geometrically eligible image bin."""
    selected: list[torch.Tensor] = []
    eligible = torch.zeros(bin_count, dtype=torch.bool, device=candidates.device)
    for bin_id in range(bin_count):
        indices = torch.where((bin_ids == bin_id) & geometrically_visible)[0]
        if len(indices) >= budget:
            eligible[bin_id] = True
            selected.append(indices[:budget])
    if not selected:
        raise ValueError("candidate census found no eligible image bins")
    return torch.cat(selected), eligible


def equal_bin_quotas(eligible: torch.Tensor, total: int) -> torch.Tensor:
    """Declare immutable equal selection quotas across eligible bins."""
    count = int(eligible.sum())
    if count == 0 or total <= 0 or total % count:
        raise ValueError("total must divide equally across at least one eligible bin")
    return eligible.long() * (total // count)


def select_successes_by_quota(
    source_ids: torch.Tensor,
    bin_ids: torch.Tensor,
    quotas: torch.Tensor,
    *,
    seed: int,
) -> torch.Tensor:
    """Select successful source IDs deterministically without transferring unmet quotas."""
    selected: list[torch.Tensor] = []
    random = torch.Generator(device="cpu").manual_seed(seed)
    for bin_id, quota in enumerate(quotas.cpu().tolist()):
        if quota == 0:
            continue
        candidates = source_ids[bin_ids == bin_id].cpu()
        if len(candidates) < quota:
            raise RuntimeError(f"image bin {bin_id} produced {len(candidates)} successes for fixed quota {quota}")
        order = torch.randperm(len(candidates), generator=random)
        selected.append(candidates[order[:quota]])
    return torch.cat(selected) if selected else torch.empty(0, dtype=torch.long)


def audit_decoupled_states(states: dict[str, torch.Tensor]) -> tuple[int, int]:
    """Validate the independent phase-0 bank and connected phase-1..5 source groups."""
    return validate_decoupled_provenance(states)


def progress_geometry(
    start_xy: torch.Tensor, goal_xy: torch.Tensor, current_xy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized projected progress and absolute lateral deviation from the start-goal line."""
    displacement = goal_xy - start_xy
    distance = torch.linalg.vector_norm(displacement, dim=-1)
    if bool((distance <= 1.0e-8).any()):
        raise ValueError("start and goal positions must differ")
    direction = displacement / distance.unsqueeze(-1)
    travelled = current_xy - start_xy
    progress = (travelled * direction).sum(-1) / distance
    lateral_vector = travelled - (travelled * direction).sum(-1, keepdim=True) * direction
    return progress, torch.linalg.vector_norm(lateral_vector, dim=-1)


def local_tcp_targets(local_xy: torch.Tensor, height: float) -> torch.Tensor:
    """Build environment-local TCP targets for the recentered Newton IK prototype."""
    if local_xy.ndim != 2 or local_xy.shape[1] != 2:
        raise ValueError("local_xy must have shape (N, 2)")
    return torch.cat((local_xy, local_xy.new_full((local_xy.shape[0], 1), height)), dim=-1)


def consecutive_counts(counts: torch.Tensor, predicate: torch.Tensor) -> torch.Tensor:
    """Increment consecutive true counts and reset false entries, matching task success semantics."""
    return torch.where(predicate, counts + 1, torch.zeros_like(counts))


def control_step_ratio(step_dt: float, physics_dt: float) -> int:
    """Return the integer number of physics frames in one runtime control step."""
    if not _finite_number(step_dt) or not _finite_number(physics_dt) or step_dt <= 0.0 or physics_dt <= 0.0:
        raise ValueError("step_dt and physics_dt must be positive finite numbers")
    ratio = step_dt / physics_dt
    rounded = round(ratio)
    if rounded <= 0 or not math.isclose(ratio, rounded, rel_tol=0.0, abs_tol=1.0e-6):
        raise ValueError("step_dt / physics_dt must be a positive integer")
    return rounded


def is_control_boundary(physics_steps: int, ratio: int) -> bool:
    """Whether a one-indexed physics-step count lands on a control boundary."""
    if physics_steps <= 0 or ratio <= 0:
        raise ValueError("physics_steps and ratio must be positive")
    return physics_steps % ratio == 0


def update_force_envelope(
    maximum: torch.Tensor,
    observed: torch.Tensor,
    monitored: torch.Tensor,
    limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update per-rollout force maxima and flag monitored frames exceeding the limit."""
    updated = torch.where(monitored, torch.maximum(maximum, observed), maximum)
    return updated, monitored & (observed > limit)


def canonical_post_restore_metrics(
    measured_joint_position: torch.Tensor,
    measured_joint_velocity: torch.Tensor,
    measured_puck_pose: torch.Tensor,
    measured_puck_velocity: torch.Tensor,
    canonical_joint_position: torch.Tensor,
    canonical_puck_pose: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Measure drift and residual motion after writing and settling the commanded home state."""
    measured_quaternion = torch.nn.functional.normalize(measured_puck_pose[:, 3:7], dim=-1)
    canonical_quaternion = torch.nn.functional.normalize(canonical_puck_pose[:, 3:7], dim=-1)
    quaternion_dot = (measured_quaternion * canonical_quaternion).sum(-1).abs().clamp(max=1.0)
    return {
        "joint_position_drift": torch.linalg.vector_norm(measured_joint_position - canonical_joint_position, dim=-1),
        "puck_position_drift": torch.linalg.vector_norm(measured_puck_pose[:, :3] - canonical_puck_pose[:, :3], dim=-1),
        "puck_orientation_drift": 2.0 * torch.acos(quaternion_dot),
        "joint_speed": torch.linalg.vector_norm(measured_joint_velocity, dim=-1),
        "puck_linear_speed": torch.linalg.vector_norm(measured_puck_velocity[:, :3], dim=-1),
        "puck_angular_speed": torch.linalg.vector_norm(measured_puck_velocity[:, 3:], dim=-1),
    }


def canonical_post_restore_mask(
    metrics: dict[str, torch.Tensor],
    *,
    joint_position_drift_max: float,
    puck_position_drift_max: float,
    puck_orientation_drift_max: float,
    joint_speed_max: float,
    puck_linear_speed_max: float,
    puck_angular_speed_max: float,
) -> torch.Tensor:
    """Return rows whose post-restore drift and motion satisfy every canonical bound."""
    return (
        (metrics["joint_position_drift"] <= joint_position_drift_max)
        & (metrics["puck_position_drift"] <= puck_position_drift_max)
        & (metrics["puck_orientation_drift"] <= puck_orientation_drift_max)
        & (metrics["joint_speed"] <= joint_speed_max)
        & (metrics["puck_linear_speed"] <= puck_linear_speed_max)
        & (metrics["puck_angular_speed"] <= puck_angular_speed_max)
    )


def active_rollout_mask(
    valid: torch.Tensor, completed: torch.Tensor, travelled: torch.Tensor, path_distance: torch.Tensor
) -> torch.Tensor:
    """Return environments that may still advance along their connected push path."""
    return valid & ~completed & (travelled < path_distance)


def classify_push_phase(
    progress: float,
    contact: bool,
    cfg: GeneratorCfg,
    *,
    puck_displacement: float = 0.0,
) -> int | None:
    """Classify post-approach measurements; phases 0 and 1 are captured by rollout history."""
    if contact and puck_displacement <= cfg.monotonic_tolerance:
        return 2
    for phase, band in zip((3, 4, 5), (cfg.early_progress, cfg.late_progress, cfg.near_goal_progress), strict=True):
        if band[0] <= progress <= band[1]:
            return phase
    return None


def _parse_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Parse arguments, including the ``presets=a,b`` spelling used by the Isaac Lab CLI."""
    args, unknown = parser.parse_known_args(argv)
    for token in unknown:
        if not token.startswith("presets="):
            parser.error(f"unrecognized arguments: {token}")
        args.presets = token.removeprefix("presets=")
    return args


def _build_parser(*, launcher: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate connected SO-101 planar-pushing reset states.")
    parser.add_argument("--output", type=Path, default=PLANAR_PUSHING_RESET_DATASET)
    parser.add_argument("--rows-per-phase", "--rows_per_phase", type=int, default=128)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--puck-xy-half-range", type=float, default=START_PUCK_XY_HALF_RANGE)
    parser.add_argument("--image-bins", type=int, nargs=2, default=(4, 4))
    parser.add_argument("--candidates-per-bin", type=int, default=128)
    parser.add_argument("--visibility-margin-pixels", type=int, default=8)
    parser.add_argument("--visibility-min-pixels", type=int, default=24)
    parser.add_argument("--visibility-min-coverage-ratio", type=float, default=0.65)
    parser.add_argument("--minimum-goal-separation", type=float, default=0.10)
    parser.add_argument("--tcp-height", type=float, default=0.055)
    parser.add_argument("--approach-step", type=float, default=0.002)
    parser.add_argument("--reset-settle-steps", type=int, default=20)
    parser.add_argument("--close-steps", type=int, default=45)
    parser.add_argument("--move-steps", type=int, default=18)
    parser.add_argument("--contact-settle-steps", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=256)
    parser.add_argument("--ik-seeds", type=int, default=48)
    parser.add_argument("--ik-iterations", type=int, default=100)
    parser.add_argument("--ik-noise-std", type=float, default=0.55)
    parser.add_argument("--ik-position-tolerance", type=float, default=0.008)
    parser.add_argument("--ik-joint-margin", type=float, default=0.005)
    parser.add_argument("--contact-force-threshold", type=float, default=0.05)
    parser.add_argument("--max-contact-force", type=float, default=25.0)
    parser.add_argument("--canonical-joint-position-drift-max", type=float, default=0.005)
    parser.add_argument("--canonical-puck-position-drift-max", type=float, default=0.0001)
    parser.add_argument("--canonical-puck-orientation-drift-max", type=float, default=0.001)
    parser.add_argument("--canonical-joint-speed-max", type=float, default=0.020)
    parser.add_argument("--canonical-puck-linear-speed-max", type=float, default=0.001)
    parser.add_argument("--canonical-puck-angular-speed-max", type=float, default=0.005)
    parser.add_argument("--monotonic-tolerance", type=float, default=0.005)
    parser.add_argument("--lateral-tolerance", type=float, default=0.050)
    parser.add_argument("--early-progress", type=float, nargs=2, default=(0.10, 0.38))
    parser.add_argument("--late-progress", type=float, nargs=2, default=(0.45, 0.72))
    parser.add_argument("--near-goal-progress", type=float, nargs=2, default=(0.80, 1.08))
    parser.add_argument("--smoke-test", action="store_true", help="Validate one home and one trajectory without saving")
    parser.add_argument("--presets", default="newton_mjwarp", help="Comma-separated presets; presets=a,b also works")
    if launcher:
        from isaaclab.app import add_launcher_args

        add_launcher_args(parser)
    return parser


def _cfg_from_args(args: argparse.Namespace) -> GeneratorCfg:
    return GeneratorCfg(
        output=args.output,
        rows_per_phase=args.rows_per_phase,
        batch_size=args.batch_size,
        seed=args.seed,
        puck_xy_half_range=args.puck_xy_half_range,
        image_bins=tuple(args.image_bins),
        candidates_per_bin=args.candidates_per_bin,
        visibility_margin_pixels=args.visibility_margin_pixels,
        visibility_min_pixels=args.visibility_min_pixels,
        visibility_min_coverage_ratio=args.visibility_min_coverage_ratio,
        minimum_goal_separation=args.minimum_goal_separation,
        tcp_height=args.tcp_height,
        approach_step=args.approach_step,
        reset_settle_steps=args.reset_settle_steps,
        close_steps=args.close_steps,
        move_steps=args.move_steps,
        contact_settle_steps=args.contact_settle_steps,
        max_attempts=args.max_attempts,
        ik_seeds=args.ik_seeds,
        ik_iterations=args.ik_iterations,
        ik_noise_std=args.ik_noise_std,
        ik_position_tolerance=args.ik_position_tolerance,
        ik_joint_margin=args.ik_joint_margin,
        contact_force_threshold=args.contact_force_threshold,
        max_contact_force=args.max_contact_force,
        canonical_joint_position_drift_max=args.canonical_joint_position_drift_max,
        canonical_puck_position_drift_max=args.canonical_puck_position_drift_max,
        canonical_puck_orientation_drift_max=args.canonical_puck_orientation_drift_max,
        canonical_joint_speed_max=args.canonical_joint_speed_max,
        canonical_puck_linear_speed_max=args.canonical_puck_linear_speed_max,
        canonical_puck_angular_speed_max=args.canonical_puck_angular_speed_max,
        monotonic_tolerance=args.monotonic_tolerance,
        lateral_tolerance=args.lateral_tolerance,
        early_progress=tuple(args.early_progress),
        late_progress=tuple(args.late_progress),
        near_goal_progress=tuple(args.near_goal_progress),
    )


def _generator_env_cfg(num_envs: int, device: str, presets: str):
    """Resolve the nominal task but remove managers that can reset or terminate a rollout."""
    from isaaclab_tasks.utils.hydra import resolve_presets

    from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import SO101PlanarPushingEnvCfg

    env_cfg = resolve_presets(SO101PlanarPushingEnvCfg(), presets.split(","))
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    renderer_cfg = NewtonWarpRendererCfg(
        semantic_filter="class:puck",
        colorize_semantic_segmentation=False,
    )
    env_cfg.scene.generator_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole",
        update_period=1.0 / 30.0,
        width=CAMERA_IMAGE_SIZE[1],
        height=CAMERA_IMAGE_SIZE[0],
        data_types=["semantic_segmentation"],
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        renderer_cfg=renderer_cfg,
        spawn=PinholeCameraCfg(
            focal_length=CAMERA_FOCAL_LENGTH,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            clipping_range=(0.001, 5.0),
        ),
    )
    env_cfg.scene.robot.spawn.hide_camera_housing = False
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    env_cfg.sim.render_interval = env_cfg.decimation
    # The manager needs a config object during PHYSICS_READY, but the dataset reset
    # must not run behind the connected generator's explicit initial-state write.
    env_cfg.events.reset_from_dataset = None
    env_cfg.rewards = None
    env_cfg.terminations = None
    return env_cfg


def _tensor(value: Any) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


class _Generator:
    """Variable-home validator and connected physical rollout recorder."""

    def __init__(self, env, cfg: GeneratorCfg):
        self.env = env
        self.cfg = cfg
        self.device = env.device
        self.robot = env.scene["robot"]
        self.puck = env.scene["puck"]
        self.camera = env.scene.sensors["generator_camera"]
        self.num_envs = env.num_envs
        self.zeros = torch.zeros((self.num_envs, 6), device=self.device)
        self.random = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.control_step_ratio = control_step_ratio(float(env.step_dt), float(env.physics_dt))
        self.candidate_geometric: dict[int, bool] = {}
        self.candidate_rendered: dict[int, bool] = {}
        self.candidate_rejection: dict[int, str] = {}
        self.diagnostics: dict[str, Any] = {
            "control_step_ratio": self.control_step_ratio,
            "control_step_dt_s": float(env.step_dt),
            "physics_dt_s": float(env.physics_dt),
        }
        self._close_and_measure_tcp()
        self._build_ik()

    def _write_initial_state(self, puck_xy: torch.Tensor | None = None) -> torch.Tensor:
        joint = self.zeros.new_tensor(PLANAR_PUSHING_INITIAL_JOINT_POSITION).expand(self.num_envs, -1).clone()
        joint[:, -1] = GRASP_GRIPPER_POSITION
        self.robot.write_joint_position_to_sim_index(position=joint)
        self.robot.write_joint_velocity_to_sim_index(velocity=self.zeros)
        self.robot.set_joint_position_target_index(target=joint)
        pose = _tensor(self.puck.data.default_root_pose).clone()
        pose[:, :3] = self.zeros.new_tensor(PUCK_INITIAL_POSITION)
        if puck_xy is not None:
            if tuple(puck_xy.shape) != (self.num_envs, 2):
                raise ValueError(f"puck_xy must have shape ({self.num_envs}, 2)")
            pose[:, :2] = puck_xy
        pose[:, :3] += self.env.scene.env_origins
        self.puck.write_root_pose_to_sim_index(root_pose=pose)
        self.puck.write_root_velocity_to_sim_index(root_velocity=self.zeros)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.scene.update(self.env.physics_dt)
        self._simulate(self.cfg.reset_settle_steps, joint)
        return joint

    def _close_and_measure_tcp(self) -> None:
        from isaaclab.utils.math import quat_apply_inverse

        self._write_initial_state()
        closed = _tensor(self.robot.data.joint_pos).clone()
        closed[:, -1] = GRASP_GRIPPER_POSITION
        self._move_robot(closed, self.cfg.close_steps)
        body_id = self.robot.find_bodies("gripper", preserve_order=True)[0][0]
        body_position = _tensor(self.robot.data.body_pos_w)[:, body_id]
        body_quaternion = _tensor(self.robot.data.body_quat_w)[:, body_id]
        offsets = quat_apply_inverse(body_quaternion, grasp_center_w(self.env) - body_position)
        if not bool(torch.isfinite(offsets).all()) or float((offsets - offsets[0]).abs().amax()) > 1.0e-5:
            raise RuntimeError("Closed-jaw grasp-center geometry is nonfinite or inconsistent across clones")
        self.tcp_offset = offsets[0].clone()
        self.home_quaternion = body_quaternion.clone()
        self.diagnostics.update(
            tcp_offset_x_m=float(self.tcp_offset[0]),
            tcp_offset_y_m=float(self.tcp_offset[1]),
            tcp_offset_z_m=float(self.tcp_offset[2]),
            tcp_height_m=self.cfg.tcp_height,
        )

    def _build_ik(self) -> None:
        import newton
        import warp as wp

        import isaaclab.sim as sim_utils
        from isaaclab import cloner
        from isaaclab_newton.cloner import copy_newton_clone_source
        from isaaclab_newton.controllers.ik import (
            NewtonIKJointLimitObjectiveCfg,
            NewtonIKPoseObjectiveCfg,
            NewtonIKSolver,
            NewtonIKSolverCfg,
        )

        plan = sim_utils.SimulationContext.instance().get_clone_plan()
        if plan is None:
            raise RuntimeError("Pushing reset IK requires a Newton clone plan")
        asset_ids = cloner.path.get_asset_prototypes(plan, self.robot.cfg.prim_path)
        sources = cloner.path.get_asset_prototype_paths(plan)
        source_paths = [sources[index] for index in asset_ids if sources[index] is not None]
        if len(source_paths) != 1:
            raise RuntimeError("Expected exactly one SO-101 clone source for pushing IK")
        source = copy_newton_clone_source(source_paths[0])
        origin = -self.env.scene.env_origins[0]
        prototype = newton.ModelBuilder(up_axis=source.up_axis)
        prototype.add_builder(source, xform=wp.transform(wp.vec3(*origin.tolist()), wp.quat_identity()))
        self.ik_model = prototype.finalize(device=str(self.device))
        body_names = [str(label).rsplit("/", 1)[-1] for label in self.ik_model.body_label]
        self.ik_body_id = body_names.index("gripper")
        joint_names = [str(label).rsplit("/", 1)[-1] for label in self.ik_model.joint_label]
        starts = wp.to_torch(self.ik_model.joint_q_start).to(self.device, dtype=torch.long)
        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        self.coordinate_ids = torch.tensor(
            [int(starts[joint_names.index(name)]) for name in names], device=self.device, dtype=torch.long
        )
        self.ik_seed = wp.to_torch(self.ik_model.joint_q).to(self.device).repeat(self.num_envs, 1)
        self.joint_limits = _tensor(self.robot.data.soft_joint_pos_limits)[0].clone()
        objective_name = "pushing_grasp_center"
        self.ik_solver = NewtonIKSolver(
            NewtonIKSolverCfg(
                optimizer="lm",
                jacobian_mode="analytic",
                sampler="gauss",
                n_seeds=self.cfg.ik_seeds,
                noise_std=self.cfg.ik_noise_std,
                iterations=self.cfg.ik_iterations,
                lambda_initial=0.1,
                rng_seed=self.cfg.seed,
            ),
            model=self.ik_model,
            num_envs=self.num_envs,
            device=str(self.device),
            objectives=[
                NewtonIKPoseObjectiveCfg(
                    body_name="gripper",
                    name=objective_name,
                    body_offset_pos=tuple(float(v) for v in self.tcp_offset),
                    position_weight=100.0,
                    # SO-101 has only five controlled arm joints. Directional posture is
                    # supplied through the wrist-roll seed rather than an infeasible 6-D pose constraint.
                    rotation_weight=0.0,
                ),
                NewtonIKJointLimitObjectiveCfg(weight=1.0),
            ],
            link_resolver=lambda _name: self.ik_body_id,
        )
        self.pose_objective = self.ik_solver.objectives_by_name[objective_name]

    def _solve(self, position: torch.Tensor, seed: torch.Tensor, *, waypoint: str) -> tuple[torch.Tensor, torch.Tensor]:
        import warp as wp

        from isaaclab.utils.math import combine_frame_transforms

        self.pose_objective.position_objective.set_target_positions(wp.from_torch(position.contiguous(), dtype=wp.vec3))
        # The API still requires a rotation target, but its objective weight is zero.
        self.pose_objective.rotation_objective.set_target_rotations(
            wp.from_torch(self.home_quaternion.contiguous(), dtype=wp.vec4)
        )
        full_seed = self.ik_seed.clone()
        full_seed[:, self.coordinate_ids] = seed
        self.ik_solver.solve(wp.from_torch(full_seed.contiguous(), dtype=wp.float32))
        n = self.cfg.ik_seeds
        joint_q = wp.to_torch(self.ik_solver.joint_q).reshape(self.num_envs, n, -1)
        costs = wp.to_torch(self.ik_solver.costs).reshape(self.num_envs, n)
        body_pose = wp.to_torch(self.ik_solver.solver.body_q).reshape(self.num_envs, n, -1, 7)
        body = body_pose[:, :, self.ik_body_id]
        offset = self.tcp_offset.expand(self.num_envs, n, -1)
        identity = torch.zeros_like(body[:, :, 3:7])
        identity[:, :, 3] = 1.0
        actual_position, _ = combine_frame_transforms(
            body[:, :, :3].reshape(-1, 3),
            body[:, :, 3:7].reshape(-1, 4),
            offset.reshape(-1, 3),
            identity.reshape(-1, 4),
        )
        actual_position = actual_position.reshape(self.num_envs, n, 3)
        position_error = torch.linalg.vector_norm(actual_position - position[:, None], dim=-1)
        arm = joint_q[:, :, self.coordinate_ids[:5]]
        limits = self.joint_limits[:5]
        margin = torch.minimum(arm - limits[:, 0], limits[:, 1] - arm).amin(-1)
        continuity = torch.linalg.vector_norm(arm - seed[:, None, :5], dim=-1)
        finite = torch.isfinite(joint_q).all(-1) & torch.isfinite(costs)
        position_ok = position_error <= self.cfg.ik_position_tolerance
        margin_ok = margin >= self.cfg.ik_joint_margin
        valid = finite & position_ok & margin_ok
        score = continuity + 20.0 * position_error
        valid_score = score.masked_fill(~valid, torch.inf)
        fallback = torch.nan_to_num(score, nan=torch.inf, posinf=torch.inf, neginf=torch.inf).argmin(-1)
        selected = torch.where(valid.any(-1), valid_score.argmin(-1), fallback)
        rows = torch.arange(self.num_envs, device=self.device)
        solved = joint_q[rows, selected][:, self.coordinate_ids].clone()
        solved[:, -1] = GRASP_GRIPPER_POSITION
        ok = valid.any(-1)
        solved[~ok] = seed[~ok]
        selected_position = position_error[rows, selected]
        selected_margin = margin[rows, selected]
        self.diagnostics.update(
            ik_last_waypoint=waypoint,
            ik_selected_position_error_max_m=float(selected_position.max()),
            ik_selected_joint_margin_min_rad=float(selected_margin.min()),
            ik_valid_rate=float(ok.float().mean()),
            ik_reject_nonfinite=self.diagnostics.get("ik_reject_nonfinite", 0) + int((~finite.any(-1)).sum()),
            ik_reject_position=self.diagnostics.get("ik_reject_position", 0)
            + int((finite.any(-1) & ~(finite & position_ok).any(-1)).sum()),
            ik_reject_joint_margin=self.diagnostics.get("ik_reject_joint_margin", 0)
            + int(((finite & position_ok).any(-1) & ~valid.any(-1)).sum()),
        )
        return solved, ok

    def _simulate(self, steps: int, target: torch.Tensor) -> None:
        for _ in range(steps):
            self.robot.set_joint_position_target_index(target=target)
            self.robot.set_joint_velocity_target_index(target=self.zeros)
            self.env.scene.write_data_to_sim()
            self.env.sim.step()
            self.env.scene.update(self.env.physics_dt)

    def _move_robot(self, target: torch.Tensor, steps: int) -> None:
        start = _tensor(self.robot.data.joint_pos).clone()
        for step in range(1, steps + 1):
            self._simulate(1, torch.lerp(start, target, step / steps))

    def _contact_force(self) -> torch.Tensor:
        force = _tensor(self.env.scene.sensors["puck_jaw_contact"].data.force_matrix_w)
        return torch.linalg.vector_norm(force[:, 0], dim=-1).amax(dim=-1)

    def _contact(self) -> torch.Tensor:
        return self._contact_force() > self.cfg.contact_force_threshold

    def _measurement(self, start_xy: torch.Tensor) -> dict[str, torch.Tensor]:
        puck_position = _tensor(self.puck.data.root_pos_w)
        local_xy = puck_position[:, :2] - self.env.scene.env_origins[:, :2]
        goal = local_xy.new_tensor(GOAL_POSITION[:2]).expand_as(local_xy)
        progress, lateral = progress_geometry(start_xy, goal, local_xy)
        speed = torch.linalg.vector_norm(_tensor(self.puck.data.root_lin_vel_w), dim=-1)
        distance = torch.linalg.vector_norm(local_xy - goal, dim=-1)
        bounds = PUCK_IN_BOUNDS_RANGE
        local_position = puck_position - self.env.scene.env_origins
        in_bounds = (
            (local_position[:, 0] >= bounds["x"][0])
            & (local_position[:, 0] <= bounds["x"][1])
            & (local_position[:, 1] >= bounds["y"][0])
            & (local_position[:, 1] <= bounds["y"][1])
            & (local_position[:, 2] >= bounds["z"][0])
            & (local_position[:, 2] <= bounds["z"][1])
        )
        finite = torch.isfinite(_tensor(self.robot.data.joint_pos)).all(-1) & torch.isfinite(
            _tensor(self.puck.data.root_state_w)
        ).all(-1)
        return {
            "xy": local_xy,
            "progress": progress,
            "lateral": lateral,
            "speed": speed,
            "distance": distance,
            "contact_force": self._contact_force(),
            "contact": self._contact(),
            "safe": in_bounds & finite & (lateral <= self.cfg.lateral_tolerance),
        }

    def _snapshot(self, env_id: int, phase: int, target: torch.Tensor, progress: float) -> dict[str, torch.Tensor]:
        pose = torch.cat((_tensor(self.puck.data.root_pos_w), _tensor(self.puck.data.root_quat_w)), dim=-1).clone()
        pose[:, :3] -= self.env.scene.env_origins
        velocity = torch.cat((_tensor(self.puck.data.root_lin_vel_w), _tensor(self.puck.data.root_ang_vel_w)), dim=-1)
        return {
            "joint_position": _tensor(self.robot.data.joint_pos)[env_id].detach().clone(),
            "joint_velocity": _tensor(self.robot.data.joint_vel)[env_id].detach().clone(),
            "joint_target": target[env_id].detach().clone(),
            "puck_pose": pose[env_id].detach().clone(),
            "puck_velocity": velocity[env_id].detach().clone(),
            "phase": torch.tensor(phase, device=self.device, dtype=torch.long),
            "difficulty": torch.tensor(min(1.0, max(0.0, progress)), device=self.device),
            "source_id": self.current_source_ids[env_id].detach().clone(),
        }

    def _camera_geometry(self, puck_position_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return sphere bounds, projected centers and geometric visibility for current camera poses."""
        from isaaclab.utils.math import quat_apply_inverse

        camera_position = _tensor(self.camera.data.pos_w)
        camera_quaternion = _tensor(self.camera.data.quat_w_ros)
        center_camera = quat_apply_inverse(camera_quaternion, puck_position_w - camera_position)
        radius = math.sqrt(PUCK_RADIUS**2 + (PUCK_HEIGHT / 2) ** 2)
        bounds, in_front = project_sphere_bounds(center_camera, radius)
        centers = torch.stack(
            (
                CAMERA_FOCAL_LENGTH_PIXELS * center_camera[:, 0] / center_camera[:, 2] + CAMERA_IMAGE_SIZE[1] / 2,
                CAMERA_FOCAL_LENGTH_PIXELS * center_camera[:, 1] / center_camera[:, 2] + CAMERA_IMAGE_SIZE[0] / 2,
            ),
            dim=-1,
        )
        visible = in_front & policy_crop_visibility(bounds, self.cfg.visibility_margin_pixels)
        return bounds, centers, visible

    def _render_visibility(self, bounds: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        output = _tensor(self.camera.data.output["semantic_segmentation"])
        info = self.camera.data.info.get("semantic_segmentation") or {}
        ids = semantic_label_ids(info.get("idToLabels", {}), "class", "puck")
        if not ids:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device), {
                "pixel_count": torch.zeros(self.num_envs, dtype=torch.long, device=self.device),
                "coverage_ratio": torch.zeros(self.num_envs, device=self.device),
                "expected_projected_area": torch.zeros(self.num_envs, device=self.device),
                "clearance": torch.zeros((self.num_envs, 4), dtype=torch.long, device=self.device),
            }
        expected_area = (math.pi / 4.0) * (bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1])
        return rendered_visibility(
            output,
            ids,
            expected_area,
            margin_pixels=self.cfg.visibility_margin_pixels,
            min_pixels=self.cfg.visibility_min_pixels,
            min_coverage_ratio=self.cfg.visibility_min_coverage_ratio,
        )

    def _attempt(
        self,
        attempt: int,
        candidate_xy: torch.Tensor,
        source_ids: torch.Tensor,
        active_candidates: torch.Tensor,
    ) -> list[dict[int, dict[str, torch.Tensor]]]:
        self.current_source_ids = source_ids
        target = self._write_initial_state(candidate_xy)
        measured_joint_position = _tensor(self.robot.data.joint_pos).clone()
        measured_joint_velocity = _tensor(self.robot.data.joint_vel).clone()
        measured_puck_pose = torch.cat(
            (_tensor(self.puck.data.root_pos_w) - self.env.scene.env_origins, _tensor(self.puck.data.root_quat_w)),
            dim=-1,
        ).clone()
        measured_puck_velocity = torch.cat(
            (_tensor(self.puck.data.root_lin_vel_w), _tensor(self.puck.data.root_ang_vel_w)), dim=-1
        ).clone()
        commanded_puck_pose = _tensor(self.puck.data.default_root_pose).clone()
        commanded_puck_pose[:, :3] = measured_puck_pose.new_tensor(PUCK_INITIAL_POSITION)
        commanded_puck_pose[:, :2] = candidate_xy
        home_metrics = canonical_post_restore_metrics(
            measured_joint_position,
            measured_joint_velocity,
            measured_puck_pose,
            measured_puck_velocity,
            target,
            commanded_puck_pose,
        )
        home_valid = canonical_post_restore_mask(
            home_metrics,
            joint_position_drift_max=self.cfg.canonical_joint_position_drift_max,
            puck_position_drift_max=self.cfg.canonical_puck_position_drift_max,
            puck_orientation_drift_max=self.cfg.canonical_puck_orientation_drift_max,
            joint_speed_max=self.cfg.canonical_joint_speed_max,
            puck_linear_speed_max=self.cfg.canonical_puck_linear_speed_max,
            puck_angular_speed_max=self.cfg.canonical_puck_angular_speed_max,
        )
        diagnostic_names = {
            "joint_position_drift": "home_validation_max_joint_position_drift_rad",
            "puck_position_drift": "home_validation_max_puck_position_drift_m",
            "puck_orientation_drift": "home_validation_max_puck_orientation_drift_rad",
            "joint_speed": "home_validation_max_joint_speed_rad_s",
            "puck_linear_speed": "home_validation_max_puck_linear_speed_m_s",
            "puck_angular_speed": "home_validation_max_puck_angular_speed_rad_s",
        }
        for metric_name, diagnostic_name in diagnostic_names.items():
            self.diagnostics[diagnostic_name] = max(
                self.diagnostics.get(diagnostic_name, 0.0), float(home_metrics[metric_name][active_candidates].max())
            )

        start_xy = measured_puck_pose[:, :2]
        home_measurement = self._measurement(start_xy)
        bounds, _, geometric_visible = self._camera_geometry(_tensor(self.puck.data.root_pos_w))
        render_visible, render_metrics = self._render_visibility(bounds)
        valid = (
            active_candidates
            & home_valid
            & home_measurement["safe"]
            & ~home_measurement["contact"]
            & geometric_visible
            & render_visible
        )
        for env_id in torch.where(active_candidates)[0].tolist():
            source_id = int(source_ids[env_id])
            self.candidate_geometric[source_id] = bool(geometric_visible[env_id])
            self.candidate_rendered[source_id] = bool(render_visible[env_id])
        self.diagnostics["geometrically_visible"] = self.diagnostics.get("geometrically_visible", 0) + int(
            (active_candidates & geometric_visible).sum()
        )
        self.diagnostics["render_visible"] = self.diagnostics.get("render_visible", 0) + int(
            (active_candidates & render_visible).sum()
        )
        self.diagnostics["render_max_pixel_count"] = max(
            self.diagnostics.get("render_max_pixel_count", 0), int(render_metrics["pixel_count"].max())
        )
        self.diagnostics["render_min_pixel_count"] = min(
            self.diagnostics.get("render_min_pixel_count", math.inf),
            int(render_metrics["pixel_count"][active_candidates].min()),
        )
        self.diagnostics["render_min_coverage_ratio"] = min(
            self.diagnostics.get("render_min_coverage_ratio", math.inf),
            float(render_metrics["coverage_ratio"][active_candidates].min()),
        )
        self.diagnostics["geometry_min_margin_pixels"] = min(
            self.diagnostics.get("geometry_min_margin_pixels", math.inf),
            float(policy_crop_clearance(bounds)[active_candidates].amin()),
        )
        goal_xy = start_xy.new_tensor(GOAL_POSITION[:2]).expand_as(start_xy)
        direction = goal_xy - start_xy
        direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        captured: list[dict[int, dict[str, torch.Tensor]]] = [dict() for _ in range(self.num_envs)]
        for env_id in torch.where(valid)[0].tolist():
            captured[env_id][0] = self._snapshot(env_id, 0, target, 0.0)
        contact_rejected = active_candidates & home_measurement["contact"]
        approach_force_rejected = torch.zeros_like(valid)
        push_force_rejected = torch.zeros_like(valid)
        unsafe_rejected = active_candidates & ~home_measurement["safe"]
        monotonic_rejected = torch.zeros_like(valid)
        trajectory_max_force = torch.zeros(self.num_envs, device=self.device)

        behind = start_xy - self.cfg.behind_offset * direction
        target, solved = self._solve(local_tcp_targets(behind, self.cfg.tcp_height), target, waypoint="behind")
        valid &= solved
        self._move_robot(target, self.cfg.move_steps)
        measurement = self._measurement(start_xy)
        trajectory_max_force, force_rejected = update_force_envelope(
            trajectory_max_force, measurement["contact_force"], valid, self.cfg.max_contact_force
        )
        approach_force_rejected |= force_rejected
        valid &= ~force_rejected
        unsafe_rejected |= valid & ~measurement["safe"]
        contact_rejected |= valid & measurement["contact"]
        valid &= measurement["safe"] & ~measurement["contact"]
        distance_to_center = self.cfg.behind_offset
        contact_seen = torch.zeros_like(valid)
        pending = torch.zeros_like(valid)
        settle_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        last_no_contact: list[dict[str, torch.Tensor] | None] = [None] * self.num_envs
        pending_precontact: list[dict[str, torch.Tensor] | None] = [None] * self.num_envs
        command_xy = behind.clone()
        contact_command_xy = behind.clone()
        while distance_to_center > -self.cfg.approach_step and not bool((contact_seen | ~valid).all()):
            distance_to_center -= self.cfg.approach_step
            endpoint_xy = start_xy - distance_to_center * direction
            start_target = target.clone()
            endpoint_target, solved = self._solve(
                local_tcp_targets(endpoint_xy, self.cfg.tcp_height),
                target,
                waypoint=f"approach_{distance_to_center:.3f}",
            )
            valid &= solved | pending | contact_seen
            for step in range(1, self.cfg.move_steps + 1):
                blend = step / self.cfg.move_steps
                proposed = torch.lerp(start_target, endpoint_target, blend)
                proposed_xy = torch.lerp(command_xy, endpoint_xy, blend)
                held = pending | contact_seen
                target = torch.where(held.unsqueeze(-1), target, proposed)
                self._simulate(1, target)
                measurement = self._measurement(start_xy)
                monitored = valid.clone()
                trajectory_max_force, force_rejected = update_force_envelope(
                    trajectory_max_force,
                    measurement["contact_force"],
                    monitored,
                    self.cfg.max_contact_force,
                )
                approach_force_rejected |= force_rejected
                valid &= ~force_rejected
                unsafe_rejected |= valid & ~measurement["safe"]
                valid &= measurement["safe"]

                previously_pending = pending.clone()
                displacement = torch.linalg.vector_norm(measurement["xy"] - start_xy, dim=-1)
                hard_contact_failure = previously_pending & (
                    ~measurement["safe"]
                    | (measurement["contact_force"] > self.cfg.max_contact_force)
                    | (displacement > self.cfg.monotonic_tolerance)
                )
                lost_contact = previously_pending & ~measurement["contact"] & ~hard_contact_failure
                valid &= ~hard_contact_failure
                contact_rejected |= hard_contact_failure
                pending &= ~(hard_contact_failure | lost_contact)
                settle_count = torch.where(
                    previously_pending & measurement["contact"] & ~hard_contact_failure,
                    settle_count + 1,
                    settle_count,
                )
                settle_count = torch.where(lost_contact | hard_contact_failure, 0, settle_count)
                settled = pending & (settle_count >= self.cfg.contact_settle_steps)
                for env_id in torch.where(settled)[0].tolist():
                    precontact = pending_precontact[env_id]
                    if precontact is None:
                        valid[env_id] = False
                        continue
                    captured[env_id][1] = precontact
                    captured[env_id][2] = self._snapshot(env_id, 2, target, float(measurement["progress"][env_id]))
                contact_seen |= settled
                pending &= ~settled

                active = valid & ~pending & ~contact_seen
                no_contact = active & ~measurement["contact"]
                for env_id in torch.where(no_contact)[0].tolist():
                    last_no_contact[env_id] = self._snapshot(env_id, 1, target, 0.0)
                new_contact = active & measurement["contact"]
                for env_id in torch.where(new_contact)[0].tolist():
                    contact_displacement = float(displacement[env_id])
                    contact_force = float(measurement["contact_force"][env_id])
                    self.diagnostics["best_first_contact_displacement_m"] = min(
                        self.diagnostics.get("best_first_contact_displacement_m", math.inf), contact_displacement
                    )
                    if (
                        last_no_contact[env_id] is None
                        or contact_displacement > self.cfg.monotonic_tolerance
                        or contact_force > self.cfg.max_contact_force
                    ):
                        valid[env_id] = False
                        contact_rejected[env_id] = True
                        continue
                    pending[env_id] = True
                    settle_count[env_id] = 0
                    pending_precontact[env_id] = last_no_contact[env_id]
                    contact_command_xy[env_id] = proposed_xy[env_id]
                if bool((contact_seen | ~valid).all()):
                    break
            command_xy = torch.where((pending | contact_seen).unsqueeze(-1), contact_command_xy, endpoint_xy)
        contact_rejected |= valid & ~contact_seen
        valid &= contact_seen

        push_start_xy = contact_command_xy
        path_distance = ((goal_xy - push_start_xy) * direction).sum(-1) + self.cfg.through_goal
        travelled = torch.zeros_like(path_distance)
        previous_progress = torch.zeros_like(path_distance)
        stable = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        completed = torch.zeros_like(valid)
        push_physics_steps = 0
        control_samples = 0
        hold_physics_steps = 0

        def advance_push_physics(command: torch.Tensor) -> dict[str, torch.Tensor]:
            nonlocal valid, stable, completed, push_force_rejected, unsafe_rejected
            nonlocal trajectory_max_force, push_physics_steps, control_samples
            monitored = valid & ~completed
            self._simulate(1, command)
            current = self._measurement(start_xy)
            trajectory_max_force, force_rejected = update_force_envelope(
                trajectory_max_force,
                current["contact_force"],
                monitored,
                self.cfg.max_contact_force,
            )
            push_force_rejected |= force_rejected
            unsafe_rejected |= monitored & ~current["safe"]
            valid &= ~monitored | (current["safe"] & ~force_rejected)
            push_physics_steps += 1
            if is_control_boundary(push_physics_steps, self.control_step_ratio):
                counting = valid & ~completed
                stable_now = (
                    counting
                    & (current["distance"] <= self.cfg.success_tolerance)
                    & (current["speed"] < self.cfg.success_max_speed)
                )
                stable = torch.where(counting, consecutive_counts(stable, stable_now), stable)
                completed |= counting & (stable >= self.cfg.success_stable_steps)
                control_samples += 1
            return current

        waypoint_index = 0
        active = active_rollout_mask(valid, completed, travelled, path_distance)
        while bool(active.any()):
            waypoint_index += 1
            proposed_travelled = torch.minimum(travelled + self.cfg.push_step, path_distance)
            travelled = torch.where(active, proposed_travelled, travelled)
            xy = push_start_xy + travelled[:, None] * direction
            old_target = target.clone()
            proposed_target, solved = self._solve(
                local_tcp_targets(xy, self.cfg.tcp_height), target, waypoint=f"push_{waypoint_index}"
            )
            target = torch.where(active.unsqueeze(-1), proposed_target, old_target)
            valid &= solved | ~active
            start_joint = _tensor(self.robot.data.joint_pos).clone()
            command_target = old_target
            measurement = self._measurement(start_xy)
            for step in range(1, self.cfg.move_steps + 1):
                moving = active & valid & ~completed
                proposed_command = torch.lerp(start_joint, target, step / self.cfg.move_steps)
                command_target = torch.where(moving.unsqueeze(-1), proposed_command, command_target)
                measurement = advance_push_physics(command_target)
            target = command_target
            monotonic = measurement["progress"] + self.cfg.monotonic_tolerance >= previous_progress
            endpoint_live = active & valid & ~completed
            monotonic_rejected |= endpoint_live & ~monotonic
            valid &= ~endpoint_live | monotonic
            previous_progress = torch.where(
                active, torch.maximum(previous_progress, measurement["progress"]), previous_progress
            )
            live = valid & ~completed
            for env_id in torch.where(live)[0].tolist():
                phase = classify_push_phase(
                    float(measurement["progress"][env_id]),
                    bool(measurement["contact"][env_id]),
                    self.cfg,
                    puck_displacement=float(torch.linalg.vector_norm(measurement["xy"][env_id] - start_xy[env_id])),
                )
                if phase is not None and phase >= 3 and phase not in captured[env_id]:
                    captured[env_id][phase] = self._snapshot(
                        env_id, phase, target, float(measurement["progress"][env_id])
                    )
            at_goal = live & (measurement["distance"] <= self.cfg.success_tolerance)
            if bool(at_goal.any()):
                max_hold_frames = 2 * self.cfg.success_stable_steps * self.control_step_ratio
                for _ in range(max_hold_frames):
                    advance_push_physics(target)
                    hold_physics_steps += 1
            active = active_rollout_mask(valid, completed, travelled, path_distance)

        physical_success = completed
        complete_ids = [index for index in torch.where(physical_success)[0].tolist() if len(captured[index]) == 6]
        complete_rollouts = [captured[index] for index in complete_ids]
        accepted_force_max = float(trajectory_max_force[complete_ids].max()) if complete_ids else 0.0
        if accepted_force_max > self.cfg.max_contact_force:
            raise RuntimeError(
                f"Internal validation error: accepted rollout force {accepted_force_max:.6f} N exceeds "
                f"{self.cfg.max_contact_force:.6f} N"
            )
        missing_phase_counts = dict(self.diagnostics.get("missing_phase_counts", {}))
        incomplete = 0
        for env_id in torch.where(physical_success)[0].tolist():
            missing = set(range(len(PHASE_NAMES))) - set(captured[env_id])
            if missing:
                incomplete += 1
                for phase in sorted(missing):
                    name = PHASE_NAMES[phase]
                    missing_phase_counts[name] = missing_phase_counts.get(name, 0) + 1
        exhausted_without_success = valid & ~physical_success & (travelled >= path_distance)
        final_measurement = self._measurement(start_xy)
        for env_id in torch.where(active_candidates)[0].tolist():
            source_id = int(self.current_source_ids[env_id])
            if len(captured[env_id]) == len(PHASE_NAMES) and physical_success[env_id]:
                reason = "success"
            elif not home_valid[env_id]:
                reason = "home"
            elif not geometric_visible[env_id]:
                reason = "geometry"
            elif not render_visible[env_id]:
                reason = "render"
            elif approach_force_rejected[env_id]:
                reason = "approach_force"
            elif push_force_rejected[env_id]:
                reason = "push_force"
            elif contact_rejected[env_id]:
                reason = "contact"
            elif unsafe_rejected[env_id]:
                reason = "unsafe"
            elif monotonic_rejected[env_id]:
                reason = "monotonic"
            elif exhausted_without_success[env_id]:
                reason = "unstable_goal"
            else:
                reason = "incomplete"
            self.candidate_rejection[source_id] = reason
        self.diagnostics.update(
            contact_rate=max(self.diagnostics.get("contact_rate", 0.0), float(contact_seen.float().mean())),
            best_progress=max(self.diagnostics.get("best_progress", 0.0), float(previous_progress.max())),
            best_lateral_error_m=min(
                self.diagnostics.get("best_lateral_error_m", math.inf),
                float(final_measurement["lateral"].min()),
            ),
            success_rate=max(self.diagnostics.get("success_rate", 0.0), float(physical_success.float().mean())),
            success_stable_count_max=max(self.diagnostics.get("success_stable_count_max", 0), int(stable.max())),
            max_contact_force_n=max(
                self.diagnostics.get("max_contact_force_n", 0.0), float(trajectory_max_force.max())
            ),
            all_attempt_max_contact_force_n=max(
                self.diagnostics.get("all_attempt_max_contact_force_n", 0.0),
                float(trajectory_max_force.max()),
            ),
            accepted_rollout_max_contact_force_n=max(
                self.diagnostics.get("accepted_rollout_max_contact_force_n", 0.0),
                accepted_force_max,
            ),
            push_physics_steps=self.diagnostics.get("push_physics_steps", 0) + push_physics_steps,
            hold_physics_steps=self.diagnostics.get("hold_physics_steps", 0) + hold_physics_steps,
            control_boundary_samples=self.diagnostics.get("control_boundary_samples", 0) + control_samples,
            physical_stable_successes=self.diagnostics.get("physical_stable_successes", 0)
            + int(physical_success.sum()),
            complete_six_phase_rollouts=self.diagnostics.get("complete_six_phase_rollouts", 0) + len(complete_rollouts),
            incomplete_physical_successes=self.diagnostics.get("incomplete_physical_successes", 0) + incomplete,
            missing_phase_counts=missing_phase_counts,
            attempted_opportunities=self.diagnostics.get("attempted_opportunities", 0) + int(active_candidates.sum()),
            home_physics_rejections=self.diagnostics.get("home_physics_rejections", 0)
            + int((active_candidates & ~home_valid).sum()),
            geometric_visibility_rejections=self.diagnostics.get("geometric_visibility_rejections", 0)
            + int((active_candidates & ~geometric_visible).sum()),
            render_visibility_rejections=self.diagnostics.get("render_visibility_rejections", 0)
            + int((active_candidates & ~render_visible).sum()),
            contact_rejections=self.diagnostics.get("contact_rejections", 0) + int(contact_rejected.sum()),
            approach_force_rejections=self.diagnostics.get("approach_force_rejections", 0)
            + int(approach_force_rejected.sum()),
            push_force_rejections=self.diagnostics.get("push_force_rejections", 0) + int(push_force_rejected.sum()),
            unsafe_state_rejections=self.diagnostics.get("unsafe_state_rejections", 0) + int(unsafe_rejected.sum()),
            monotonic_progress_rejections=self.diagnostics.get("monotonic_progress_rejections", 0)
            + int(monotonic_rejected.sum()),
            unstable_goal_rejections=self.diagnostics.get("unstable_goal_rejections", 0)
            + int(exhausted_without_success.sum()),
            attempt=attempt + 1,
        )
        return complete_rollouts

    def _kinematic_feasibility(self, candidate_xy: torch.Tensor) -> torch.Tensor:
        """Require valid continuous IK at behind, contact, path, goal and through-goal waypoints."""
        count = len(candidate_xy)
        if count == 0 or count > self.num_envs:
            raise ValueError("kinematic feasibility batches must contain 1..num_envs candidates")
        padded = torch.cat((candidate_xy, candidate_xy[-1:].repeat(self.num_envs - count, 1)))
        goal = padded.new_tensor(GOAL_POSITION[:2]).expand_as(padded)
        direction = goal - padded
        direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        initial = self.zeros.new_tensor(PLANAR_PUSHING_INITIAL_JOINT_POSITION).expand(self.num_envs, -1).clone()
        initial[:, -1] = GRASP_GRIPPER_POSITION
        target = initial
        feasible = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        waypoints = [("behind", padded - self.cfg.behind_offset * direction), ("contact", padded)]
        waypoints.extend(
            (f"path_{fraction:.2f}", padded + fraction * (goal - padded)) for fraction in (0.25, 0.50, 0.75, 1.0)
        )
        waypoints.append(("through_goal", goal + self.cfg.through_goal * direction))
        for name, xy in waypoints:
            target, solved = self._solve(
                local_tcp_targets(xy, self.cfg.tcp_height), target, waypoint=f"eligibility_{name}"
            )
            feasible &= solved
        return feasible[:count]

    def _candidate_census(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create a deterministic fixed census over camera-, task- and IK-eligible starts."""
        from isaaclab.utils.math import quat_apply_inverse

        bin_count = math.prod(self.cfg.image_bins)
        proposal_count = bin_count * self.cfg.candidates_per_bin * 64
        random = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        proposal_xy = torch.empty((proposal_count, 2)).uniform_(
            -self.cfg.puck_xy_half_range, self.cfg.puck_xy_half_range, generator=random
        )
        proposal_xy += torch.tensor(PUCK_INITIAL_POSITION[:2])
        world = torch.cat(
            (
                proposal_xy.to(self.device),
                torch.full((proposal_count, 1), PUCK_INITIAL_POSITION[2], device=self.device),
            ),
            dim=-1,
        )
        world += self.env.scene.env_origins[0]
        camera_position = _tensor(self.camera.data.pos_w)[0].expand(proposal_count, -1)
        camera_quaternion = _tensor(self.camera.data.quat_w_ros)[0].expand(proposal_count, -1)
        center_camera = quat_apply_inverse(camera_quaternion, world - camera_position)
        radius = math.sqrt(PUCK_RADIUS**2 + (PUCK_HEIGHT / 2) ** 2)
        bounds, in_front = project_sphere_bounds(center_camera, radius)
        visible = in_front & policy_crop_visibility(bounds, self.cfg.visibility_margin_pixels)
        visible &= principled_proposal_mask(
            proposal_xy.to(self.device),
            goal_xy=GOAL_POSITION[:2],
            in_bounds_range=PUCK_IN_BOUNDS_RANGE,
            minimum_goal_separation=self.cfg.minimum_goal_separation,
        )
        uv = torch.stack(
            (
                CAMERA_FOCAL_LENGTH_PIXELS * center_camera[:, 0] / center_camera[:, 2] + CAMERA_IMAGE_SIZE[1] / 2,
                CAMERA_FOCAL_LENGTH_PIXELS * center_camera[:, 1] / center_camera[:, 2] + CAMERA_IMAGE_SIZE[0] / 2,
            ),
            dim=-1,
        )
        if not bool(visible.any()):
            raise RuntimeError(
                "no geometrically visible start candidates; "
                f"camera_center_range={center_camera.amin(0).tolist()}..{center_camera.amax(0).tolist()}, "
                f"projected_center_range={uv.amin(0).tolist()}..{uv.amax(0).tolist()}, "
                f"projected_bounds_range={torch.nan_to_num(bounds).amin(0).tolist()}.."
                f"{torch.nan_to_num(bounds).amax(0).tolist()}"
            )
        proposal_bins, region = oriented_image_bin_ids(uv, visible, self.cfg.image_bins)
        selected_indices: list[torch.Tensor] = []
        kinematic_counts: list[int] = []
        for bin_id in range(bin_count):
            eligible_indices = torch.where((proposal_bins == bin_id) & visible)[0]
            accepted: list[torch.Tensor] = []
            accepted_count = 0
            for start in range(0, len(eligible_indices), self.num_envs):
                batch_indices = eligible_indices[start : start + self.num_envs]
                feasible = self._kinematic_feasibility(proposal_xy.to(self.device)[batch_indices])
                good = batch_indices[feasible]
                if len(good):
                    accepted.append(good)
                    accepted_count += len(good)
                if accepted_count >= self.cfg.candidates_per_bin:
                    break
            kinematic_counts.append(accepted_count)
            if accepted_count < self.cfg.candidates_per_bin:
                raise RuntimeError(
                    f"image bin {bin_id} has {accepted_count} explicitly IK-feasible candidates "
                    f"for fixed census budget {self.cfg.candidates_per_bin}"
                )
            selected_indices.append(torch.cat(accepted)[: self.cfg.candidates_per_bin])
        indices = torch.cat(selected_indices)
        eligible_bins = torch.ones(bin_count, dtype=torch.bool, device=self.device)
        candidates = proposal_xy.to(self.device)[indices]
        bins = proposal_bins[indices]
        quotas = equal_bin_quotas(eligible_bins, self.cfg.rows_per_phase).to(self.device)
        self.diagnostics.update(
            candidate_proposals=proposal_count,
            candidate_census=len(candidates),
            eligible_bins=eligible_bins.cpu().tolist(),
            policy_image_region_uv=region.detach().cpu().tolist(),
            fixed_bin_quotas=quotas.cpu().tolist(),
            explicitly_ik_feasible_per_bin=kinematic_counts,
        )
        return candidates, bins, quotas

    def _generate_home_bank(
        self, candidates: torch.Tensor, candidate_bins: torch.Tensor, quotas: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Settle and validate independent phase-0 candidates, then apply immutable image-bin quotas."""
        snapshots: dict[int, dict[str, torch.Tensor]] = {}
        settled_centers: dict[int, torch.Tensor] = {}
        settled_geometric_clearance: dict[int, torch.Tensor] = {}
        settled_clearance: dict[int, torch.Tensor] = {}
        settled_pixel_count: dict[int, torch.Tensor] = {}
        settled_coverage_ratio: dict[int, torch.Tensor] = {}
        valid_ids: list[int] = []
        valid_bins: list[int] = []
        valid_per_bin = torch.zeros(len(quotas), dtype=torch.long)
        for start in range(0, len(candidates), self.num_envs):
            batch = candidates[start : start + self.num_envs]
            count = len(batch)
            active = torch.arange(self.num_envs, device=self.device) < count
            if count < self.num_envs:
                batch = torch.cat((batch, batch[-1:].repeat(self.num_envs - count, 1)))
            source_ids = torch.arange(start, start + self.num_envs, device=self.device, dtype=torch.long)
            self.current_source_ids = source_ids
            target = self._write_initial_state(batch)
            measured_joint_position = _tensor(self.robot.data.joint_pos).clone()
            measured_joint_velocity = _tensor(self.robot.data.joint_vel).clone()
            measured_puck_pose = torch.cat(
                (_tensor(self.puck.data.root_pos_w) - self.env.scene.env_origins, _tensor(self.puck.data.root_quat_w)),
                dim=-1,
            ).clone()
            measured_puck_velocity = torch.cat(
                (_tensor(self.puck.data.root_lin_vel_w), _tensor(self.puck.data.root_ang_vel_w)), dim=-1
            ).clone()
            commanded_puck_pose = _tensor(self.puck.data.default_root_pose).clone()
            commanded_puck_pose[:, :3] = measured_puck_pose.new_tensor(PUCK_INITIAL_POSITION)
            commanded_puck_pose[:, :2] = batch
            metrics = canonical_post_restore_metrics(
                measured_joint_position,
                measured_joint_velocity,
                measured_puck_pose,
                measured_puck_velocity,
                target,
                commanded_puck_pose,
            )
            physical = canonical_post_restore_mask(
                metrics,
                joint_position_drift_max=self.cfg.canonical_joint_position_drift_max,
                puck_position_drift_max=self.cfg.canonical_puck_position_drift_max,
                puck_orientation_drift_max=self.cfg.canonical_puck_orientation_drift_max,
                joint_speed_max=self.cfg.canonical_joint_speed_max,
                puck_linear_speed_max=self.cfg.canonical_puck_linear_speed_max,
                puck_angular_speed_max=self.cfg.canonical_puck_angular_speed_max,
            )
            start_xy = measured_puck_pose[:, :2]
            measurement = self._measurement(start_xy)
            bounds, centers, geometric = self._camera_geometry(_tensor(self.puck.data.root_pos_w))
            rendered, render_metrics = self._render_visibility(bounds)
            valid = active & physical & measurement["safe"] & ~measurement["contact"] & geometric & rendered
            for env_id in torch.where(valid)[0].tolist():
                source_id = int(source_ids[env_id])
                bin_id = int(candidate_bins[source_id])
                snapshots[source_id] = self._snapshot(env_id, 0, target, 0.0)
                settled_centers[source_id] = centers[env_id].detach().clone()
                settled_geometric_clearance[source_id] = policy_crop_clearance(bounds)[env_id].detach().clone()
                settled_clearance[source_id] = render_metrics["clearance"][env_id].detach().clone()
                settled_pixel_count[source_id] = render_metrics["pixel_count"][env_id].detach().clone()
                settled_coverage_ratio[source_id] = render_metrics["coverage_ratio"][env_id].detach().clone()
                valid_ids.append(source_id)
                valid_bins.append(bin_id)
                valid_per_bin[bin_id] += 1
            self.diagnostics["home_render_min_pixel_count"] = min(
                self.diagnostics.get("home_render_min_pixel_count", math.inf),
                int(render_metrics["pixel_count"][active].min()),
            )
            self.diagnostics["home_render_min_coverage_ratio"] = min(
                self.diagnostics.get("home_render_min_coverage_ratio", math.inf),
                float(render_metrics["coverage_ratio"][active].min()),
            )
        valid_id_tensor = torch.tensor(valid_ids, dtype=torch.long)
        valid_bin_tensor = torch.tensor(valid_bins, dtype=torch.long)
        selected = select_successes_by_quota(
            valid_id_tensor,
            valid_bin_tensor,
            quotas.cpu(),
            seed=self.cfg.seed + 1,
        )
        rows = {name: torch.stack([snapshots[int(source_id)][name] for source_id in selected]) for name in STATE_SHAPES}
        selected_xy = rows["puck_pose"][:, :2]
        if len(torch.unique(selected_xy, dim=0)) != self.cfg.rows_per_phase:
            raise RuntimeError("phase-0 bank must contain 128 unique measured puck XY starts")
        selected_centers = torch.stack([settled_centers[int(source_id)] for source_id in selected])
        selected_geometric_clearance = torch.stack(
            [settled_geometric_clearance[int(source_id)] for source_id in selected]
        )
        selected_clearance = torch.stack([settled_clearance[int(source_id)] for source_id in selected])
        selected_pixel_count = torch.stack([settled_pixel_count[int(source_id)] for source_id in selected])
        selected_coverage_ratio = torch.stack([settled_coverage_ratio[int(source_id)] for source_id in selected])
        minimum_geometric_clearance = float(selected_geometric_clearance.amin())
        minimum_clearance = int(selected_clearance.amin())
        if minimum_geometric_clearance < self.cfg.visibility_margin_pixels:
            raise RuntimeError(
                f"selected phase-0 projected clearance {minimum_geometric_clearance} is below "
                f"{self.cfg.visibility_margin_pixels} pixels"
            )
        if minimum_clearance < self.cfg.visibility_margin_pixels:
            raise RuntimeError(
                f"selected phase-0 rendered clearance {minimum_clearance} is below "
                f"{self.cfg.visibility_margin_pixels} pixels"
            )
        self.diagnostics.update(
            home_settled_valid_per_bin=valid_per_bin.tolist(),
            home_selected_per_bin=torch.bincount(candidate_bins[selected.to(self.device)], minlength=len(quotas))
            .cpu()
            .tolist(),
            home_selected_min_geometric_clearance_pixels=minimum_geometric_clearance,
            home_selected_min_render_clearance_pixels=minimum_clearance,
            home_selected_min_render_pixel_count=int(selected_pixel_count.amin()),
            home_selected_min_render_coverage_ratio=float(selected_coverage_ratio.amin()),
            home_selected_world_xy_bounds=torch.cat((selected_xy.amin(0), selected_xy.amax(0))).cpu().tolist(),
            home_selected_policy_image_region_uv=torch.cat((selected_centers.amin(0), selected_centers.amax(0)))
            .cpu()
            .tolist(),
        )
        return rows

    def validate_generated_states(self, states: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Restore every phase-0 row and audit both independent and connected banks."""
        home_count, trajectory_count = audit_decoupled_states(states)
        phase0 = torch.arange(home_count, device=self.device)
        later_difficulty = states["difficulty"][BANK_ROWS:].reshape(BANK_ROWS, len(PHASE_NAMES) - 1)
        if bool((torch.diff(later_difficulty, dim=1) < -self.cfg.monotonic_tolerance).any()):
            raise RuntimeError("phase-1..5 trajectory difficulty must be monotonic within every source group")
        valid_count = 0
        minimum_geometric_clearance = math.inf
        minimum_clearance = math.inf
        maximum_puck_speed = 0.0
        maximum_joint_speed = 0.0
        maximum_orientation_drift = 0.0
        minimum_pixel_count = math.inf
        minimum_coverage_ratio = math.inf
        for start in range(0, home_count, self.num_envs):
            selected = phase0[start : start + self.num_envs]
            count = len(selected)
            padded = torch.cat((selected, selected[-1:].repeat(self.num_envs - count)))
            joint_position = states["joint_position"][padded]
            joint_velocity = states["joint_velocity"][padded]
            joint_target = states["joint_target"][padded]
            self.robot.write_joint_position_to_sim_index(position=joint_position)
            self.robot.write_joint_velocity_to_sim_index(velocity=joint_velocity)
            self.robot.set_joint_position_target_index(target=joint_target)
            pose = states["puck_pose"][padded].clone()
            pose[:, :3] += self.env.scene.env_origins
            self.puck.write_root_pose_to_sim_index(root_pose=pose)
            self.puck.write_root_velocity_to_sim_index(root_velocity=states["puck_velocity"][padded])
            self.env.scene.write_data_to_sim()
            self.env.sim.forward()
            self.env.scene.update(self.env.physics_dt)
            self._simulate(self.control_step_ratio, joint_target)
            start_xy = _tensor(self.puck.data.root_pos_w)[:, :2] - self.env.scene.env_origins[:, :2]
            measurement = self._measurement(start_xy)
            bounds, _, geometric = self._camera_geometry(_tensor(self.puck.data.root_pos_w))
            rendered, metrics = self._render_visibility(bounds)
            coherent = torch.linalg.vector_norm(_tensor(self.robot.data.joint_pos) - joint_target, dim=-1) <= (
                self.cfg.canonical_joint_position_drift_max
            )
            restored_quaternion = torch.nn.functional.normalize(_tensor(self.puck.data.root_quat_w), dim=-1)
            stored_quaternion = torch.nn.functional.normalize(states["puck_pose"][padded, 3:7], dim=-1)
            quaternion_dot = (restored_quaternion * stored_quaternion).sum(-1).abs().clamp(max=1.0)
            orientation_drift = 2.0 * torch.acos(quaternion_dot)
            orientation_coherent = orientation_drift <= self.cfg.canonical_puck_orientation_drift_max
            joint_speed = torch.linalg.vector_norm(_tensor(self.robot.data.joint_vel), dim=-1)
            low_speed = (measurement["speed"] <= self.cfg.canonical_puck_linear_speed_max) & (
                joint_speed <= self.cfg.canonical_joint_speed_max
            )
            passed = (
                measurement["safe"]
                & ~measurement["contact"]
                & coherent
                & orientation_coherent
                & low_speed
                & geometric
                & rendered
            )
            if not bool(passed[:count].all()):
                failed = torch.where(~passed[:count])[0].tolist()
                raise RuntimeError(f"pre-save phase-0 restore validation failed for batch-local rows {failed}")
            valid_count += count
            minimum_geometric_clearance = min(
                minimum_geometric_clearance, float(policy_crop_clearance(bounds)[:count].amin())
            )
            minimum_clearance = min(minimum_clearance, float(metrics["clearance"][:count].amin()))
            maximum_puck_speed = max(maximum_puck_speed, float(measurement["speed"][:count].max()))
            maximum_joint_speed = max(maximum_joint_speed, float(joint_speed[:count].max()))
            maximum_orientation_drift = max(maximum_orientation_drift, float(orientation_drift[:count].max()))
            minimum_pixel_count = min(minimum_pixel_count, int(metrics["pixel_count"][:count].min()))
            minimum_coverage_ratio = min(minimum_coverage_ratio, float(metrics["coverage_ratio"][:count].min()))
        if minimum_geometric_clearance < self.cfg.visibility_margin_pixels:
            raise RuntimeError(
                f"pre-save phase-0 minimum projected clearance {minimum_geometric_clearance} is below "
                f"{self.cfg.visibility_margin_pixels} pixels"
            )
        if minimum_clearance < self.cfg.visibility_margin_pixels:
            raise RuntimeError(
                f"pre-save phase-0 minimum rendered clearance {minimum_clearance} is below "
                f"{self.cfg.visibility_margin_pixels} pixels"
            )
        return {
            "independent_phase0_sources": home_count,
            "connected_phase1_5_sources": trajectory_count,
            "phase0_rows_restored": valid_count,
            "phase0_geometric_min_clearance_pixels": minimum_geometric_clearance,
            "phase0_render_min_clearance_pixels": minimum_clearance,
            "phase0_restore_max_puck_speed_m_s": maximum_puck_speed,
            "phase0_restore_max_joint_speed_rad_s": maximum_joint_speed,
            "phase0_restore_max_orientation_drift_rad": maximum_orientation_drift,
            "phase0_render_min_pixel_count": minimum_pixel_count,
            "phase0_render_min_coverage_ratio": minimum_coverage_ratio,
            "later_phase_groups_validated": trajectory_count,
            "passed": True,
        }

    def smoke_validate(self) -> dict[str, Any]:
        """Exercise independent-home and connected-later paths without creating an artifact."""
        candidates, candidate_bins, quotas = self._candidate_census()
        home_rows = self._generate_home_bank(candidates, candidate_bins, quotas)
        trajectory_count = 0
        for attempt, start in enumerate(range(0, len(candidates), self.num_envs)):
            batch = candidates[start : start + self.num_envs]
            count = len(batch)
            active = torch.arange(self.num_envs, device=self.device) < count
            if count < self.num_envs:
                batch = torch.cat((batch, batch[-1:].repeat(self.num_envs - count, 1)))
            source_ids = torch.arange(start, start + self.num_envs, device=self.device, dtype=torch.long)
            trajectory_count += len(self._attempt(attempt, batch, source_ids, active))
            if trajectory_count:
                break
        if trajectory_count == 0:
            raise RuntimeError("smoke test did not produce a connected phase-1..5 trajectory")
        if len(home_rows["phase"]) != self.cfg.rows_per_phase:
            raise RuntimeError("smoke test did not produce the requested independent home rows")
        return {
            "independent_home_rows": len(home_rows["phase"]),
            "connected_later_trajectories": trajectory_count,
            "home_selected_per_bin": self.diagnostics["home_selected_per_bin"],
            "home_selected_min_geometric_clearance_pixels": self.diagnostics[
                "home_selected_min_geometric_clearance_pixels"
            ],
            "home_selected_min_render_clearance_pixels": self.diagnostics["home_selected_min_render_clearance_pixels"],
        }

    def generate(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        candidates, candidate_bins, quotas = self._candidate_census()
        home_rows = self._generate_home_bank(candidates, candidate_bins, quotas)
        successful: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
        bin_by_source: dict[int, int] = {}
        for attempt, start in enumerate(range(0, len(candidates), self.num_envs)):
            batch = candidates[start : start + self.num_envs]
            count = len(batch)
            active = torch.arange(self.num_envs, device=self.device) < count
            if count < self.num_envs:
                batch = torch.cat((batch, batch[-1:].repeat(self.num_envs - count, 1)))
            source_ids = torch.arange(start, start + self.num_envs, device=self.device, dtype=torch.long)
            trajectories = self._attempt(attempt, batch, source_ids, active)
            for trajectory in trajectories:
                source_id = int(trajectory[0]["source_id"])
                successful[source_id] = trajectory
                bin_by_source[source_id] = int(candidate_bins[source_id])
            print(
                f"[GENERATOR] trajectory_census={min(start + count, len(candidates))}/{len(candidates)} "
                f"successful={len(successful)} diagnostics={self.diagnostics}",
                flush=True,
            )
        success_ids = torch.tensor(sorted(successful), dtype=torch.long)
        if len(success_ids) < self.cfg.rows_per_phase:
            raise RuntimeError(
                f"trajectory bank produced {len(success_ids)} connected successes; required {self.cfg.rows_per_phase}"
            )
        success_bins = torch.tensor([bin_by_source[int(value)] for value in success_ids], dtype=torch.long)
        random = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 2)
        required: list[int] = []
        for bin_id in torch.unique(success_bins, sorted=True).tolist():
            required.append(int(success_ids[torch.where(success_bins == bin_id)[0][0]]))
        remaining = success_ids[~torch.isin(success_ids, torch.tensor(required, dtype=torch.long))]
        shuffled = remaining[torch.randperm(len(remaining), generator=random)]
        selected_trajectory_ids = torch.tensor(required + shuffled.tolist(), dtype=torch.long)[
            : self.cfg.rows_per_phase
        ]
        later_rows: dict[str, list[torch.Tensor]] = {name: [] for name in STATE_SHAPES}
        trajectory_source_offset = len(candidates)
        for source_id in selected_trajectory_ids.tolist():
            trajectory = successful[source_id]
            for phase in range(1, len(PHASE_NAMES)):
                for name, value in trajectory[phase].items():
                    if name == "source_id":
                        value = value.new_tensor(source_id + trajectory_source_offset)
                    later_rows[name].append(value)
        later = {name: torch.stack(values) for name, values in later_rows.items()}
        states = {name: torch.cat((home_rows[name], later[name])) for name in STATE_SHAPES}
        audit_decoupled_states(states)
        selected_bins = torch.tensor([bin_by_source[int(value)] for value in selected_trajectory_ids])
        selected_starts = candidates[selected_trajectory_ids.to(self.device)]
        self.diagnostics.update(
            trajectory_successes=len(success_ids),
            trajectory_successful_per_bin=torch.bincount(success_bins, minlength=len(quotas)).tolist(),
            trajectory_selected_per_bin=torch.bincount(selected_bins, minlength=len(quotas)).tolist(),
            trajectory_selected_start_xy_bounds=torch.cat((selected_starts.amin(0), selected_starts.amax(0)))
            .cpu()
            .tolist(),
            selected_trajectory_sources=len(selected_trajectory_ids),
        )
        self.diagnostics["restore_validation"] = self.validate_generated_states(states)
        return states, self.diagnostics


def generate_main(argv: list[str] | None = None) -> int:
    """Generate and save decoupled phase-0 and connected phase-1..5 reset banks."""
    from isaaclab.app import launch_simulation
    from isaaclab.envs import ManagerBasedRLEnv

    args = _parse_args(_build_parser(launcher=True), argv)
    selected_presets = [value for value in args.presets.split(",") if value]
    if "newton_mjwarp" not in selected_presets:
        raise ValueError("reset generation requires the newton_mjwarp physics preset")
    if "newton_renderer" not in selected_presets:
        selected_presets.append("newton_renderer")
    args.presets = ",".join(selected_presets)
    args.enable_cameras = True
    cfg = _cfg_from_args(args)
    env_cfg = _generator_env_cfg(cfg.batch_size, args.device, args.presets)
    env_cfg.seed = cfg.seed
    with launch_simulation(env_cfg, args):
        env = ManagerBasedRLEnv(env_cfg)
        try:
            generator = _Generator(env, cfg)
            if args.smoke_test:
                diagnostics = generator.smoke_validate()
                print(f"[INFO] Smoke validation passed: {diagnostics}")
                return 0
            states, diagnostics = generator.generate()
        finally:
            env.close()
    metadata = asdict(cfg)
    metadata.pop("output")
    artifact = save_reset_dataset(
        cfg.output,
        states,
        generator=metadata,
        validation={
            "physics_and_renderer": args.presets,
            "row_layout": {
                "rows_0_127": "128 independent phase-0 home sources",
                "rows_128_767": "128 contiguous connected phase-1..5 trajectory-source groups",
            },
            "phase0_semantics": "independent_measured_visibility_validated_variable_home_start",
            "phase0_validation": "settle_then_check_task_geometry_rendered_silhouette_and_path_ik",
            "phase0_connected_to_later_phases": False,
            "connected_trajectory_phases": list(PHASE_NAMES[1:]),
            "camera": {
                "prim_path": "{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole",
                "model": "PinholeCameraCfg",
                "focal_length": CAMERA_FOCAL_LENGTH,
                "horizontal_aperture": CAMERA_HORIZONTAL_APERTURE,
                "overscan_size": list(CAMERA_IMAGE_SIZE),
                "policy_crop_size": list(POLICY_IMAGE_SIZE),
                "policy_crop_offset": list(POLICY_CROP_OFFSET),
                "update_period_s": 1.0 / 30.0,
                "semantic_label": {"class": "puck"},
                "housing_hidden": False,
                "full_puck_projection": "exact_off_axis_sphere_tangent_bounds",
                "minimum_rendered_pixels": cfg.visibility_min_pixels,
                "minimum_rendered_coverage_ratio": cfg.visibility_min_coverage_ratio,
                "images_serialized": False,
            },
            "stable_success_predicate": True,
            "diagnostics": diagnostics,
        },
    )
    print(f"[INFO] Wrote {artifact['row_count']} rows to {cfg.output.resolve()}.")
    print(f"[INFO] Content SHA-256: {artifact['content_sha256']}")
    return 0


def _build_view_parser(*, launcher: bool) -> argparse.ArgumentParser:
    """Build the reset viewer parser without importing launcher dependencies in kitless tests."""
    parser = argparse.ArgumentParser(description="View SO-101 planar-pushing reset states in dataset order.")
    parser.add_argument("--dataset", type=Path, default=PLANAR_PUSHING_RESET_DATASET)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--dwell-steps", type=int, default=30)
    parser.add_argument("--max-states", type=int, default=0, help="Stop after this many states; zero visits all rows")
    parser.add_argument("--presets", default="newton_mjwarp", help="Comma-separated presets; presets=a,b also works")
    if launcher:
        from isaaclab.app import add_launcher_args

        add_launcher_args(parser)
    else:
        parser.add_argument("--device", default="cuda:0")
    return parser


def _validate_view_args(args: argparse.Namespace, row_count: int) -> int:
    """Validate bounded viewer controls and return the number of states to visit."""
    if args.num_envs <= 0:
        raise ValueError("num_envs must be positive")
    if args.dwell_steps <= 0:
        raise ValueError("dwell_steps must be positive")
    if args.max_states < 0:
        raise ValueError("max_states must be nonnegative")
    return min(args.max_states or row_count, row_count)


def _viewer_env_cfg(args: argparse.Namespace):
    """Build a small Newton environment whose sole reset term walks the selected artifact."""
    from isaaclab_tasks.utils.hydra import resolve_presets

    from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import SO101PlanarPushingEnvCfg
    from isaaclab_planar_pushing.tasks.planar_pushing.reset.curriculum import ALL_PHASES

    env_cfg = resolve_presets(SO101PlanarPushingEnvCfg(), args.presets.split(","))
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.events.reset_from_dataset.params.update(
        dataset_path=str(args.dataset.expanduser().resolve()),
        phase_weights=ALL_PHASES,
        sequential=True,
    )
    # A viewed state must dwell until the viewer advances it; task success or safety
    # predicates must not trigger an implicit reset and skip rows.
    for manager_cfg in (env_cfg.terminations, env_cfg.rewards):
        for name in vars(manager_cfg):
            setattr(manager_cfg, name, None)
    return env_cfg


def view_main(argv: list[str] | None = None) -> int:
    """Visualize reset rows in deterministic order without modifying the artifact."""
    from isaaclab.app import launch_simulation
    from isaaclab.envs import ManagerBasedRLEnv

    args = _parse_args(_build_view_parser(launcher=True), argv)
    artifact = load_reset_dataset(args.dataset)
    state_count = _validate_view_args(args, artifact["row_count"])
    args.num_envs = math.gcd(args.num_envs, state_count)
    env_cfg = _viewer_env_cfg(args)

    with launch_simulation(env_cfg, args):
        env = ManagerBasedRLEnv(env_cfg)
        try:
            env.reset()
            visited = 0
            while visited < state_count:
                rows = env._so101_reset_row.tolist()
                print(f"[VIEWER] dataset rows {rows}", flush=True)
                actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
                for _ in range(args.dwell_steps):
                    env.step(actions)
                visited += env.num_envs
                if visited < state_count:
                    env.reset()
        finally:
            env.close()
    return 0
