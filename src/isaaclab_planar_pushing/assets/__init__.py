# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

ISAACLAB_PLANAR_PUSHING_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""

ASSET_ROOT = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR
"""Backward-compatible alias for the project asset root."""

VIAL_USD = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR / "workshop" / "vial.usda"
RACK_USD = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR / "workshop" / "rack.usda"
DESK_USD = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR / "workshop" / "desk.usda"
RESET_DATASET = ISAACLAB_PLANAR_PUSHING_ASSETS_DIR / "reset_poses.pt"


def validate_assets() -> list[str]:
    """Return missing local asset dependencies without requiring a USD runtime."""
    return [str(path) for path in (VIAL_USD, RACK_USD, DESK_USD, RESET_DATASET) if not path.is_file()]
