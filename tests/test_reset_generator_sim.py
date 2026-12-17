# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Newton camera/reset-generator smoke test."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(os.environ.get("SO101_RUN_SIM_TESTS") != "1", reason="set SO101_RUN_SIM_TESTS=1")
def test_generator_smoke_validates_decoupled_home_and_connected_later_path(tmp_path: Path):
    output = tmp_path / "must-not-be-written.pt"
    result = subprocess.run(
        [
            "uv",
            "run",
            "generate-planar-pushing-resets",
            "--output",
            str(output),
            "--smoke-test",
            "--rows-per-phase",
            "1",
            "--batch-size",
            "4",
            "--image-bins",
            "1",
            "1",
            "--candidates-per-bin",
            "16",
            "--max-attempts",
            "4",
            "presets=newton_mjwarp,newton_renderer",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Smoke validation passed" in result.stdout
    assert "'independent_home_rows': 1" in result.stdout
    assert "'connected_later_trajectories':" in result.stdout
    assert "'home_selected_min_render_clearance_pixels':" in result.stdout
    assert not output.exists()
