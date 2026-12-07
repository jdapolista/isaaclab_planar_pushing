# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Reset-phase sampling weights over the physically generated pushing horizon."""

from __future__ import annotations

# Phase order in the reset dataset:
#   0 home approach, 1 pre-contact, 2 contact, 3 early push, 4 late push, 5 near goal.
# Every phase is a physics-validated state reached by executing the task from the home pose.

CANONICAL_START = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
"""Evaluation and interactive play start every episode from the real robot's home approach."""

ALL_PHASES = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
"""Training samples every phase uniformly, independent of each phase's number of rows."""
