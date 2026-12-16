# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Portable format for physics-validated planar-pushing reset states."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

FORMAT = "so101-planar-pushing-reset-dataset"
SCHEMA_VERSION = 2
BANK_ROWS = 128
PHASE_NAMES = (
    "home_approach",
    "pre_contact",
    "contact",
    "early_push",
    "late_push",
    "near_goal",
)
STATE_SHAPES = {
    "joint_position": (6,),
    "joint_velocity": (6,),
    "joint_target": (6,),
    "puck_pose": (7,),
    "puck_velocity": (6,),
    "phase": (),
    "difficulty": (),
    "source_id": (),
}
_FLOAT_FIELDS = (
    "joint_position",
    "joint_velocity",
    "joint_target",
    "puck_pose",
    "puck_velocity",
    "difficulty",
)
_INTEGER_FIELDS = ("phase", "source_id")
_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def _validate_state_fields(states: Mapping[str, Any], *, canonical_dtypes: bool = False) -> None:
    if set(states) != set(STATE_SHAPES):
        missing = sorted(set(STATE_SHAPES) - set(states), key=repr)
        extra = sorted(set(states) - set(STATE_SHAPES), key=repr)
        raise ValueError(f"Reset state fields do not match the schema (missing={missing}, extra={extra}).")
    for name, value in states.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Reset field {name!r} must be a tensor.")
    for name in _FLOAT_FIELDS:
        if canonical_dtypes:
            if states[name].dtype != torch.float32:
                raise ValueError(f"Reset field {name!r} must have dtype torch.float32.")
        elif not states[name].is_floating_point():
            raise ValueError(f"Reset field {name!r} must have a floating-point dtype.")
    for name in _INTEGER_FIELDS:
        if canonical_dtypes:
            if states[name].dtype != torch.int64:
                raise ValueError(f"Reset field {name!r} must have dtype torch.int64.")
        elif states[name].dtype not in _INTEGER_DTYPES:
            raise ValueError(f"Reset field {name!r} must have an integer dtype.")


def _canonical_states(states: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Return detached CPU tensors with stable storage dtypes."""
    if not isinstance(states, Mapping):
        raise ValueError("Reset states must be a mapping.")
    _validate_state_fields(states)
    return {
        name: states[name].detach().cpu().to(torch.int64 if name in _INTEGER_FIELDS else torch.float32).contiguous()
        for name in STATE_SHAPES
    }


def validate_reset_states(states: Mapping[str, Any], *, allow_unknown_provenance: bool = False) -> int:
    """Validate normalized reset tensors and return their common row count."""
    if not isinstance(states, Mapping):
        raise ValueError("Reset states must be a mapping.")
    _validate_state_fields(states, canonical_dtypes=True)
    row_count = int(states["phase"].shape[0]) if states["phase"].ndim == 1 else 0
    if row_count == 0:
        raise ValueError("Reset dataset must contain at least one row.")
    for name, trailing_shape in STATE_SHAPES.items():
        expected = (row_count, *trailing_shape)
        if tuple(states[name].shape) != expected:
            raise ValueError(f"Reset field {name!r} must have shape {expected}, got {tuple(states[name].shape)}.")
    for name in _FLOAT_FIELDS:
        if not bool(torch.isfinite(states[name]).all()):
            raise ValueError(f"Reset field {name!r} contains non-finite values.")
    if bool(((states["phase"] < 0) | (states["phase"] >= len(PHASE_NAMES))).any()):
        raise ValueError("Reset phase IDs are outside the declared phase table.")
    if bool(((states["difficulty"] < 0.0) | (states["difficulty"] > 1.0)).any()):
        raise ValueError("Reset difficulty must lie in [0, 1].")
    if allow_unknown_provenance:
        if not bool((states["source_id"] == -1).all()):
            raise ValueError("Unknown legacy rollout provenance must use source_id=-1 for every row.")
    elif bool((states["source_id"] < 0).any()):
        raise ValueError("Reset source IDs must be nonnegative.")
    quaternion_norm = torch.linalg.vector_norm(states["puck_pose"][:, 3:7], dim=-1)
    if not bool(torch.allclose(quaternion_norm, torch.ones_like(quaternion_norm), atol=2.0e-3, rtol=0.0)):
        raise ValueError("Reset puck quaternions must be normalized XYZW quaternions.")
    return row_count


def validate_decoupled_provenance(states: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    """Validate 128 independent phase-0 sources followed by 128 connected phase-1..5 groups."""
    expected_rows = BANK_ROWS * len(PHASE_NAMES)
    if len(states["phase"]) != expected_rows:
        raise ValueError(f"Schema-v2 decoupled layout requires exactly {expected_rows} rows.")
    if not torch.equal(states["phase"][:BANK_ROWS].cpu(), torch.zeros(BANK_ROWS, dtype=torch.int64)):
        raise ValueError("Schema-v2 rows 0..127 must be the independent phase-0 bank.")
    later_phase = states["phase"][BANK_ROWS:].reshape(BANK_ROWS, len(PHASE_NAMES) - 1)
    expected_later = torch.arange(1, len(PHASE_NAMES), dtype=torch.int64).repeat(BANK_ROWS, 1)
    if not torch.equal(later_phase.cpu(), expected_later):
        raise ValueError("Schema-v2 later-source groups must have contiguous phase order 1 through 5.")
    home_ids = states["source_id"][:BANK_ROWS]
    if len(torch.unique(home_ids)) != BANK_ROWS:
        raise ValueError("Schema-v2 phase-0 rows must have 128 unique source IDs.")
    later_ids = states["source_id"][BANK_ROWS:].reshape(BANK_ROWS, len(PHASE_NAMES) - 1)
    if not bool((later_ids == later_ids[:, :1]).all()):
        raise ValueError("Schema-v2 phase-1..5 groups must share one source_id per group.")
    trajectory_ids = later_ids[:, 0]
    if len(torch.unique(trajectory_ids)) != BANK_ROWS:
        raise ValueError("Schema-v2 phase-1..5 groups must have unique source IDs.")
    if bool(torch.isin(home_ids, trajectory_ids).any()):
        raise ValueError("Schema-v2 home and trajectory source IDs must be disjoint.")
    return BANK_ROWS, BANK_ROWS


def _content_digest(states: Mapping[str, torch.Tensor], fields: Mapping[str, tuple[int, ...]] = STATE_SHAPES) -> str:
    digest = hashlib.sha256()
    for name in fields:
        tensor = states[name]
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_reset_dataset(
    path: str | Path,
    states: Mapping[str, Any],
    *,
    generator: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Validate and atomically save one reset artifact."""
    if not isinstance(generator, dict) or not isinstance(validation, dict):
        raise ValueError("Reset artifact generator and validation metadata must be dictionaries.")
    canonical = _canonical_states(states)
    row_count = validate_reset_states(canonical)
    validate_decoupled_provenance(canonical)
    artifact = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "phase_names": PHASE_NAMES,
        "states": canonical,
        "generator": generator,
        "validation": validation,
        "content_sha256": _content_digest(canonical),
        "row_count": row_count,
        "provenance": {
            "known": True,
            "layout": "phase0_bank_then_phase1_5_groups",
            "start_semantics": "independent_measured_variable_home",
            "phase0_connected_to_later": False,
            "later_phases_connected": True,
        },
    }
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = output.stat().st_mode & 0o777 if output.exists() else 0o644
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as file:
            temporary = Path(file.name)
        torch.save(artifact, temporary)
        os.chmod(temporary, mode)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return artifact


def load_reset_dataset(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Load and validate one reset artifact."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"Reset dataset not found at {source}. Generate it with `uv run generate-planar-pushing-resets`."
        )
    artifact = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or artifact.get("format") != FORMAT:
        raise ValueError(f"{source} is not an {FORMAT!r} artifact.")
    source_schema_version = artifact.get("schema_version")
    if source_schema_version not in (1, SCHEMA_VERSION):
        raise ValueError(f"Unsupported reset schema {source_schema_version}; expected 1 (legacy) or {SCHEMA_VERSION}.")
    if tuple(artifact.get("phase_names", ())) != PHASE_NAMES:
        raise ValueError("Reset phase table does not match this task version.")
    for name in ("generator", "validation"):
        if not isinstance(artifact.get(name), dict):
            raise ValueError(f"Reset artifact {name!r} metadata must be a dictionary.")
    states = artifact.get("states")
    if not isinstance(states, Mapping):
        raise ValueError("Reset states must be a mapping.")
    if source_schema_version == 1:
        legacy_fields = {name: shape for name, shape in STATE_SHAPES.items() if name != "source_id"}
        if set(states) != set(legacy_fields):
            raise ValueError("Legacy reset state fields do not match schema v1.")
        expected_digest = _content_digest(states, legacy_fields)
        if artifact.get("content_sha256") != expected_digest:
            raise ValueError("Reset artifact content digest does not match its state tensors.")
        row_count = int(states["phase"].shape[0])
        migrated = dict(states)
        # Schema v1 did not serialize connectivity and may be phase-grouped; preserve that uncertainty explicitly.
        migrated["source_id"] = torch.full((row_count,), -1, dtype=torch.int64)
        states = migrated
        artifact["states"] = states
        artifact["source_schema_version"] = 1
        artifact["schema_version"] = SCHEMA_VERSION
        artifact["provenance"] = {
            "known": False,
            "layout": "legacy_unknown",
            "start_semantics": "legacy_unknown",
            "phase0_connected_to_later": None,
            "later_phases_connected": None,
        }
        artifact["content_sha256"] = _content_digest(states)
    else:
        provenance = artifact.get("provenance")
        expected_provenance = {
            "known": True,
            "layout": "phase0_bank_then_phase1_5_groups",
            "start_semantics": "independent_measured_variable_home",
            "phase0_connected_to_later": False,
            "later_phases_connected": True,
        }
        if provenance != expected_provenance:
            raise ValueError("Schema-v2 artifact must declare honest decoupled reset-bank provenance.")
    provenance_known = bool(artifact["provenance"]["known"])
    row_count = validate_reset_states(states, allow_unknown_provenance=not provenance_known)
    if provenance_known:
        validate_decoupled_provenance(states)
    stored_row_count = artifact.get("row_count")
    if not isinstance(stored_row_count, int) or isinstance(stored_row_count, bool) or stored_row_count != row_count:
        raise ValueError("Reset artifact row_count does not match its state tensors.")
    expected_digest = _content_digest(states)
    if artifact.get("content_sha256") != expected_digest:
        raise ValueError("Reset artifact content digest does not match its state tensors.")
    artifact["states"] = {name: tensor.to(device) for name, tensor in states.items()}
    return artifact
