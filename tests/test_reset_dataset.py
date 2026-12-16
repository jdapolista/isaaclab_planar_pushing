# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Portable planar-pushing reset-artifact schema tests."""

import hashlib

import pytest
import torch

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing.mdp.events import phase_balanced_row_weights
from isaaclab_planar_pushing.tasks.planar_pushing.reset import dataset as reset_dataset
from isaaclab_planar_pushing.tasks.planar_pushing.reset.curriculum import ALL_PHASES, HOME_START
from isaaclab_planar_pushing.tasks.planar_pushing.reset.dataset import (
    BANK_ROWS,
    FORMAT,
    PHASE_NAMES,
    SCHEMA_VERSION,
    STATE_SHAPES,
    load_reset_dataset,
    save_reset_dataset,
)


def _states() -> dict[str, torch.Tensor]:
    rows = BANK_ROWS * len(PHASE_NAMES)
    puck_pose = torch.zeros((rows, 7), dtype=torch.float64)
    puck_pose[:, :3] = torch.arange(rows, dtype=torch.float64)[:, None]
    puck_pose[:, 6] = 1.0
    values = torch.arange(rows * 6, dtype=torch.float64).reshape(rows, 6)
    phase = torch.cat((torch.zeros(BANK_ROWS, dtype=torch.int32), torch.arange(1, 6).repeat(BANK_ROWS).int()))
    source_id = torch.cat(
        (torch.arange(BANK_ROWS, dtype=torch.int32), torch.arange(BANK_ROWS, 2 * BANK_ROWS).repeat_interleave(5))
    )
    return {
        "joint_position": values,
        "joint_velocity": values + 0.1,
        "joint_target": values + 0.2,
        "puck_pose": puck_pose,
        "puck_velocity": values + 0.3,
        "phase": phase,
        "difficulty": torch.linspace(0.0, 1.0, rows, dtype=torch.float64),
        "source_id": source_id,
    }


def test_reset_dataset_round_trip_canonicalizes_and_preserves_metadata(tmp_path):
    path = tmp_path / "resets.pt"
    generator = {"seed": 42, "kind": "pushing"}
    validation = {"physics": "newton"}

    written = save_reset_dataset(path, _states(), generator=generator, validation=validation)
    loaded = load_reset_dataset(path)

    assert written["format"] == FORMAT
    assert written["schema_version"] == SCHEMA_VERSION
    assert loaded["row_count"] == 768
    assert loaded["phase_names"] == PHASE_NAMES
    assert loaded["generator"] == generator
    assert loaded["validation"] == validation
    assert loaded["content_sha256"] == written["content_sha256"]
    assert len(loaded["content_sha256"]) == 64
    assert set(loaded["states"]) == set(STATE_SHAPES)
    for name, value in loaded["states"].items():
        assert value.dtype == (torch.int64 if name in ("phase", "source_id") else torch.float32)


def test_schema_v2_save_rejects_bad_decoupled_layout_or_duplicate_source_provenance(tmp_path):
    states = _states()
    states["phase"][BANK_ROWS + 1] = 0
    with pytest.raises(ValueError, match="phase order 1 through 5"):
        save_reset_dataset(tmp_path / "bad-phase.pt", states, generator={}, validation={})

    states = _states()
    states["source_id"][1] = states["source_id"][0]
    with pytest.raises(ValueError, match="phase-0 rows.*unique source IDs"):
        save_reset_dataset(tmp_path / "duplicate-id.pt", states, generator={}, validation={})


def test_legacy_v1_migration_marks_provenance_unknown_without_synthetic_ids(tmp_path):
    path = tmp_path / "legacy.pt"
    rows = 6
    states = {name: value[:rows].clone() for name, value in _states().items() if name != "source_id"}
    states["phase"] = torch.arange(rows, dtype=torch.int32)
    canonical = {
        name: value.to(torch.int64 if name == "phase" else torch.float32).contiguous() for name, value in states.items()
    }
    artifact = {
        "format": FORMAT,
        "schema_version": 1,
        "phase_names": PHASE_NAMES,
        "states": canonical,
        "generator": {},
        "validation": {},
        "content_sha256": reset_dataset._content_digest(canonical, {k: STATE_SHAPES[k] for k in canonical}),
        "row_count": 6,
    }
    torch.save(artifact, path)

    loaded = load_reset_dataset(path)

    assert loaded["source_schema_version"] == 1
    assert loaded["provenance"] == {
        "known": False,
        "layout": "legacy_unknown",
        "start_semantics": "legacy_unknown",
        "phase0_connected_to_later": None,
        "later_phases_connected": None,
    }
    assert loaded["states"]["source_id"].tolist() == [-1] * 6


def test_reset_dataset_rejects_non_unit_puck_quaternion(tmp_path):
    states = _states()
    states["puck_pose"][0, 6] = 0.5
    with pytest.raises(ValueError, match="normalized"):
        save_reset_dataset(tmp_path / "bad.pt", states, generator={}, validation={})


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        (lambda states: states.pop("puck_velocity"), "fields do not match"),
        (lambda states: states.update(extra=torch.zeros(768)), "fields do not match"),
        (lambda states: states.update(phase=torch.zeros(768)), "integer dtype"),
        (lambda states: states.update(joint_target=torch.zeros((768, 6), dtype=torch.long)), "floating-point dtype"),
        (lambda states: states.update(puck_pose=None), "must be a tensor"),
        (lambda states: states.update(joint_velocity=torch.zeros((768, 5))), "must have shape"),
        (lambda states: states["difficulty"].fill_(1.1), "lie in"),
        (lambda states: states["phase"].fill_(len(PHASE_NAMES)), "outside"),
        (lambda states: states["puck_velocity"].fill_(torch.inf), "non-finite"),
    ),
)
def test_reset_dataset_rejects_schema_errors(tmp_path, mutate, message):
    states = _states()
    mutate(states)
    with pytest.raises(ValueError, match=message):
        save_reset_dataset(tmp_path / "bad.pt", states, generator={}, validation={})


def test_reset_dataset_rejects_noncanonical_dtype_in_artifact(tmp_path):
    path = tmp_path / "resets.pt"
    artifact = save_reset_dataset(path, _states(), generator={}, validation={})
    artifact["states"]["joint_position"] = artifact["states"]["joint_position"].to(torch.float64)
    torch.save(artifact, path)

    with pytest.raises(ValueError, match="torch.float32"):
        load_reset_dataset(path)


def test_reset_dataset_rejects_content_digest_mismatch(tmp_path):
    path = tmp_path / "resets.pt"
    artifact = save_reset_dataset(path, _states(), generator={}, validation={})
    artifact["states"]["joint_position"][0, 0] += 1.0
    torch.save(artifact, path)

    with pytest.raises(ValueError, match="content digest"):
        load_reset_dataset(path)


def test_reset_dataset_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "resets.pt"
    path.write_bytes(b"previous artifact")

    def fail_save(*_args, **_kwargs):
        raise RuntimeError("save failed")

    monkeypatch.setattr(reset_dataset.torch, "save", fail_save)
    with pytest.raises(RuntimeError, match="save failed"):
        save_reset_dataset(path, _states(), generator={}, validation={})

    assert path.read_bytes() == b"previous artifact"
    assert list(tmp_path.glob(".resets.pt.*")) == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("states", None, "must be a mapping"),
        ("generator", [], "metadata must be a dictionary"),
        ("row_count", True, "row_count"),
    ),
)
def test_reset_dataset_rejects_malformed_artifacts(tmp_path, field, value, message):
    path = tmp_path / "resets.pt"
    artifact = save_reset_dataset(path, _states(), generator={}, validation={})
    artifact[field] = value
    torch.save(artifact, path)

    with pytest.raises(ValueError, match=message):
        load_reset_dataset(path)


def test_missing_dataset_hint_is_pushing_specific(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate-planar-pushing-resets"):
        load_reset_dataset(tmp_path / "missing.pt")


def test_six_phase_weights_have_row_count_independent_mass():
    phase = torch.tensor([0, 0, 0, 1, 1, 2, 3, 4, 5])
    phase_weights = (1.0, 3.0, 2.0, 4.0, 5.0, 6.0)

    row_weights = phase_balanced_row_weights(phase, phase_weights)

    for phase_id, expected_mass in enumerate(phase_weights):
        assert row_weights[phase == phase_id].sum().item() == pytest.approx(expected_mass)


def test_phase_weights_allow_zero_weight_for_missing_phase():
    phase = torch.tensor([0, 0, 1, 2, 3, 4])
    row_weights = phase_balanced_row_weights(phase, (1.0, 1.0, 1.0, 1.0, 1.0, 0.0))
    assert row_weights.sum().item() == pytest.approx(5.0)


def test_phase_weights_reject_wrong_count_and_positive_missing_phase():
    phase = torch.tensor([0, 1, 2, 3, 4])
    with pytest.raises(ValueError, match="no dataset rows"):
        phase_balanced_row_weights(phase, ALL_PHASES)
    with pytest.raises(ValueError, match="exactly 6 values"):
        phase_balanced_row_weights(phase, (1.0,) * 5)


def test_curriculum_weights_match_six_phase_table():
    assert len(HOME_START) == len(PHASE_NAMES) == 6
    assert len(ALL_PHASES) == len(PHASE_NAMES)
    assert HOME_START == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_bundled_v2_dataset_has_validated_decoupled_provenance():
    artifact = load_reset_dataset(PLANAR_PUSHING_RESET_DATASET)
    states = artifact["states"]

    assert hashlib.sha256(PLANAR_PUSHING_RESET_DATASET.read_bytes()).hexdigest() == (
        "9e39594f3080e692bde647c2bbd0a19cc9c37b20aa52049b6eb7487f308b6775"
    )
    assert artifact["schema_version"] == SCHEMA_VERSION
    assert artifact["provenance"] == {
        "known": True,
        "layout": "phase0_bank_then_phase1_5_groups",
        "start_semantics": "independent_measured_variable_home",
        "phase0_connected_to_later": False,
        "later_phases_connected": True,
    }
    assert artifact["row_count"] == 768
    assert torch.bincount(states["phase"], minlength=6).tolist() == [128] * 6
    assert len(torch.unique(states["puck_pose"][:128, :2], dim=0)) == 128
    assert len(torch.unique(states["source_id"][:128])) == 128
    later_ids = states["source_id"][128:].reshape(128, 5)
    assert bool((later_ids == later_ids[:, :1]).all())
    assert len(torch.unique(later_ids[:, 0])) == 128
    assert not bool(torch.isin(states["source_id"][:128], later_ids[:, 0]).any())
    assert not any(token in name.lower() for name in states for token in ("image", "rgb", "segment", "depth"))
    diagnostics = artifact["validation"]["diagnostics"]
    assert diagnostics["home_selected_per_bin"] == [8] * 16
    assert diagnostics["home_selected_min_geometric_clearance_pixels"] >= 8
    assert diagnostics["home_selected_min_render_clearance_pixels"] >= 8
    assert diagnostics["trajectory_successes"] >= 128
    assert diagnostics["restore_validation"]["phase0_rows_restored"] == 128
    assert diagnostics["restore_validation"]["phase0_geometric_min_clearance_pixels"] >= 8
    assert diagnostics["restore_validation"]["phase0_render_min_clearance_pixels"] >= 8
    assert diagnostics["restore_validation"]["phase0_render_min_coverage_ratio"] >= 0.65
    assert diagnostics["restore_validation"]["passed"] is True
    assert artifact["validation"]["camera"]["housing_hidden"] is False
    assert artifact["validation"]["camera"]["images_serialized"] is False
