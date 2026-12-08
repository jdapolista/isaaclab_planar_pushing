# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Portable planar-pushing reset-artifact schema tests."""

import hashlib

import pytest
import torch

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing.config.so101.env_cfg import (
    PLANAR_PUSHING_INITIAL_JOINT_POSITION,
    PUCK_INITIAL_POSITION,
)
from isaaclab_planar_pushing.tasks.planar_pushing.mdp.events import phase_balanced_row_weights
from isaaclab_planar_pushing.tasks.planar_pushing.reset import dataset as reset_dataset
from isaaclab_planar_pushing.tasks.planar_pushing.reset.curriculum import ALL_PHASES, CANONICAL_START
from isaaclab_planar_pushing.tasks.planar_pushing.reset.dataset import (
    FORMAT,
    PHASE_NAMES,
    SCHEMA_VERSION,
    STATE_SHAPES,
    load_reset_dataset,
    save_reset_dataset,
)


def _states(rows: int = 6) -> dict[str, torch.Tensor]:
    puck_pose = torch.zeros((rows, 7), dtype=torch.float64)
    puck_pose[:, :3] = torch.arange(rows, dtype=torch.float64)[:, None]
    puck_pose[:, 6] = 1.0
    values = torch.arange(rows * 6, dtype=torch.float64).reshape(rows, 6)
    return {
        "joint_position": values,
        "joint_velocity": values + 0.1,
        "joint_target": values + 0.2,
        "puck_pose": puck_pose,
        "puck_velocity": values + 0.3,
        "phase": torch.arange(rows, dtype=torch.int32) % len(PHASE_NAMES),
        "difficulty": torch.linspace(0.0, 1.0, rows, dtype=torch.float64),
    }


def test_reset_dataset_round_trip_canonicalizes_and_preserves_metadata(tmp_path):
    path = tmp_path / "resets.pt"
    generator = {"seed": 42, "kind": "pushing"}
    validation = {"physics": "newton"}

    written = save_reset_dataset(path, _states(), generator=generator, validation=validation)
    loaded = load_reset_dataset(path)

    assert written["format"] == FORMAT
    assert written["schema_version"] == SCHEMA_VERSION
    assert loaded["row_count"] == 6
    assert loaded["phase_names"] == PHASE_NAMES
    assert loaded["generator"] == generator
    assert loaded["validation"] == validation
    assert loaded["content_sha256"] == written["content_sha256"]
    assert len(loaded["content_sha256"]) == 64
    assert set(loaded["states"]) == set(STATE_SHAPES)
    for name, value in loaded["states"].items():
        assert value.dtype == (torch.int64 if name == "phase" else torch.float32)


def test_reset_dataset_rejects_non_unit_puck_quaternion(tmp_path):
    states = _states()
    states["puck_pose"][0, 6] = 0.5
    with pytest.raises(ValueError, match="normalized"):
        save_reset_dataset(tmp_path / "bad.pt", states, generator={}, validation={})


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        (lambda states: states.pop("puck_velocity"), "fields do not match"),
        (lambda states: states.update(extra=torch.zeros(6)), "fields do not match"),
        (lambda states: states.update(phase=torch.zeros(6)), "integer dtype"),
        (lambda states: states.update(joint_target=torch.zeros((6, 6), dtype=torch.long)), "floating-point dtype"),
        (lambda states: states.update(puck_pose=None), "must be a tensor"),
        (lambda states: states.update(joint_velocity=torch.zeros((6, 5))), "must have shape"),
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
    assert len(CANONICAL_START) == len(PHASE_NAMES) == 6
    assert len(ALL_PHASES) == len(PHASE_NAMES)
    assert CANONICAL_START == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_bundled_dataset_schema_hash_counts_and_phase_semantics():
    artifact = load_reset_dataset(PLANAR_PUSHING_RESET_DATASET)
    states = artifact["states"]
    phase = states["phase"]

    assert hashlib.sha256(PLANAR_PUSHING_RESET_DATASET.read_bytes()).hexdigest() == (
        "4d57749a2bdccfee1214c1ad026661fd763d1f116279b7479aebb8647728c7fb"
    )
    assert artifact["content_sha256"] == "031a4230e863514bfb2b7781466ce80ce2a470edba70d9089bb594f152966f43"
    assert artifact["row_count"] == 768
    assert torch.bincount(phase, minlength=6).tolist() == [128] * 6

    canonical = phase == 0
    expected_joint = torch.tensor(PLANAR_PUSHING_INITIAL_JOINT_POSITION, dtype=torch.float32)
    expected_puck = torch.tensor((*PUCK_INITIAL_POSITION, 0.0, 0.0, 0.0, 1.0), dtype=torch.float32)
    torch.testing.assert_close(states["joint_position"][canonical], expected_joint.expand(128, -1))
    torch.testing.assert_close(states["joint_target"][canonical], expected_joint.expand(128, -1))
    torch.testing.assert_close(states["joint_velocity"][canonical], torch.zeros(128, 6))
    torch.testing.assert_close(states["puck_pose"][canonical], expected_puck.expand(128, -1))
    torch.testing.assert_close(states["puck_velocity"][canonical], torch.zeros(128, 6))

    varied = phase > 0
    assert torch.unique(states["joint_position"][varied], dim=0).shape[0] > 1
    assert torch.unique(states["puck_pose"][varied, :2], dim=0).shape[0] > 1
    for phase_id in range(1, 6):
        rows = phase == phase_id
        assert torch.unique(states["joint_position"][rows], dim=0).shape[0] == 128
        assert states["puck_pose"][rows, 0].max() > states["puck_pose"][rows, 0].min()
        assert states["puck_pose"][rows, 1].max() > states["puck_pose"][rows, 1].min()
