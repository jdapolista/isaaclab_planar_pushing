# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for exact batched rollout accounting."""

import json
from types import SimpleNamespace

import pytest
import torch

from isaaclab_rl import rsl_rl

from isaaclab_planar_pushing.utils import evaluation
from isaaclab_planar_pushing.utils.evaluation import _install_episode_counter


class _TerminationManager:
    def __init__(self, count):
        self.terms = {
            name: torch.zeros(count, dtype=torch.bool)
            for name in ("success", "puck_out_of_bounds", "unstable_robot", "time_out")
        }

    def get_term(self, name):
        return self.terms[name]


class _TensorField:
    def __init__(self, tensor):
        self.torch = tensor


class _Scene(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


def puck_goal_success():
    """Named stand-in for the active termination function."""


class _FakeWrapper:
    """Two environments; environment zero autoresets and finishes twice before one finishes."""

    def __init__(self):
        self.num_envs = 2
        self.unwrapped = self
        self.clip_actions = 1.0
        self.step_dt = 0.1
        self.cfg = SimpleNamespace(
            scene=SimpleNamespace(robot=SimpleNamespace(init_state=SimpleNamespace(pos=(0, 0, 0)))),
            episode_length_s=30.0,
            is_finite_horizon=False,
            terminations=SimpleNamespace(
                success=SimpleNamespace(
                    func=puck_goal_success,
                    params={
                        "goal_position": (0.1, 0.0, 0.0355),
                        "tolerance": 0.015,
                        "max_speed": 0.05,
                        "stable_steps": 10,
                    },
                )
            ),
            observations=SimpleNamespace(
                policy=SimpleNamespace(
                    enable_corruption=False,
                    puck=SimpleNamespace(params={"goal": (0.1, 0.0), "sensor_cfg": object()}),
                )
            ),
            events=SimpleNamespace(reset=SimpleNamespace(params={"phase": 0, "asset_cfg": object()})),
            actions=SimpleNamespace(arm=SimpleNamespace(scale=0.1, joint_names=["one", "two"])),
        )
        self._so101_reset_row = torch.tensor([10, 11])
        self._so101_reset_phase = torch.tensor([0, 0])
        self._so101_reset_source_id = torch.tensor([20, 21])
        self._so101_reset_artifact_metadata = {
            "schema_version": 2,
            "source_schema_version": 2,
            "known": True,
            "layout": "phase0_bank_then_phase1_5_groups",
            "start_semantics": "independent_measured_variable_home",
            "phase0_connected_to_later": False,
            "later_phases_connected": True,
        }
        self._so101_reset_puck_pose = torch.tensor(
            [[0.11, 0.0, 0.045, 0.0, 0.0, 0.0, 1.0], [0.40, 0.0, 0.045, 0.0, 0.0, 0.0, 1.0]]
        )
        self.scene = _Scene(
            env_origins=torch.zeros((2, 3)),
            puck=SimpleNamespace(data=SimpleNamespace(root_pos_w=_TensorField(torch.zeros((2, 3))))),
            sensors={
                "puck_jaw_contact": SimpleNamespace(
                    data=SimpleNamespace(force_matrix_w=_TensorField(torch.zeros((2, 1, 2, 3))))
                )
            },
        )
        self.termination_manager = _TerminationManager(2)
        self.received_actions = []
        self.call = 0
        self._set_pre_step_state()

    def _set_pre_step_state(self):
        # Environment zero remains stably in-goal for ten steps, then original_step exposes its autoreset state.
        first_distance = 0.01 if self.call < 10 else 0.90
        second_distance = 0.30 if self.call == 0 else 0.20 if self.call == 1 else 0.10
        self.scene.puck.data.root_pos_w.torch[:, 0] = torch.tensor([first_distance, second_distance]) + 0.1
        forces = self.scene.sensors["puck_jaw_contact"].data.force_matrix_w.torch
        forces.zero_()
        if self.call == 0:
            forces[0, 0, 0] = torch.tensor([3.0, 0.0, 0.0])
            forces[0, 0, 1] = torch.tensor([0.0, 4.0, 0.0])
        if self.call >= 1:
            forces[1, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
            forces[1, 0, 1] = torch.tensor([2.0, 0.0, 0.0])

    def step(self, actions):
        self.received_actions.append(actions.detach().clone())
        done = torch.tensor([self.call in (9, 10), self.call == 11])
        flags = {}
        if self.call == 9:
            flags = {"success": [True, False], "unstable_robot": [True, False], "time_out": [True, False]}
        elif self.call == 11:
            flags = {
                "puck_out_of_bounds": [False, True],
                "unstable_robot": [False, True],
                "time_out": [False, True],
            }
        for name in self.termination_manager.terms:
            self.termination_manager.terms[name] = torch.tensor(flags.get(name, [False, False]))
        self.call += 1
        self._set_pre_step_state()
        return None, None, done, {}


class _ExhaustiveWrapper(_FakeWrapper):
    """Fresh wrapper class so exhaustive patching cannot alter the shared fake."""


def _actions(value):
    return torch.tensor([[value, 0.0], [value, 0.0]])


def _checkpoint_args(monkeypatch, tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(evaluation.sys, "argv", ["play", "--checkpoint", str(checkpoint)])
    return checkpoint


def test_install_episode_counter_uses_the_acceptance_contract(monkeypatch):
    monkeypatch.setattr(evaluation, "_install_episode_counter", lambda target: target)
    assert evaluation.install_episode_counter() == evaluation.EVALUATION_EPISODES
    assert evaluation.DEFAULT_EVALUATION_EPISODES == 100


def test_install_exhaustive_episode_counter_derives_phase0_count(monkeypatch):
    monkeypatch.setattr(evaluation, "_phase0_contract", lambda _path: (list(range(128)), list(range(128))))
    monkeypatch.setattr(
        evaluation,
        "_install_episode_counter",
        lambda target, *, exhaustive=False: (target, exhaustive),
    )
    assert evaluation.install_exhaustive_episode_counter() == (128, True)


def test_episode_counter_reports_first_episodes_from_pre_reset_trajectory(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    checkpoint = _checkpoint_args(monkeypatch, tmp_path)
    output = tmp_path / "evaluation.json"
    monkeypatch.setenv("SO101_EVALUATION_OUTPUT", str(output))
    _install_episode_counter(target=2)

    wrapper = _FakeWrapper()
    for _ in range(10):
        wrapper.step(_actions(2.0))
    wrapper.step(_actions(-3.0))  # environment zero's second completion is ignored
    with pytest.raises(SystemExit, match="0"):
        wrapper.step(_actions(-3.0))

    # Metric actions are clipped like RslRlVecEnvWrapper, without mutating inputs to original_step.
    assert wrapper.received_actions[0][0, 0] == 2.0
    assert wrapper.received_actions[-1][0, 0] == -3.0

    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("SO101_EVAL_RESULT="))
    result = json.loads(line.removeprefix("SO101_EVAL_RESULT="))
    assert result == {
        "episodes": 2,
        "successes": 1,
        "success_rate": 0.5,
        "goal_entry_rate": 0.5,
        "contact_acquisition_rate": 1.0,
        "puck_lost_rate": 0.5,
        "timeout_rate": 1.0,
        "unstable_robot_rate": 1.0,
        "other_termination_rate": 0.0,
        "mean_min_goal_distance_m": pytest.approx(0.055),
        "mean_time_to_first_contact_s": pytest.approx(0.05),
        "mean_time_to_success_s": pytest.approx(1.0),
        "mean_peak_jaw_contact_force_n": pytest.approx(4.0),
        "max_peak_jaw_contact_force_n": pytest.approx(5.0),
        "mean_action_rate_l2": pytest.approx(31 / 120),
        "primary_outcomes": {"success": 1, "puck_lost": 1, "unstable": 0, "timeout": 0, "other": 0},
    }

    saved = json.loads(output.read_text())
    assert saved["summary"] == result
    assert saved["argv"] == ["--checkpoint", str(checkpoint)]
    assert saved["checkpoint_path"] == str(checkpoint.resolve())
    assert len(saved["checkpoint_sha256"]) == 64
    assert saved["runtime"]["success_criterion"] == {
        "name": "puck_goal_success",
        "goal_position_env_m": [0.1, 0.0, 0.0355],
        "planar_distance_tolerance_m": 0.015,
        "max_speed_m_s": 0.05,
        "stable_steps": 10,
    }
    assert saved["runtime"]["home_starts"] == {
        "required_phase": 0,
        "all_phase_zero": True,
        "variable_puck_xy": True,
        "reset_rows_recorded": 2,
        "source_ids_recorded": 2,
        "artifact": {
            "schema_version": 2,
            "source_schema_version": 2,
            "known": True,
            "layout": "phase0_bank_then_phase1_5_groups",
            "start_semantics": "independent_measured_variable_home",
            "phase0_connected_to_later": False,
            "later_phases_connected": True,
        },
    }
    assert saved["runtime"]["primary_outcome_precedence"] == [
        "success",
        "puck_lost",
        "unstable",
        "timeout",
        "other",
    ]
    assert "pre_step" in saved["runtime"]["trajectory_sampling"]
    assert "wrapper-clipped" in saved["runtime"]["action_rate_metric"]
    assert saved["runtime"]["observation_parameters"]["policy"]["puck"] == {"goal": [0.1, 0.0]}
    assert saved["runtime"]["event_parameters"]["reset"] == {"phase": 0}
    assert saved["runtime"]["action_parameters"]["arm"] == {"scale": 0.1, "joint_names": ["one", "two"]}

    first, second = saved["episodes"]
    assert first["env_id"] == 0
    assert first["reset_row"] == 10
    assert first["reset_phase"] == 0
    assert first["reset_source_id"] == 20
    assert first["initial_puck_pose"] == pytest.approx([0.11, 0.0, 0.045, 0.0, 0.0, 0.0, 1.0])
    assert first["primary_outcome"] == "success"
    assert first["raw_flags"] == {
        "success": True,
        "puck_out_of_bounds": False,
        "unstable_robot": True,
        "time_out": True,
    }
    assert first["min_goal_distance_m"] == pytest.approx(0.01)
    assert first["peak_jaw_contact_force_n"] == pytest.approx(5.0)
    assert first["time_to_first_contact_s"] == pytest.approx(0.0)
    assert first["elapsed_control_steps"] == 10
    assert first["episode_duration_s"] == pytest.approx(1.0)
    assert first["time_to_success_s"] == pytest.approx(1.0)
    assert first["mean_action_rate_l2"] == pytest.approx(0.1)

    assert second["env_id"] == 1
    assert second["primary_outcome"] == "puck_lost"
    assert second["min_goal_distance_m"] == pytest.approx(0.10)
    assert second["peak_jaw_contact_force_n"] == pytest.approx(3.0)
    assert second["time_to_first_contact_s"] == pytest.approx(0.1)
    assert second["elapsed_control_steps"] == 12
    assert second["episode_duration_s"] == pytest.approx(1.2)
    assert second["time_to_success_s"] is None
    assert second["mean_action_rate_l2"] == pytest.approx(5 / 12)


def test_exhaustive_episode_counter_records_exact_coverage(monkeypatch, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _ExhaustiveWrapper)
    _checkpoint_args(monkeypatch, tmp_path)
    output = tmp_path / "exhaustive-evaluation.json"
    monkeypatch.setenv("SO101_EVALUATION_OUTPUT", str(output))
    monkeypatch.setattr(evaluation, "_phase0_contract", lambda _path: ([10, 11], [20, 21]))
    _install_episode_counter(target=2, exhaustive=True)

    wrapper = _ExhaustiveWrapper()
    wrapper.cfg.events.reset_from_dataset = SimpleNamespace(
        params={"dataset_path": "dataset.pt", "phase_weights": [1.0, 0.0], "sequential": True}
    )
    for _ in range(11):
        wrapper.step(_actions(0.0))
    with pytest.raises(SystemExit):
        wrapper.step(_actions(0.0))

    saved = json.loads(output.read_text())
    assert saved["runtime"]["home_starts"]["exhaustive_coverage"] == {
        "required": True,
        "sequential": True,
        "expected_phase0_rows": 2,
        "observed_reset_rows": 2,
        "unique_reset_rows": 2,
        "expected_source_ids": 2,
        "observed_source_ids": 2,
        "unique_source_ids": 2,
        "all_phase0_rows_exactly_once": True,
        "all_source_ids_exactly_once": True,
    }


def test_exhaustive_home_start_validation_rejects_nonsequential_or_duplicate_assignments(monkeypatch):
    wrapper = _FakeWrapper()
    wrapper.cfg.events.reset_from_dataset = SimpleNamespace(
        params={"dataset_path": "dataset.pt", "phase_weights": [1.0, 0.0], "sequential": False}
    )
    monkeypatch.setattr(evaluation, "_phase0_contract", lambda _path: ([10, 11], [20, 21]))

    with pytest.raises(RuntimeError, match="sequential=true"):
        evaluation._validate_exhaustive_home_starts(
            wrapper,
            2,
            [10, 11],
            [20, 21],
            wrapper._so101_reset_artifact_metadata,
        )

    wrapper.cfg.events.reset_from_dataset.params["sequential"] = True
    with pytest.raises(RuntimeError, match="every phase-0 reset row exactly once"):
        evaluation._validate_exhaustive_home_starts(
            wrapper,
            2,
            [10, 10],
            [20, 20],
            wrapper._so101_reset_artifact_metadata,
        )


def test_episode_counter_does_not_claim_variable_starts_or_source_ids_for_legacy(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    _checkpoint_args(monkeypatch, tmp_path)
    output = tmp_path / "legacy-evaluation.json"
    monkeypatch.setenv("SO101_EVALUATION_OUTPUT", str(output))
    _install_episode_counter(target=2)
    wrapper = _FakeWrapper()
    wrapper._so101_reset_artifact_metadata = {
        "schema_version": 2,
        "source_schema_version": 1,
        "known": False,
        "layout": "legacy_unknown",
        "start_semantics": "legacy_unknown",
        "phase0_connected_to_later": None,
        "later_phases_connected": None,
    }
    del wrapper._so101_reset_source_id
    for _ in range(10):
        wrapper.step(_actions(0.0))
    wrapper.step(_actions(0.0))
    with pytest.raises(SystemExit):
        wrapper.step(_actions(0.0))
    saved = json.loads(output.read_text())
    assert saved["runtime"]["home_starts"]["variable_puck_xy"] is False
    assert saved["runtime"]["home_starts"]["source_ids_recorded"] == 0
    assert all(episode["reset_source_id"] is None for episode in saved["episodes"])
    capsys.readouterr()


def test_episode_counter_requires_an_explicit_checkpoint(monkeypatch):
    monkeypatch.setattr(evaluation.sys, "argv", ["play"])
    with pytest.raises(RuntimeError, match=r"requires --checkpoint PATH"):
        _install_episode_counter(target=2)


@pytest.mark.parametrize("checkpoint_value", ["latest", "missing.pt", "."])
def test_episode_counter_rejects_non_file_checkpoints(monkeypatch, checkpoint_value):
    monkeypatch.setattr(evaluation.sys, "argv", ["play", "--checkpoint", checkpoint_value])
    with pytest.raises(RuntimeError, match="explicit existing file"):
        _install_episode_counter(target=2)


def test_episode_counter_rejects_checkpoint_without_value(monkeypatch):
    monkeypatch.setattr(evaluation.sys, "argv", ["play", "--checkpoint"])
    with pytest.raises(RuntimeError, match="value immediately after"):
        _install_episode_counter(target=2)


def test_episode_counter_rejects_a_mismatched_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    _checkpoint_args(monkeypatch, tmp_path)
    _install_episode_counter(target=1)
    with pytest.raises(RuntimeError, match=r"requested 1.*--num_envs 1"):
        _FakeWrapper().step(_actions(0.0))


def test_episode_counter_rejects_nonhome_starts(monkeypatch, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    _checkpoint_args(monkeypatch, tmp_path)
    _install_episode_counter(target=2)
    wrapper = _FakeWrapper()
    wrapper._so101_reset_phase[1] = 3
    with pytest.raises(RuntimeError, match="phase-0 variable home"):
        wrapper.step(_actions(0.0))


def test_episode_counter_requires_active_success_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(rsl_rl, "RslRlVecEnvWrapper", _FakeWrapper)
    _checkpoint_args(monkeypatch, tmp_path)
    _install_episode_counter(target=2)
    wrapper = _FakeWrapper()
    del wrapper.cfg.terminations.success.params["stable_steps"]
    with pytest.raises(RuntimeError, match=r"cfg\.terminations\.success\.params.*stable_steps"):
        wrapper.step(_actions(0.0))


def test_episode_counter_requires_a_positive_target():
    with pytest.raises(ValueError, match="positive"):
        _install_episode_counter(target=0)
