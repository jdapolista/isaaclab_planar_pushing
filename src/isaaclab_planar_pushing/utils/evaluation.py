# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Exact first-episode accounting for Isaac Lab's ``play`` entrypoint.

Passing ``--external_callback isaaclab_planar_pushing.utils.evaluation.install_episode_counter`` patches the RSL-RL
wrapper so play stops after one completed episode from each environment and prints one ``SO101_EVAL_RESULT`` JSON
line. Set ``SO101_EVALUATION_OUTPUT`` to save the invocation, runtime contract, and episode records as JSON.

Trajectory quantities are sampled immediately before each environment step. Consequently, they include the initial
state and every subsequent state presented to the policy, but not the final post-physics state that triggers a
termination; Isaac Lab has already autoreset that state before the wrapper returns.
"""

from __future__ import annotations

import hashlib
import json
import marshal
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from isaaclab_planar_pushing.assets import PLANAR_PUSHING_RESET_DATASET
from isaaclab_planar_pushing.tasks.planar_pushing.reset.dataset import load_reset_dataset

DEFAULT_EVALUATION_EPISODES = 100
"""Default exact evaluation size."""

EVALUATION_EPISODES = int(os.environ.get("SO101_EVALUATION_EPISODES", DEFAULT_EVALUATION_EPISODES))
"""Requested evaluation size, optionally overridden for short checkpoint checks."""

if EVALUATION_EPISODES <= 0:
    raise ValueError("SO101_EVALUATION_EPISODES must be positive")

_CONTACT_THRESHOLD_N = 0.05
_PRIMARY_OUTCOME_PRECEDENCE = ("success", "puck_lost", "unstable", "timeout", "other")


def install_episode_counter() -> list[str]:
    """Stop play after exactly one first episode from each requested environment."""
    return _install_episode_counter(EVALUATION_EPISODES)


def install_exhaustive_episode_counter() -> list[str]:
    """Evaluate every bundled phase-0 reset row exactly once."""
    phase0_rows, _ = _phase0_contract(PLANAR_PUSHING_RESET_DATASET)
    return _install_episode_counter(len(phase0_rows), exhaustive=True)


def _tensor(value: Any) -> torch.Tensor:
    """Return a tensor from Isaac Lab's tensor wrapper or an ordinary tensor."""
    return value.torch if hasattr(value, "torch") else value


def _simple_parameters(instance: Any) -> dict[str, Any]:
    """Extract JSON-safe scalar/list/tuple parameters from a config mapping or object."""
    items = instance.items() if isinstance(instance, dict) else vars(instance).items()
    return {
        key: value for key, value in items if isinstance(value, str | int | float | bool | list | tuple | type(None))
    }


def _success_contract(cfg: Any) -> dict[str, Any]:
    """Read and validate the active stable puck-goal success contract."""
    success = getattr(getattr(cfg, "terminations", None), "success", None)
    params = getattr(success, "params", None)
    criterion_name = getattr(getattr(success, "func", None), "__name__", None)
    required = ("goal_position", "tolerance", "max_speed", "stable_steps")
    missing = [name for name in required if not isinstance(params, dict) or name not in params]
    if criterion_name is None:
        missing.append("success.func")
    if missing:
        raise RuntimeError(
            "Exact evaluation requires cfg.terminations.success.func and cfg.terminations.success.params with "
            f"{', '.join(required)}; missing {', '.join(missing)}."
        )
    tolerance = float(params["tolerance"])
    max_speed = float(params["max_speed"])
    stable_steps = int(params["stable_steps"])
    goal_position = list(params["goal_position"])
    if tolerance <= 0 or max_speed < 0 or stable_steps <= 0 or len(goal_position) < 2:
        raise RuntimeError(
            "Exact evaluation requires a positive success tolerance and stable_steps, a nonnegative max_speed, "
            "and a goal_position with at least two coordinates."
        )
    return {
        "name": criterion_name,
        "goal_position_env_m": goal_position,
        "planar_distance_tolerance_m": tolerance,
        "max_speed_m_s": max_speed,
        "stable_steps": stable_steps,
    }


def _runtime_metadata(env: Any, success_contract: dict[str, Any]) -> dict[str, Any]:
    manager = getattr(getattr(env, "sim", None), "physics_manager", None)
    forward = getattr(manager, "forward", None)
    code = getattr(forward, "__code__", None)
    step_code = getattr(getattr(env, "step", None), "__code__", None)
    cfg = getattr(env, "cfg", None)
    observations = getattr(cfg, "observations", None)
    events = getattr(cfg, "events", None)
    actions = getattr(cfg, "actions", None)
    scene_cfg = getattr(cfg, "scene", None)
    robot_cfg = getattr(scene_cfg, "robot", None)
    robot_initial_position = getattr(getattr(robot_cfg, "init_state", None), "pos", None)
    return {
        "success_criterion": success_contract,
        "primary_outcome_precedence": list(_PRIMARY_OUTCOME_PRECEDENCE),
        "trajectory_sampling": (
            "pre_step: initial and policy-visible states are sampled; the final post-physics termination state is "
            "not sampled because the scene is autoreset before RslRlVecEnvWrapper.step returns"
        ),
        "action_rate_metric": (
            "per-step squared L2 norm of wrapper-clipped current minus previous policy action; previous starts at zero"
        ),
        "timing": {
            "episode_duration": "elapsed_control_steps * control_step_dt_s",
            "time_to_first_contact": "pre-step sample index * control_step_dt_s",
            "time_to_success": "elapsed_control_steps * control_step_dt_s for successful terminations",
        },
        "contact_threshold_n": _CONTACT_THRESHOLD_N,
        "control_step_dt_s": float(env.step_dt),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "first_step_utc": datetime.now(UTC).isoformat(),
        "physics_forward": getattr(forward, "__qualname__", None),
        "physics_forward_code_sha256": hashlib.sha256(marshal.dumps(code)).hexdigest() if code else None,
        "env_step_code_sha256": hashlib.sha256(marshal.dumps(step_code)).hexdigest() if step_code else None,
        "episode_length_s": getattr(cfg, "episode_length_s", None),
        "is_finite_horizon": getattr(cfg, "is_finite_horizon", None),
        "robot_initial_position": list(robot_initial_position) if robot_initial_position is not None else None,
        "observation_corruption": {
            name: group.enable_corruption
            for name, group in vars(observations).items()
            if hasattr(group, "enable_corruption")
        }
        if observations is not None
        else {},
        "observation_parameters": {
            name: {
                term_name: _simple_parameters(term.params)
                for term_name, term in vars(group).items()
                if hasattr(term, "params")
            }
            for name, group in vars(observations).items()
            if hasattr(group, "enable_corruption")
        }
        if observations is not None
        else {},
        "event_parameters": {
            name: _simple_parameters(event.params) for name, event in vars(events).items() if hasattr(event, "params")
        }
        if events is not None
        else {},
        "action_parameters": {
            name: {
                key: getattr(action, key)
                for key in ("scale", "joint_names")
                if hasattr(action, key)
                and isinstance(getattr(action, key), str | int | float | bool | list | tuple | type(None))
            }
            for name, action in vars(actions).items()
            if hasattr(action, "scale")
        }
        if actions is not None
        else {},
    }


def _primary_outcome(success: bool, puck_lost: bool, unstable: bool, timeout: bool) -> str:
    if success:
        return "success"
    if puck_lost:
        return "puck_lost"
    if unstable:
        return "unstable"
    if timeout:
        return "timeout"
    return "other"


def _phase0_contract(dataset_path: str | Path) -> tuple[list[int], list[int] | None]:
    """Return the phase-0 row indices and genuine source IDs from a validated artifact."""
    artifact = load_reset_dataset(dataset_path, device="cpu")
    states = artifact["states"]
    rows = (states["phase"] == 0).nonzero(as_tuple=False).squeeze(-1).tolist()
    source_ids = states["source_id"][rows].tolist() if artifact["provenance"]["known"] else None
    return rows, source_ids


def _validate_exhaustive_home_starts(
    env: Any,
    target: int,
    reset_rows: list[int],
    reset_source_ids: list[int] | None,
    reset_artifact_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Prove that sequential evaluation assigned every phase-0 row and source exactly once."""
    reset_cfg = getattr(getattr(env.cfg, "events", None), "reset_from_dataset", None)
    params = getattr(reset_cfg, "params", None)
    if not isinstance(params, dict) or params.get("sequential") is not True:
        raise RuntimeError(
            "Exhaustive evaluation requires env.events.reset_from_dataset.params.sequential=true on the command line."
        )
    dataset_path = params.get("dataset_path")
    if not isinstance(dataset_path, str | Path):
        raise RuntimeError("Exhaustive evaluation requires the active reset event to expose dataset_path.")
    if not reset_artifact_metadata.get("known", False):
        raise RuntimeError("Exhaustive evaluation requires schema-v2 reset provenance and genuine source IDs.")

    expected_rows, expected_source_ids = _phase0_contract(dataset_path)
    if target != len(expected_rows):
        raise RuntimeError(
            f"Exhaustive evaluation requires --num_envs {len(expected_rows)} for every phase-0 row; got {target}."
        )
    if sorted(reset_rows) != expected_rows:
        raise RuntimeError("Exhaustive evaluation did not assign every phase-0 reset row exactly once.")
    if reset_source_ids is None or expected_source_ids is None:
        raise RuntimeError("Exhaustive evaluation requires genuine phase-0 source IDs.")
    if sorted(reset_source_ids) != sorted(expected_source_ids):
        raise RuntimeError("Exhaustive evaluation did not assign every phase-0 source ID exactly once.")

    return {
        "required": True,
        "sequential": True,
        "expected_phase0_rows": len(expected_rows),
        "observed_reset_rows": len(reset_rows),
        "unique_reset_rows": len(set(reset_rows)),
        "expected_source_ids": len(expected_source_ids),
        "observed_source_ids": len(reset_source_ids),
        "unique_source_ids": len(set(reset_source_ids)),
        "all_phase0_rows_exactly_once": True,
        "all_source_ids_exactly_once": True,
    }


def _install_episode_counter(target: int, *, exhaustive: bool = False) -> list[str]:
    """Patch the RSL-RL wrapper and count each environment's first completed episode once."""
    if target <= 0:
        raise ValueError("Evaluation episode count must be positive")

    invocation = sys.argv[1:].copy()
    if "--checkpoint" not in invocation:
        raise RuntimeError("Exact evaluation requires --checkpoint PATH naming an explicit existing checkpoint file.")
    checkpoint_index = invocation.index("--checkpoint") + 1
    if checkpoint_index >= len(invocation) or invocation[checkpoint_index].startswith("--"):
        raise RuntimeError("Exact evaluation requires a file path value immediately after --checkpoint.")
    checkpoint = Path(invocation[checkpoint_index]).expanduser().resolve()
    if not checkpoint.is_file():
        raise RuntimeError(
            "Exact evaluation requires --checkpoint to name an explicit existing file; "
            f"selectors, directories, and missing paths are not auditable: {checkpoint}"
        )
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    original_step = RslRlVecEnvWrapper.step
    counted: torch.Tensor | None = None
    reset_rows: list[int] | None = None
    reset_phases: list[int] | None = None
    reset_source_ids: list[int] | None = None
    reset_puck_poses: list[list[float]] | None = None
    reset_artifact_metadata: dict[str, Any] | None = None
    min_goal_distance: torch.Tensor | None = None
    contact_acquired: torch.Tensor | None = None
    first_contact_step: torch.Tensor | None = None
    goal_entered: torch.Tensor | None = None
    peak_force: torch.Tensor | None = None
    action_rate_sum: torch.Tensor | None = None
    previous_actions: torch.Tensor | None = None
    elapsed_steps: torch.Tensor | None = None
    runtime: dict[str, Any] | None = None
    success_contract: dict[str, Any] | None = None
    outcomes: list[dict[str, Any]] = []

    def counted_step(self, actions):
        nonlocal counted, reset_rows, reset_phases, reset_source_ids, reset_puck_poses, reset_artifact_metadata
        nonlocal min_goal_distance, contact_acquired, first_contact_step, goal_entered, peak_force
        nonlocal action_rate_sum, previous_actions, elapsed_steps, runtime, success_contract

        if self.num_envs != target:
            raise RuntimeError(
                f"Exact evaluation requires one first episode per environment: requested {target}, "
                f"but the wrapper has {self.num_envs}. Run with --num_envs {target}."
            )

        env = self.unwrapped
        if counted is None:
            missing = [
                name
                for name in ("_so101_reset_row", "_so101_reset_phase", "_so101_reset_puck_pose")
                if not hasattr(env, name)
            ]
            if missing:
                raise RuntimeError("Exact evaluation requires home-start reset metadata: missing " + ", ".join(missing))
            reset_rows = _tensor(env._so101_reset_row).detach().cpu().tolist()
            reset_phases = _tensor(env._so101_reset_phase).detach().cpu().tolist()
            reset_artifact_metadata = getattr(env, "_so101_reset_artifact_metadata", None)
            if not isinstance(reset_artifact_metadata, dict):
                raise RuntimeError("Exact evaluation requires reset artifact schema/start-semantics metadata.")
            provenance_known = bool(reset_artifact_metadata.get("known", False))
            if provenance_known:
                if not hasattr(env, "_so101_reset_source_id"):
                    raise RuntimeError("Schema-v2 evaluation requires genuine phase-0 source IDs.")
                reset_source_ids = _tensor(env._so101_reset_source_id).detach().cpu().tolist()
            reset_puck_poses = _tensor(env._so101_reset_puck_pose).detach().cpu().tolist()
            nonhome = [index for index, phase in enumerate(reset_phases) if phase != 0]
            if nonhome:
                preview = nonhome[:8]
                raise RuntimeError(
                    "Exact evaluation requires phase-0 variable home starts; "
                    f"found nonzero reset phases in environment(s) {preview}."
                )

            success_contract = _success_contract(env.cfg)
            device = actions.device
            counted = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
            min_goal_distance = torch.full((self.num_envs,), torch.inf, device=device)
            contact_acquired = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
            first_contact_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=device)
            goal_entered = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
            peak_force = torch.zeros(self.num_envs, device=device)
            action_rate_sum = torch.zeros(self.num_envs, device=device)
            previous_actions = torch.zeros_like(actions)
            elapsed_steps = torch.zeros(self.num_envs, dtype=torch.long, device=device)
            runtime = _runtime_metadata(env, success_contract)
            runtime["home_starts"] = {
                "required_phase": 0,
                "all_phase_zero": True,
                "variable_puck_xy": reset_artifact_metadata.get("start_semantics")
                == "independent_measured_variable_home",
                "reset_rows_recorded": len(reset_rows),
                "source_ids_recorded": len(reset_source_ids) if reset_source_ids is not None else 0,
                "artifact": reset_artifact_metadata,
            }
            if exhaustive:
                runtime["home_starts"]["exhaustive_coverage"] = _validate_exhaustive_home_starts(
                    env, target, reset_rows, reset_source_ids, reset_artifact_metadata
                )

        assert counted is not None
        assert min_goal_distance is not None
        assert contact_acquired is not None
        assert first_contact_step is not None
        assert goal_entered is not None
        assert peak_force is not None
        assert action_rate_sum is not None
        assert previous_actions is not None
        assert elapsed_steps is not None

        assert success_contract is not None

        active = ~counted
        puck_position_w = _tensor(env.scene["puck"].data.root_pos_w)
        goal_position_w = env.scene.env_origins + puck_position_w.new_tensor(success_contract["goal_position_env_m"])
        distance = torch.linalg.vector_norm(puck_position_w[:, :2] - goal_position_w[:, :2], dim=-1)
        force_matrix_w = _tensor(env.scene.sensors["puck_jaw_contact"].data.force_matrix_w)
        jaw_forces_w = force_matrix_w[:, 0]
        resultant_force = torch.linalg.vector_norm(jaw_forces_w.sum(dim=1), dim=-1)
        jaw_contact = torch.linalg.vector_norm(jaw_forces_w, dim=-1).amax(dim=-1) > _CONTACT_THRESHOLD_N
        newly_contacted = active & ~contact_acquired & jaw_contact

        min_goal_distance[active] = torch.minimum(min_goal_distance[active], distance[active])
        first_contact_step[newly_contacted] = elapsed_steps[newly_contacted]
        contact_acquired[active] |= jaw_contact[active]
        goal_entered[active] |= distance[active] <= success_contract["planar_distance_tolerance_m"]
        peak_force[active] = torch.maximum(peak_force[active], resultant_force[active])
        metric_actions = (
            torch.clamp(actions, -self.clip_actions, self.clip_actions) if self.clip_actions is not None else actions
        )
        action_rate = torch.sum(torch.square(metric_actions - previous_actions), dim=-1)
        action_rate_sum[active] += action_rate[active]
        previous_actions[active] = metric_actions[active].detach()
        elapsed_steps[active] += 1

        result = original_step(self, actions)
        dones = result[2].bool()
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        done_ids = done_ids[~counted[done_ids]]
        if done_ids.numel() == 0:
            return result

        flags = {
            name: env.termination_manager.get_term(name)[done_ids].bool()
            for name in ("success", "puck_out_of_bounds", "unstable_robot", "time_out")
        }
        counted[done_ids] = True
        step_dt = float(env.step_dt)
        for offset, env_id in enumerate(done_ids.tolist()):
            raw_flags = {name: bool(values[offset]) for name, values in flags.items()}
            primary = _primary_outcome(
                raw_flags["success"],
                raw_flags["puck_out_of_bounds"],
                raw_flags["unstable_robot"],
                raw_flags["time_out"],
            )
            steps = int(elapsed_steps[env_id])
            acquired = bool(contact_acquired[env_id])
            success = raw_flags["success"]
            outcomes.append(
                {
                    "env_id": env_id,
                    "reset_row": reset_rows[env_id] if reset_rows is not None else None,
                    "reset_phase": reset_phases[env_id] if reset_phases is not None else None,
                    "reset_source_id": reset_source_ids[env_id] if reset_source_ids is not None else None,
                    "initial_puck_pose": reset_puck_poses[env_id] if reset_puck_poses is not None else None,
                    "primary_outcome": primary,
                    "raw_flags": raw_flags,
                    "contact_acquired": acquired,
                    "time_to_first_contact_s": float(first_contact_step[env_id]) * step_dt if acquired else None,
                    "goal_entered": bool(goal_entered[env_id]),
                    "min_goal_distance_m": float(min_goal_distance[env_id]),
                    "peak_jaw_contact_force_n": float(peak_force[env_id]),
                    "mean_action_rate_l2": float(action_rate_sum[env_id]) / steps,
                    "elapsed_control_steps": steps,
                    "episode_duration_s": steps * step_dt,
                    "time_to_success_s": steps * step_dt if success else None,
                }
            )

        if len(outcomes) < target:
            return result

        ordered = sorted(outcomes, key=lambda item: item["env_id"])
        successes = sum(item["raw_flags"]["success"] for item in ordered)
        contacts = [item["time_to_first_contact_s"] for item in ordered if item["contact_acquired"]]
        success_times = [item["time_to_success_s"] for item in ordered if item["raw_flags"]["success"]]
        primary_outcomes = {
            name: sum(item["primary_outcome"] == name for item in ordered) for name in _PRIMARY_OUTCOME_PRECEDENCE
        }
        summary = {
            "episodes": target,
            "successes": successes,
            "success_rate": successes / target,
            "goal_entry_rate": sum(item["goal_entered"] for item in ordered) / target,
            "contact_acquisition_rate": sum(item["contact_acquired"] for item in ordered) / target,
            "puck_lost_rate": sum(item["raw_flags"]["puck_out_of_bounds"] for item in ordered) / target,
            "timeout_rate": sum(item["raw_flags"]["time_out"] for item in ordered) / target,
            "unstable_robot_rate": sum(item["raw_flags"]["unstable_robot"] for item in ordered) / target,
            "other_termination_rate": primary_outcomes["other"] / target,
            "mean_min_goal_distance_m": sum(item["min_goal_distance_m"] for item in ordered) / target,
            "mean_time_to_first_contact_s": sum(contacts) / len(contacts) if contacts else None,
            "mean_time_to_success_s": sum(success_times) / len(success_times) if success_times else None,
            "mean_peak_jaw_contact_force_n": sum(item["peak_jaw_contact_force_n"] for item in ordered) / target,
            "max_peak_jaw_contact_force_n": max(item["peak_jaw_contact_force_n"] for item in ordered),
            "mean_action_rate_l2": sum(item["mean_action_rate_l2"] for item in ordered) / target,
            "primary_outcomes": primary_outcomes,
        }
        print("SO101_EVAL_RESULT=" + json.dumps(summary, sort_keys=True), flush=True)
        if output := os.environ.get("SO101_EVALUATION_OUTPUT"):
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "summary": summary,
                        "argv": invocation,
                        "runtime": runtime,
                        "checkpoint_path": str(checkpoint),
                        "checkpoint_sha256": checkpoint_sha256,
                        "episodes": ordered,
                    },
                    indent=2,
                )
                + "\n"
            )
        raise SystemExit(0)

    RslRlVecEnvWrapper.step = counted_step
    return sys.argv[1:]
