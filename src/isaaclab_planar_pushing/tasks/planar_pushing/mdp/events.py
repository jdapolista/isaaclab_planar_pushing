# Copyright 2024 The Isaac Lab Project Developers
# Modified in 2026 by JD Apolista for the isaaclab_planar_pushing project.
# SPDX-License-Identifier: Apache-2.0

"""Event terms: dataset resets, and the joint, encoder and camera randomization Isaac Lab does not provide."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_from_euler_xyz, subtract_frame_transforms

from isaaclab_planar_pushing.tasks.planar_pushing.reset.dataset import PHASE_NAMES, load_reset_dataset

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _ids(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    """Event managers pass ``None`` or ``slice(None)`` for all environments."""
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return env_ids


def reset_joints_to_default(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg | None = None,
) -> None:
    """Restore selected joints to their default state and synchronize their controller targets."""
    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")
    ids = _ids(env, env_ids)
    robot = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    joint_position = robot.data.default_joint_pos.torch[ids][:, joint_ids].clone()
    joint_velocity = robot.data.default_joint_vel.torch[ids][:, joint_ids].clone()
    write_joint_ids = None if isinstance(joint_ids, slice) and joint_ids == slice(None) else joint_ids

    robot.write_joint_position_to_sim_index(position=joint_position, joint_ids=write_joint_ids, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_velocity, joint_ids=write_joint_ids, env_ids=ids)
    robot.set_joint_position_target_index(target=joint_position, joint_ids=write_joint_ids, env_ids=ids)
    robot.set_joint_velocity_target_index(target=joint_velocity, joint_ids=write_joint_ids, env_ids=ids)


def phase_balanced_row_weights(phase: torch.Tensor, phase_weights: Sequence[float]) -> torch.Tensor:
    """Spread each phase's sampling weight uniformly over that phase's dataset rows."""
    if len(phase_weights) != len(PHASE_NAMES):
        raise ValueError(f"phase_weights must contain exactly {len(PHASE_NAMES)} values")
    weights = torch.as_tensor(phase_weights, device=phase.device, dtype=torch.float32)
    counts = torch.bincount(phase, minlength=len(PHASE_NAMES))
    if len(counts) != len(PHASE_NAMES):
        raise ValueError("phase contains an ID outside the declared phase table")
    if ((weights > 0) & (counts == 0)).any():
        raise ValueError("phase_weights request a phase with no dataset rows")
    return weights[phase] / counts.clamp_min(1)[phase]


class ResetFromDataset(ManagerTermBase):
    """Restore robot and puck from one sampled, physics-validated dataset row."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        artifact = load_reset_dataset(cfg.params["dataset_path"], device=env.device)
        self.states = artifact["states"]
        self.provenance = dict(artifact["provenance"])
        env._so101_reset_artifact_metadata = {
            "schema_version": artifact["schema_version"],
            "source_schema_version": artifact.get("source_schema_version", artifact["schema_version"]),
            **self.provenance,
        }
        self.row_weights = phase_balanced_row_weights(self.states["phase"], cfg.params["phase_weights"])
        self.sequential_rows = self.row_weights.nonzero().flatten()
        if len(self.sequential_rows) == 0:
            raise ValueError("phase_weights must assign positive weight to at least one dataset phase")
        self.cursor = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        dataset_path: str,
        phase_weights: Sequence[float],
        sequential: bool = False,
    ) -> None:
        del dataset_path, phase_weights  # The validated artifact and weights are cached during initialization.
        ids = _ids(env, env_ids)
        count = len(ids)
        if sequential:
            offsets = torch.arange(count, device=env.device) + self.cursor
            rows = self.sequential_rows[offsets % len(self.sequential_rows)]
            self.cursor = (self.cursor + count) % len(self.sequential_rows)
        else:
            rows = torch.multinomial(self.row_weights, count, replacement=True)
        states = {name: value[rows] for name, value in self.states.items()}

        robot = env.scene["robot"]
        robot.write_joint_position_to_sim_index(position=states["joint_position"], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=states["joint_velocity"], env_ids=ids)
        robot.set_joint_position_target_index(target=states["joint_target"], env_ids=ids)
        robot.set_joint_velocity_target_index(target=states["joint_velocity"], env_ids=ids)

        local_puck_pose = states["puck_pose"].clone()
        world_puck_pose = local_puck_pose.clone()
        world_puck_pose[:, :3] += env.scene.env_origins[ids]
        puck = env.scene["puck"]
        puck.write_root_pose_to_sim_index(root_pose=world_puck_pose, env_ids=ids)
        puck.write_root_velocity_to_sim_index(root_velocity=states["puck_velocity"], env_ids=ids)

        reset_metadata = [
            ("row", rows),
            ("phase", states["phase"]),
            ("puck_pose", local_puck_pose),
        ]
        if self.provenance["known"]:
            reset_metadata.append(("source_id", states["source_id"]))
        for name, value in reset_metadata:
            attribute = f"_so101_reset_{name}"
            if not hasattr(env, attribute):
                setattr(env, attribute, value.new_zeros((env.num_envs, *value.shape[1:])))
            getattr(env, attribute)[ids] = value


class randomize_joint_viscous_friction(ManagerTermBase):
    """Scale passive viscous joint friction per environment, relative to the startup values.

    Isaac Lab randomizes Coulomb friction and armature (``randomize_joint_parameters``) and drive gains
    (``randomize_actuator_gains``) but not viscous friction.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.default_viscous = self.asset.data.joint_viscous_friction_coeff.torch.clone()

    def __call__(
        self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, scale_range: tuple
    ) -> None:
        ids = _ids(env, env_ids)
        joint_ids = asset_cfg.joint_ids
        viscous = self.default_viscous[ids][:, joint_ids]
        self.asset.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=self.asset.data.joint_friction_coeff.torch[ids][:, joint_ids],
            joint_viscous_friction_coeff=viscous * torch.empty_like(viscous).uniform_(*scale_range),
            joint_ids=None if joint_ids == slice(None) else joint_ids,
            env_ids=ids,
        )


def randomize_encoder_bias(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, bound: float = 0.01) -> None:
    """Sample an episode-constant joint calibration error [rad], read by the encoder observations."""
    ids = _ids(env, env_ids)
    if not hasattr(env, "_so101_encoder_bias"):
        env._so101_encoder_bias = torch.zeros(env.num_envs, 6, device=env.device)
    env._so101_encoder_bias[ids] = torch.empty(len(ids), 6, device=env.device).uniform_(-bound, bound)


class randomize_wrist_camera_mount(ManagerTermBase):
    """Offset the wrist camera from its nominal mount by a per-episode translation [m] and rotation [rad]."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.nominal_position = self.nominal_orientation = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        position_range: float,
        rotation_range: float,
    ) -> None:
        ids = _ids(env, env_ids)
        camera = env.scene.sensors[sensor_cfg.name]
        robot = env.scene[asset_cfg.name]
        # Dataset resets just wrote joint positions; refresh kinematics before reading the carrier link.
        env.sim.forward()
        carrier_position = robot.data.body_pos_w.torch[:, asset_cfg.body_ids[0]]
        carrier_orientation = robot.data.body_quat_w.torch[:, asset_cfg.body_ids[0]]
        if self.nominal_position is None:
            self.nominal_position, self.nominal_orientation = subtract_frame_transforms(
                carrier_position, carrier_orientation, camera.data.pos_w.torch, camera.data.quat_w_ros.torch
            )
        translation = torch.empty(len(ids), 3, device=env.device).uniform_(-position_range, position_range)
        rotation = quat_from_euler_xyz(*torch.empty_like(translation).uniform_(-rotation_range, rotation_range).T)
        local_position, local_orientation = combine_frame_transforms(
            self.nominal_position[ids], self.nominal_orientation[ids], translation, rotation
        )
        position, orientation = combine_frame_transforms(
            carrier_position[ids], carrier_orientation[ids], local_position, local_orientation
        )
        camera.set_world_poses(position, orientation, env_ids=ids, convention="ros")
        # Reading camera.data above may have rendered the old pose; invalidate it for the new episode.
        camera.reset(env_ids=ids)
