# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom event terms for the WLR-01 task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def reset_fallen(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    probability: float,
    leg_cfg: SceneEntityCfg,
    tilt_range: tuple[float, float] = (1.2, 1.75),
    side_share: float = 0.2,
    drop_height: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Start a share of the resetting robots lying on the ground, so the policy practises getting up.

    Run it after the normal reset terms: it overwrites their state for the chosen robots only.

    * ``probability``: share of resets that start fallen.
    * Fallen robots are tipped by ``tilt_range`` [rad] forward or backward (phone face-down or face-up), or, for
      ``side_share`` of them, onto the left or right side. Random yaw and xy offset.
    * They are dropped from ``drop_height`` [m] (base_link height) with random leg joints inside the soft limits,
      so they land in a varied, physically settled pose within the first few steps.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    ids = env_ids[torch.rand(len(env_ids), device=asset.device) < probability]
    n = len(ids)
    if n == 0:
        return
    dev = asset.device

    # orientation: big tilt about pitch (front/back) or roll (side), small tilt about the other axis
    tilt = math_utils.sample_uniform(tilt_range[0], tilt_range[1], (n,), dev)
    tilt = tilt * torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    side = torch.rand(n, device=dev) < side_share
    small = math_utils.sample_uniform(-0.3, 0.3, (n,), dev)
    roll = torch.where(side, tilt, small)
    pitch = torch.where(side, small, tilt)
    yaw = math_utils.sample_uniform(-math.pi, math.pi, (n,), dev)
    default_pose = asset.data.default_root_pose.torch[ids]
    quat = math_utils.quat_mul(default_pose[:, 3:7], math_utils.quat_from_euler_xyz(roll, pitch, yaw))

    pos = env.scene.env_origins[ids].clone()
    pos[:, 0:2] += math_utils.sample_uniform(-0.5, 0.5, (n, 2), dev)
    pos[:, 2] += drop_height
    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids)

    # legs anywhere inside their (soft) limits, at rest
    limits = asset.data.soft_joint_pos_limits.torch[ids][:, leg_cfg.joint_ids]
    q = limits[..., 0] + torch.rand(limits.shape[:-1], device=dev) * (limits[..., 1] - limits[..., 0])
    asset.write_joint_position_to_sim_index(position=q, joint_ids=leg_cfg.joint_ids, env_ids=ids)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=leg_cfg.joint_ids, env_ids=ids)
