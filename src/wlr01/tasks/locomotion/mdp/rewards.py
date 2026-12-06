# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reward terms for the WLR-01 wheel-legged balance-and-drive task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def leg_symmetry_l2(env: ManagerBasedRLEnv, left_cfg: SceneEntityCfg, right_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize left/right leg asymmetry.

    Left and right joints share the same axes in the URDF, so equal joint values give a mirror-symmetric pose.
    On flat ground the robot never needs different leg poses (turning is done by the wheels), so any difference
    is wasted effort that also makes the body roll. ``left_cfg`` and ``right_cfg`` must list matching joints in
    the same order (use ``preserve_order=True``).
    """
    asset: Articulation = env.scene[left_cfg.name]
    q = asset.data.joint_pos.torch
    return torch.sum(torch.square(q[:, left_cfg.joint_ids] - q[:, right_cfg.joint_ids]), dim=1)


def stand_still_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize joint motion while the velocity command is (near) zero.

    Makes a "stand" command mean standing quietly: no wheel creep or leg jitter. Only active in the environments
    whose command norm (vx, vy, wz) is below ``threshold``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    still = torch.linalg.norm(cmd, dim=1) < threshold
    motion = torch.sum(torch.square(asset.data.joint_vel.torch[:, asset_cfg.joint_ids]), dim=1)
    return motion * still.float()


def wheel_lift(
    env: ManagerBasedRLEnv,
    wheel_radius: float,
    deadband: float = 0.005,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize wheels leaving the (flat) ground: height of each axle above ``wheel_radius + deadband`` [m].

    Stops the policy from hopping or lifting one wheel to turn, which the real 0.15 N m wheels and printed legs
    would not survive. Linear (not squared) so that a lift of a few centimetres is already clearly penalized.
    Flat ground at z = 0 only.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    axle_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    return torch.sum(torch.clamp(axle_z - wheel_radius - deadband, min=0.0), dim=1)
