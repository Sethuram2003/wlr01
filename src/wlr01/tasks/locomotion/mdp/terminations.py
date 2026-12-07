# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom termination terms for the WLR-01 tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def invalid_state(
    env: ManagerBasedRLEnv,
    max_lin_vel: float = 20.0,
    max_ang_vel: float = 100.0,
    max_joint_vel: float = 200.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reset a robot whose simulation blew up (non-finite state or absurd speeds) before NaNs reach the learner.

    A 1.6 kg robot never reaches 20 m/s or 100 rad/s; when it does, the solver has diverged (usually a deep
    penetration). Catching it here keeps one bad environment from poisoning the PPO batch.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    lin = asset.data.root_lin_vel_w.torch
    ang = asset.data.root_ang_vel_w.torch
    pos = asset.data.root_pos_w.torch
    qd = asset.data.joint_vel.torch
    finite = (
        torch.isfinite(lin).all(dim=1)
        & torch.isfinite(ang).all(dim=1)
        & torch.isfinite(pos).all(dim=1)
        & torch.isfinite(qd).all(dim=1)
    )
    # NaN compares False, so the finite mask must be checked separately
    too_fast = (
        (torch.linalg.norm(lin, dim=1) > max_lin_vel)
        | (torch.linalg.norm(ang, dim=1) > max_ang_vel)
        | (qd.abs().amax(dim=1) > max_joint_vel)
    )
    return ~finite | too_fast
