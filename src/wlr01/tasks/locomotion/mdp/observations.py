# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom observation terms for the WLR-01 tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def body_mass(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Current (randomized) mass of the selected bodies [kg]. Privileged: critic only, the real robot can't sense it."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_mass.torch[:, asset_cfg.body_ids].clone()


def last_action_ref(env: ManagerBasedEnv, ref_scales: dict[str, float]) -> torch.Tensor:
    """Last joint targets actually sent, as offsets from each action term's offset, in fixed reference units.

    For every joint action term (in action-manager order): ``(clip(raw * scale + offset) - offset) / ref_scale``.
    The locomotion and the recovery policy use different leg action scales, but this input means the same thing to
    both ("last leg target offset in 0.25 rad, last wheel target in 15 rad/s"), so the phone can switch policies
    without converting the history. With ``scale == ref_scale`` and no clipping it equals ``mdp.last_action``.

    Computed from the raw actions (which the action manager zeroes on reset), not from ``processed_actions`` (which
    keep their old value after a reset), so the first frame of an episode reads exactly 0.

    ``ref_scales``: reference unit per action term name, e.g. ``{"leg_pos": 0.25, "wheel_vel": 15.0}``.
    """
    parts = []
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        if name not in ref_scales:
            raise KeyError(f"last_action_ref: no reference scale for action term '{name}'")
        processed = term.raw_actions * term._scale + term._offset
        if term.cfg.clip is not None:
            processed = torch.clamp(processed, min=term._clip[:, :, 0], max=term._clip[:, :, 1])
        parts.append((processed - term._offset) / ref_scales[name])
    return torch.cat(parts, dim=-1)
