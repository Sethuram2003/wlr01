# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom reward terms for the WLR-01 locomotion and recovery tasks.

Locomotion: falls end the episode, so most terms only ever see an upright robot. Terms that only make sense while
standing are still multiplied by an *upright gate* (1 while the body is tilted less than ``max_tilt`` from
vertical, else 0), so that the short stretch between the gate angle and the termination angle pays no tracking
reward.

Recovery: the robot starts fallen and the episode never ends early. Dense terms pull it upright and up to the
stance height; :func:`handover_ready` pays the exact condition under which the supervisor hands control back to
the locomotion policy. *Sitting* (resting on the body edge and both wheels, or squatting low on the wheels) is
statically stable and upright enough to collect the uprightness reward without the risk of balancing, so it is a
trap unless: the height reward has a gradient all the way down (:func:`upright_height_linear`), resting pays only
at the stance height (``still_upright_exp(min_height=...)``) and being low while not lying is penalized
(:func:`low_base`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.rewards import track_ang_vel_z_exp, track_lin_vel_xy_exp
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

UPRIGHT_TILT = 0.6
"""Default gate angle [rad] (~34 deg): above it the robot counts as fallen."""


def upright_mask(env: ManagerBasedRLEnv, max_tilt: float = UPRIGHT_TILT, asset_name: str = "robot") -> torch.Tensor:
    """1.0 where the body tilt from vertical is below ``max_tilt``, else 0.0."""
    asset: Articulation = env.scene[asset_name]
    cos_tilt = -asset.data.projected_gravity_b.torch[:, 2]
    return (cos_tilt > math.cos(max_tilt)).float()


"""
Standing up and posture.
"""


def upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Smooth uprightness in [0, 1]: 1 upright, 0.25 on its side, 0 upside down. Pulls a fallen robot back up."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square((1.0 - asset.data.projected_gravity_b.torch[:, 2]) * 0.5)


def is_fallen(env: ManagerBasedRLEnv, max_tilt: float = UPRIGHT_TILT) -> torch.Tensor:
    """1.0 while the robot is tilted past ``max_tilt`` (use a negative weight)."""
    return 1.0 - upright_mask(env, max_tilt)


def base_height_exp(
    env: ManagerBasedRLEnv, target_height: float, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """exp(-(h - target)^2 / std^2) for the base height on flat ground: a sharp peak at the exact target height."""
    asset: Articulation = env.scene[asset_cfg.name]
    err = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - target_height
    return torch.exp(-torch.square(err) / std**2)


def leg_symmetry_l2(
    env: ManagerBasedRLEnv, left_cfg: SceneEntityCfg, right_cfg: SceneEntityCfg, max_tilt: float = UPRIGHT_TILT
) -> torch.Tensor:
    """Penalize left/right leg asymmetry while upright.

    Left and right joints share the same axes in the URDF, so equal joint values give a mirror-symmetric pose. On
    flat ground the robot never needs different leg poses (turning is done by the wheels). Off while fallen, since
    getting up from a side fall may need asymmetric legs. ``left_cfg``/``right_cfg``: matching joints, same order.
    """
    asset: Articulation = env.scene[left_cfg.name]
    q = asset.data.joint_pos.torch
    diff = torch.sum(torch.square(q[:, left_cfg.joint_ids] - q[:, right_cfg.joint_ids]), dim=1)
    return diff * upright_mask(env, max_tilt)


def leg_deviation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, max_tilt: float = UPRIGHT_TILT) -> torch.Tensor:
    """|q - q_nominal| of the selected joints, while upright only."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = asset.data.joint_pos.torch[:, ids] - asset.data.default_joint_pos.torch[:, ids]
    return torch.sum(torch.abs(dev), dim=1) * upright_mask(env, max_tilt)


"""
Command tracking (upright only).
"""


def track_lin_vel_xy_upright_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    max_tilt: float = UPRIGHT_TILT,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Built-in xy velocity tracking, paid only while upright."""
    return track_lin_vel_xy_exp(env, std, command_name, asset_cfg) * upright_mask(env, max_tilt, asset_cfg.name)


def track_ang_vel_z_upright_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    max_tilt: float = UPRIGHT_TILT,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Built-in yaw-rate tracking, paid only while upright."""
    return track_ang_vel_z_exp(env, std, command_name, asset_cfg) * upright_mask(env, max_tilt, asset_cfg.name)


"""
Phone (body) stability, upright only.
"""


def base_lin_vel_z_l2(
    env: ManagerBasedRLEnv, max_tilt: float = UPRIGHT_TILT, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Vertical body speed squared: the phone must not bob up and down."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b.torch[:, 2]) * upright_mask(env, max_tilt, asset_cfg.name)


def base_ang_vel_xy_l2(
    env: ManagerBasedRLEnv, max_tilt: float = UPRIGHT_TILT, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Roll and pitch rate squared: the phone camera must not shake or nod."""
    asset: Articulation = env.scene[asset_cfg.name]
    w = asset.data.root_ang_vel_b.torch[:, :2]
    return torch.sum(torch.square(w), dim=1) * upright_mask(env, max_tilt, asset_cfg.name)


def base_lin_acc_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, max_tilt: float = UPRIGHT_TILT) -> torch.Tensor:
    """Norm of the body's linear acceleration [m/s^2]: smooth starts and stops, no jolts to the phone."""
    asset: Articulation = env.scene[asset_cfg.name]
    acc = torch.linalg.norm(asset.data.body_lin_acc_w.torch[:, asset_cfg.body_ids, :], dim=-1).sum(dim=1)
    return acc * upright_mask(env, max_tilt, asset_cfg.name)


"""
Standing quietly and keeping the wheels down (upright only).
"""


def stand_still_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.05,
    max_tilt: float = UPRIGHT_TILT,
) -> torch.Tensor:
    """Joint motion while the velocity command is (near) zero and the robot is upright: no creep, no jitter."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    still = (torch.linalg.norm(cmd, dim=1) < threshold).float()
    motion = torch.sum(torch.square(asset.data.joint_vel.torch[:, asset_cfg.joint_ids]), dim=1)
    return motion * still * upright_mask(env, max_tilt, asset_cfg.name)


def wheel_lift(
    env: ManagerBasedRLEnv,
    wheel_radius: float,
    deadband: float = 0.005,
    max_tilt: float = UPRIGHT_TILT,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Height of each axle above ``wheel_radius + deadband`` [m] while upright: no hopping, no one-wheel turns."""
    asset: Articulation = env.scene[asset_cfg.name]
    axle_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    lift = torch.sum(torch.clamp(axle_z - wheel_radius - deadband, min=0.0), dim=1)
    return lift * upright_mask(env, max_tilt, asset_cfg.name)


"""
Recovery (getting up and handing over).
"""


def _base_height(env: ManagerBasedRLEnv, asset: Articulation) -> torch.Tensor:
    return asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]


def upright_height_exp(
    env: ManagerBasedRLEnv, target_height: float, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Height reward times smooth uprightness: only standing tall *on the wheels* pays, not lifting a lying body."""
    asset: Articulation = env.scene[asset_cfg.name]
    err = _base_height(env, asset) - target_height
    return torch.exp(-torch.square(err) / std**2) * upright(env, asset_cfg)


def upright_height_linear(
    env: ManagerBasedRLEnv,
    target_height: float,
    floor_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Tent-shaped height reward times smooth uprightness: 1 at ``target_height``, 0 at ``floor_height`` and below
    (and as far above the target). Unlike the sharp exp term it still has a slope at sitting/crouch heights."""
    asset: Articulation = env.scene[asset_cfg.name]
    span = max(target_height - floor_height, 1e-6)
    tent = torch.clamp(1.0 - (_base_height(env, asset) - target_height).abs() / span, min=0.0)
    return tent * upright(env, asset_cfg)


def low_base(
    env: ManagerBasedRLEnv,
    min_height: float,
    max_tilt: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """1.0 while the body is not lying (tilt < ``max_tilt``) but the base is below ``min_height``: sitting on the
    body edge. Use a negative weight; with ``min_height`` / ``max_tilt`` = the supervisor's ``fall_height`` /
    ``fall_tilt`` this is exactly what the supervisor treats as *down* while tilted less than 50 deg."""
    asset: Articulation = env.scene[asset_cfg.name]
    low = _base_height(env, asset) < min_height
    return low.float() * upright_mask(env, max_tilt, asset_cfg.name)


def stance_pose_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float, max_tilt: float = UPRIGHT_TILT
) -> torch.Tensor:
    """exp(-|q - q_nominal|^2 / std^2) of the legs while upright: finish in the stance the locomotion policy expects."""
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = asset.data.joint_pos.torch[:, ids] - asset.data.default_joint_pos.torch[:, ids]
    return torch.exp(-torch.sum(torch.square(dev), dim=1) / std**2) * upright_mask(env, max_tilt, asset_cfg.name)


def still_upright_exp(
    env: ManagerBasedRLEnv,
    ang_vel_std: float,
    lin_vel_std: float,
    max_tilt: float = UPRIGHT_TILT,
    min_height: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Come to rest once upright: exp(-|w|^2 / s_w^2 - |v_xy|^2 / s_v^2), gated by the upright mask.

    ``min_height``: pay only with the base at least this high, so resting while sitting or squatting earns nothing.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    w2 = torch.sum(torch.square(asset.data.root_ang_vel_b.torch), dim=1)
    v2 = torch.sum(torch.square(asset.data.root_lin_vel_b.torch[:, :2]), dim=1)
    still = torch.exp(-w2 / ang_vel_std**2 - v2 / lin_vel_std**2) * upright_mask(env, max_tilt, asset_cfg.name)
    if min_height is not None:
        still = still * (_base_height(env, asset) >= min_height).float()
    return still


def handover_ready(
    env: ManagerBasedRLEnv,
    leg_cfg: SceneEntityCfg,
    max_tilt: float,
    target_height: float,
    height_tol: float,
    max_ang_vel: float,
    max_leg_dev: float,
) -> torch.Tensor:
    """1.0 while the robot meets the supervisor's *ready* test (see ``wlr01.supervisor.SupervisorCfg``), else 0.

    Ready = tilt < ``max_tilt``, base height within ``height_tol`` of ``target_height``, body angular speed below
    ``max_ang_vel`` and every leg joint within ``max_leg_dev`` of the stance. The supervisor switches back to
    locomotion after this holds for 0.5 s, so paying it every step also teaches the robot to *stay* ready.
    """
    asset: Articulation = env.scene[leg_cfg.name]
    ids = leg_cfg.joint_ids
    leg_dev = (asset.data.joint_pos.torch[:, ids] - asset.data.default_joint_pos.torch[:, ids]).abs().amax(dim=1)
    ready = (
        (upright_mask(env, max_tilt, leg_cfg.name) > 0.5)
        & ((_base_height(env, asset) - target_height).abs() < height_tol)
        & (torch.linalg.norm(asset.data.root_ang_vel_b.torch, dim=1) < max_ang_vel)
        & (leg_dev < max_leg_dev)
    )
    return ready.float()


def body_slam_l2(
    env: ManagerBasedRLEnv,
    speed_limit: float,
    grace_s: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Downward body speed above ``speed_limit`` [m/s], squared: protect the phone from being slammed down.

    Off for the first ``grace_s`` of an episode, where robots dropped by the reset are still landing.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    vz = asset.data.root_lin_vel_w.torch[:, 2]
    active = (env.episode_length_buf.float() * env.step_dt > grace_s).float()
    return torch.square(torch.clamp(-vz - speed_limit, min=0.0)) * active
