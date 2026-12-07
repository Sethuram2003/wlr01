# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom event terms for the WLR-01 tasks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from wlr01.robot_constants import (
    BODY_HALF_WIDTH,
    BODY_HULL_XZ,
    HALF_TRACK,
    SHIN_LENGTH,
    THIGH_LENGTH,
    WHEEL_RADIUS,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv

RECOVERY_START_MODES = ("lying", "side", "tipping", "standing", "sitting", "crouched")
"""Start states of :func:`reset_recovery_start`."""


def _axle_offsets_b(q_legs: torch.Tensor) -> torch.Tensor:
    """Axle positions in base_link, shape (n, 2, 3), from leg angles (n, 4) in LEG_JOINTS order."""
    out = []
    for side, (ih, ik) in ((1.0, (0, 1)), (-1.0, (2, 3))):
        qh, qk = q_legs[:, ih], q_legs[:, ik]
        shin = qh - qk  # knee axis is -Y: the shin's absolute angle about +Y is hip - knee
        x = -THIGH_LENGTH * torch.sin(qh) - SHIN_LENGTH * torch.sin(shin)
        z = -THIGH_LENGTH * torch.cos(qh) - SHIN_LENGTH * torch.cos(shin)
        out.append(torch.stack([x, torch.full_like(x, side * HALF_TRACK), z], dim=-1))
    return torch.stack(out, dim=1)


def _body_hull_b(device: torch.device | str) -> torch.Tensor:
    """Corners of the body's lower collision hull in base_link, shape (10, 3)."""
    pts = [(x, y, z) for x, z in BODY_HULL_XZ for y in (-BODY_HALF_WIDTH, BODY_HALF_WIDTH)]
    return torch.tensor(pts, device=device)


def reset_recovery_start(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    leg_cfg: SceneEntityCfg,
    mode_weights: dict[str, float],
    probability: float = 1.0,
    lying_tilt: tuple[float, float] = (1.2, 1.75),
    tipping_tilt: tuple[float, float] = (0.5, 1.1),
    tipping_rate: tuple[float, float] = (0.3, 2.5),
    standing_tilt: float = 0.25,
    sitting_tilt: tuple[float, float] = (0.35, 1.1),
    crouch_knee: tuple[float, float] = (1.9, 2.38),
    crouch_hip_spread: float = 0.6,
    stance_leg_share: float = 0.4,
    leg_noise: float = 0.15,
    drop_height: float = 0.25,
    xy_range: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Put the resetting robots into the states the recovery policy must handle. Run after the normal reset terms.

    Every chosen robot (a ``probability`` share of ``env_ids``) gets one start mode, drawn with ``mode_weights``:

    * ``lying``: tipped forward or backward by ``lying_tilt`` [rad] (phone face-down / face-up), dropped from
      ``drop_height`` so it settles into a physical resting pose in the first few steps.
    * ``side``: the same, onto the left or right side (may be impossible to recover: there is no hip-roll joint).
    * ``tipping``: mid-fall, as the supervisor hands over from locomotion: wheels on the ground, body tilted by
      ``tipping_tilt`` forward or backward and rotating further at ``tipping_rate`` [rad/s].
    * ``standing``: nearly upright on its wheels (tilt < ``standing_tilt``): the robot must just settle and hold.
      Covers a hand-over of a robot that turns out not to have fallen.
    * ``sitting``: resting on the edge of its body *and* both wheels, leaning ``sitting_tilt`` [rad] forward or
      backward (statically stable: it stays there unless the policy stands up). Legs crouched or anywhere in their
      range. Placed with the lowest of body and tyres on the floor, at rest; it settles into the sitting pose.
    * ``crouched``: upright on its wheels in a deep squat (knee ``crouch_knee``, base 10-14 cm instead of 15.7 cm):
      it must rise to the stance height, not stay low.

    Legs: lying/side robots get the stance (+- ``leg_noise``) with probability ``stance_leg_share`` (it fell while
    balancing) and a uniformly random pose inside the soft limits otherwise; tipping/standing robots get the stance
    +- ``leg_noise``. Crouched robots, and 70 % of the sitting ones (the rest: random), get a squat: knee in
    ``crouch_knee``, hip = knee / 2 (axle under the hip) +- 0.1, or +- ``crouch_hip_spread`` when sitting (wheels
    ahead of or behind the body). Robots on the ground are placed from the leg kinematics and the body's collision
    hull, so nothing starts inside the floor. ``drop_height`` 0.25 m clears the robot's largest reach from base_link
    (~0.24 m) in any orientation.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    dev = asset.device
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.scene.num_envs, device=dev)
    if probability < 1.0:
        env_ids = env_ids[torch.rand(len(env_ids), device=dev) < probability]
    n = len(env_ids)
    if n == 0:
        return

    unknown = set(mode_weights) - set(RECOVERY_START_MODES)
    if unknown:
        raise ValueError(f"reset_recovery_start: unknown modes {sorted(unknown)}; use {RECOVERY_START_MODES}")
    weights = torch.tensor([float(mode_weights.get(m, 0.0)) for m in RECOVERY_START_MODES], device=dev)
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("reset_recovery_start: mode_weights must be >= 0 and not all zero")
    mode = torch.multinomial(weights / weights.sum(), n, replacement=True)
    lying, side, tipping, standing, sitting, crouched = (mode == i for i in range(len(RECOVERY_START_MODES)))
    on_wheels = tipping | standing | crouched  # placed exactly on the tyres

    def u(lo: float, hi: float) -> torch.Tensor:
        return math_utils.sample_uniform(lo, hi, (n,), dev)

    sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)

    # -- orientation: one big tilt axis per mode, small tilt about the other
    big = torch.zeros(n, device=dev)
    big = torch.where(lying | side, u(*lying_tilt), big)
    big = torch.where(tipping, u(*tipping_tilt), big)
    big = torch.where(standing | crouched, u(-standing_tilt, standing_tilt), big)
    big = torch.where(sitting, u(*sitting_tilt), big) * sign
    small = torch.where(on_wheels | sitting, u(-0.1, 0.1), u(-0.3, 0.3))
    roll = torch.where(side, big, small)
    pitch = torch.where(side, small, big)
    yaw = u(-math.pi, math.pi)
    quat = math_utils.quat_mul(
        asset.data.default_root_pose.torch[env_ids, 3:7], math_utils.quat_from_euler_xyz(roll, pitch, yaw)
    )

    # -- legs
    leg_ids = leg_cfg.joint_ids
    limits = asset.data.soft_joint_pos_limits.torch[env_ids][:, leg_ids]
    q_nom = asset.data.default_joint_pos.torch[env_ids][:, leg_ids]
    q_stance = q_nom + math_utils.sample_uniform(-leg_noise, leg_noise, q_nom.shape, dev)
    q_random = limits[..., 0] + torch.rand(q_nom.shape, device=dev) * (limits[..., 1] - limits[..., 0])
    use_stance = tipping | standing | ((lying | side) & (torch.rand(n, device=dev) < stance_leg_share))
    q = torch.where(use_stance.unsqueeze(-1), q_stance, q_random)
    # crouched legs: the same squat on both sides (+- leg_noise / 3), wheels moved fore/aft by the hip
    knee = u(*crouch_knee)
    hip = 0.5 * knee + torch.where(sitting, u(-crouch_hip_spread, crouch_hip_spread), u(-0.1, 0.1))
    q_crouch = torch.stack([hip, knee, hip, knee], dim=-1)
    q_crouch += math_utils.sample_uniform(-leg_noise / 3, leg_noise / 3, q_crouch.shape, dev)
    use_crouch = crouched | (sitting & (torch.rand(n, device=dev) < 0.7))
    q = torch.where(use_crouch.unsqueeze(-1), q_crouch, q)
    q = torch.clamp(q, limits[..., 0], limits[..., 1])

    # -- position: dropped when lying / side; otherwise the lowest of body and tyres just touches the floor (exactly
    #    on the wheels when tipping / standing / crouched; a sitting robot then tips onto its other contact and rests)
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, 0:2] += math_utils.sample_uniform(-xy_range, xy_range, (n, 2), dev)
    axle_w = math_utils.quat_apply(quat.unsqueeze(1).expand(-1, 2, -1), _axle_offsets_b(q))  # (n, 2, 3)
    wheel_z = WHEEL_RADIUS - axle_w[..., 2].min(dim=1).values  # base height that puts the lower tyre on z = 0
    hull = _body_hull_b(dev).unsqueeze(0).expand(n, -1, -1)
    body_z = -math_utils.quat_apply(quat.unsqueeze(1).expand(-1, hull.shape[1], -1), hull)[..., 2].min(dim=1).values
    # (base height that puts the lowest body corner on z = 0)
    # (the max also keeps a steeply tipped body from starting inside the floor)
    on_ground_z = torch.maximum(wheel_z, body_z) + 0.003
    pos[:, 2] += torch.where(on_wheels | sitting, on_ground_z, torch.full_like(wheel_z, drop_height))

    # -- velocity: tipping robots already rotate about the wheel axle, further into the fall
    vel = torch.zeros(n, 6, device=dev)
    rate = u(*tipping_rate) * sign * tipping.float()
    omega_w = math_utils.quat_apply(quat, torch.stack([torch.zeros_like(rate), rate, torch.zeros_like(rate)], -1))
    axle_mid_w = axle_w.mean(dim=1)
    vel[:, 3:6] = omega_w
    vel[:, 0:3] = torch.linalg.cross(omega_w, -axle_mid_w)  # v = w x (base - axle): wheels stay put
    standing_f = standing.float().unsqueeze(-1)
    vel[:, 0:3] += standing_f * math_utils.quat_apply(
        quat, torch.stack([u(-0.2, 0.2), torch.zeros(n, device=dev), torch.zeros(n, device=dev)], -1)
    )
    vel[:, 3:6] += standing_f * torch.stack([u(-0.2, 0.2), u(-0.5, 0.5), u(-0.3, 0.3)], -1)

    asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
    asset.write_joint_position_to_sim_index(position=q, joint_ids=leg_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=leg_ids, env_ids=env_ids)
