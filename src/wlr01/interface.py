# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The policy input/output contract shared by the locomotion and the recovery policy.

Both policies read the **same 250 inputs** and write **6 outputs** with the same meaning, so the phone app runs
one observation pipeline and only changes which network it calls (and that network's leg action scale).

Pure Python (no torch, no Isaac Lab): the simulation configs import these numbers, the supervisor test script uses
these helpers, and the phone app should port this file line for line.

Inputs (one *frame* = 25 values, base_link frame: x forward, y left, z up):

==================  ====  ====================================================================================
term                size  meaning
==================  ====  ====================================================================================
base_ang_vel        3     gyro [rad/s]
projected_gravity   3     unit gravity direction (Core Motion ``gravity`` normalized, (0, 0, -1) when level)
velocity_commands   3     [vx m/s, vy (always 0), yaw rate rad/s]. Always 0 for the recovery policy
leg_pos             4     leg joint position minus ``NOMINAL_LEG_POS`` [rad]
leg_vel             4     leg joint speed [rad/s]
wheel_vel           2     wheel speed [rad/s]
actions             6     last *sent* targets in reference units: legs (target - nominal) / 0.25, wheels / 15
==================  ====  ====================================================================================

The policy input is the last ``HISTORY_LENGTH`` = 10 frames, laid out **term by term, oldest to newest inside each
term** (Isaac Lab's ``flatten_history_dim``): 30 x base_ang_vel, 30 x projected_gravity, 30 x velocity_commands,
40 x leg_pos, 40 x leg_vel, 20 x wheel_vel, 60 x actions = 250. After a reset the history is back-filled with the
first frame (all 10 slots equal) and the ``actions`` term is 0: exactly how every training episode starts.

Outputs (6): ``a[0:4]`` leg position offsets, ``a[4:6]`` wheel velocity targets:

* leg target = clip(nominal + leg_scale * a[0:4], LEG_TARGET_LIMITS); ``leg_scale`` is 0.25 for the locomotion
  policy and 0.75 for the recovery policy (getting up needs the full joint range).
* wheel target = clip(15 * a[4:6], +-30 rad/s) for both policies.

The ``actions`` input is in *reference* units (0.25 rad, 15 rad/s) no matter which policy produced the target, so
the history means the same thing to both networks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .robot_constants import LEG_TARGET_LIMITS, NOMINAL_LEG_POS, WHEEL_VELOCITY

##
# Layout
##

OBS_TERMS: tuple[tuple[str, int], ...] = (
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("leg_pos", 4),
    ("leg_vel", 4),
    ("wheel_vel", 2),
    ("actions", 6),
)
"""Policy observation terms in order, with their per-frame size. Must match ``ObservationsCfg.PolicyCfg``."""
FRAME_SIZE = sum(size for _, size in OBS_TERMS)  # 25
HISTORY_LENGTH = 10
NUM_OBS = FRAME_SIZE * HISTORY_LENGTH  # 250
NUM_ACTIONS = 6

##
# Action scales
##

LOCOMOTION_LEG_SCALE = 0.25  # rad per unit action
RECOVERY_LEG_SCALE = 0.75  # rad per unit action (full joint range within |a| < ~2.3)
WHEEL_SCALE = 15.0  # rad/s per unit action, both policies
LEG_REF_SCALE = LOCOMOTION_LEG_SCALE
"""Unit of the leg part of the ``actions`` input, shared by both policies."""
WHEEL_REF_SCALE = WHEEL_SCALE
"""Unit of the wheel part of the ``actions`` input, shared by both policies."""
ACTION_REF_SCALES = (LEG_REF_SCALE,) * 4 + (WHEEL_REF_SCALE,) * 2


def term_slices() -> dict[str, slice]:
    """Where each term's 10-frame block sits in the 250-input vector."""
    out, start = {}, 0
    for name, size in OBS_TERMS:
        out[name] = slice(start, start + size * HISTORY_LENGTH)
        start += size * HISTORY_LENGTH
    return out


def frame_slices() -> dict[str, slice]:
    """Where each term sits inside one 25-value frame."""
    out, start = {}, 0
    for name, size in OBS_TERMS:
        out[name] = slice(start, start + size)
        start += size
    return out


##
# Observation history (one per robot)
##


class ObservationHistory:
    """10-frame history with Isaac Lab's layout and reset semantics.

    Call :meth:`reset` at start-up and whenever the active policy changes (both policies were trained from episode
    starts with a back-filled history), then :meth:`push` one frame per control step and feed :meth:`flat` to the
    network.
    """

    def __init__(self, history_length: int = HISTORY_LENGTH) -> None:
        self.history_length = history_length
        self._frames: list[list[float]] = []

    def reset(self) -> None:
        """Forget everything; the next :meth:`push` fills all slots."""
        self._frames = []

    @property
    def empty(self) -> bool:
        return not self._frames

    def push(self, frame: Sequence[float]) -> None:
        """Append the newest frame (25 values)."""
        if len(frame) != FRAME_SIZE:
            raise ValueError(f"frame has {len(frame)} values, expected {FRAME_SIZE}")
        frame = [float(v) for v in frame]
        if not self._frames:
            self._frames = [list(frame) for _ in range(self.history_length)]
        else:
            self._frames.pop(0)
            self._frames.append(frame)

    def flat(self) -> list[float]:
        """The 250 policy inputs: term by term, oldest to newest inside each term."""
        if not self._frames:
            raise RuntimeError("push at least one frame before reading the history")
        out: list[float] = []
        start = 0
        for _, size in OBS_TERMS:
            for frame in self._frames:
                out.extend(frame[start : start + size])
            start += size
        return out


def build_frame(
    base_ang_vel: Sequence[float],
    projected_gravity: Sequence[float],
    command: Sequence[float],
    leg_pos: Sequence[float],
    leg_vel: Sequence[float],
    wheel_vel: Sequence[float],
    last_action_ref: Sequence[float],
) -> list[float]:
    """One 25-value frame. ``leg_pos`` is absolute [rad]: the nominal stance is subtracted here."""
    rel = [q - q0 for q, q0 in zip(leg_pos, NOMINAL_LEG_POS, strict=True)]
    frame = [*base_ang_vel, *projected_gravity, *command, *rel, *leg_vel, *wheel_vel, *last_action_ref]
    if len(frame) != FRAME_SIZE:
        raise ValueError(f"frame has {len(frame)} values, expected {FRAME_SIZE}")
    return [float(v) for v in frame]


##
# Actions -> joint targets
##


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def actions_to_targets(action: Sequence[float], leg_scale: float) -> tuple[list[float], list[float], list[float]]:
    """Turn one policy output into joint targets.

    Returns ``(leg_targets_abs[4] rad, wheel_targets[2] rad/s, last_action_ref[6])``. ``last_action_ref`` is what
    goes into the ``actions`` input of the next frame. Raises ``ValueError`` on a non-finite output: the caller must
    then stop the motors (the supervisor's FAULT mode).
    """
    if len(action) != NUM_ACTIONS:
        raise ValueError(f"action has {len(action)} values, expected {NUM_ACTIONS}")
    if not all(math.isfinite(a) for a in action):
        raise ValueError("policy output is not finite")
    legs = [
        _clip(q0 + leg_scale * a, lo, hi)
        for a, q0, (lo, hi) in zip(action[0:4], NOMINAL_LEG_POS, LEG_TARGET_LIMITS, strict=True)
    ]
    wheels = [_clip(WHEEL_SCALE * a, -WHEEL_VELOCITY, WHEEL_VELOCITY) for a in action[4:6]]
    return legs, wheels, targets_to_action_ref(legs, wheels)


def targets_to_action_ref(leg_targets_abs: Sequence[float], wheel_targets: Sequence[float]) -> list[float]:
    """Targets that were actually sent -> the ``actions`` input (reference units, independent of the policy)."""
    legs = [(q - q0) / LEG_REF_SCALE for q, q0 in zip(leg_targets_abs, NOMINAL_LEG_POS, strict=True)]
    wheels = [w / WHEEL_REF_SCALE for w in wheel_targets]
    return legs + wheels
