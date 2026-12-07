# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Switching between the locomotion and the recovery policy.

A small, deterministic state machine. It runs on the phone every control step (100 Hz), *before* the policy, and
decides which policy (if any) drives the motors. Pure Python so it can be unit-tested and ported 1:1; the
simulation test (``scripts/supervisor_play.py``) runs this exact class.

Modes:

* ``LOCOMOTION``: the locomotion policy balances and drives.
* ``RECOVERY``: the recovery policy gets the robot back onto its wheels. The drive command is forced to zero.
* ``LIMP``: no policy. Servos torque-off (simulation: targets follow the current pose), wheels commanded to 0.
  Entered when a fall is detected with get-up disabled, when recovery times out, or at start-up.
* ``FAULT``: like LIMP, but latched until :meth:`Supervisor.reset`: bad/stale sensors or a non-finite policy output.

Transitions (all thresholds in :class:`SupervisorCfg`):

* LOCOMOTION -> RECOVERY: *down* for ``fall_hold_s`` (0.3 s). Down = tilt > ``fall_tilt`` (50 deg) **or** estimated
  base height < ``fall_height`` (9 cm): the second catches a robot *sitting* on the edge of its body with both
  wheels on the ground (tilt 30-65 deg, base 6-8 cm), which the tilt alone misses below 50 deg. If get-up is
  disabled or the attempt budget is used up: -> LIMP instead.
* RECOVERY -> LOCOMOTION: *ready* (tilt < 15 deg, estimated height within 2 cm of 0.157 m, gyro < 0.5 rad/s, every
  leg joint within 0.3 rad of the stance) continuously for ``ready_hold_s`` (0.5 s).
* RECOVERY -> LIMP: no success within ``recovery_timeout_s`` (8 s, the recovery training episode length).
* LIMP -> LOCOMOTION: ready for ``ready_hold_s`` (someone stood it up by hand, or it is upright at start-up).
* LIMP -> RECOVERY: not ready (lying, sitting, crouched, ...), get-up allowed, attempts left, after
  ``limp_retry_s`` in LIMP.
* any -> FAULT: non-finite or stale sensor data, or :meth:`report_fault` (e.g. non-finite policy output).

The two tilt thresholds (50 deg out, 15 deg back) and the hold timers give hysteresis: the policies cannot flicker.
After entering LOCOMOTION the velocity command is held at zero for ``command_hold_s`` and then ramped in over
``command_ramp_s`` (:attr:`Supervisor.command_scale`), so a robot that just stood up first settles.

Whenever :attr:`Supervisor.changed` is True the caller must reset the observation history
(:class:`wlr01.interface.ObservationHistory`), because both policies were trained from episode starts with a
back-filled history and zero last action.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass

from .interface import LOCOMOTION_LEG_SCALE, RECOVERY_LEG_SCALE
from .robot_constants import NOMINAL_BASE_HEIGHT, NOMINAL_LEG_POS, SHIN_LENGTH, THIGH_LENGTH, WHEEL_RADIUS

HIP_Y = 0.0628
KNEE_Y = 0.0246
WHEEL_Y = 0.0011
"""Lateral joint offsets from the URDF (left side; the right side is mirrored)."""


class Mode(enum.Enum):
    LIMP = "limp"
    LOCOMOTION = "locomotion"
    RECOVERY = "recovery"
    FAULT = "fault"


@dataclass
class SupervisorCfg:
    """Switching thresholds. The recovery task's success reward uses the same *ready* numbers."""

    allow_get_up: bool = True
    """False: a fall goes to LIMP (use this until the recovery policy has been tested on the bench)."""
    fall_tilt: float = math.radians(50.0)
    fall_height: float = 0.09
    """m. Estimated base height below this also counts as down: sitting on the body edge is 0.06-0.08 m, the
    deepest crouch on the wheels 0.10 m, the stance 0.157 m. Also the locomotion task's ``base_too_low``."""
    fall_hold_s: float = 0.3
    ready_tilt: float = math.radians(15.0)
    ready_height_tol: float = 0.02  # m
    ready_ang_vel: float = 0.5  # rad/s, norm of the body angular velocity
    ready_leg_dev: float = 0.3  # rad, largest |q - nominal| over the four leg joints
    ready_hold_s: float = 0.5
    recovery_timeout_s: float = 8.0
    max_recovery_attempts: int = 3
    """Consecutive attempts without reaching LOCOMOTION; then stay LIMP and set ``needs_help``."""
    limp_retry_s: float = 2.0
    command_hold_s: float = 1.0
    command_ramp_s: float = 0.5
    sensor_timeout_s: float = 0.05  # s; older IMU / joint data -> FAULT


##
# Geometry helpers
##


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def tilt_angle(projected_gravity: Sequence[float]) -> float:
    """Angle between the body z axis and world up [rad]: 0 upright, pi/2 on its side or face, pi upside down."""
    n = _norm(projected_gravity)
    if not math.isfinite(n) or n < 1e-6:
        return math.nan
    c = -projected_gravity[2] / n
    return math.acos(max(-1.0, min(1.0, c)))


def axle_positions(leg_pos: Sequence[float]) -> list[tuple[float, float, float]]:
    """Wheel axle positions in base_link from the four leg angles (planar serial leg, URDF geometry)."""
    out = []
    for side, (q_hip, q_knee) in ((1.0, leg_pos[0:2]), (-1.0, leg_pos[2:4])):
        shin = q_hip - q_knee  # knee axis is -Y, so the shin's absolute angle about +Y is hip - knee
        x = -THIGH_LENGTH * math.sin(q_hip) - SHIN_LENGTH * math.sin(shin)
        z = -THIGH_LENGTH * math.cos(q_hip) - SHIN_LENGTH * math.cos(shin)
        out.append((x, side * (HIP_Y + KNEE_Y + WHEEL_Y), z))
    return out


def estimate_base_height(leg_pos: Sequence[float], projected_gravity: Sequence[float]) -> float:
    """base_link height above flat ground, assuming both wheels touch it [m]. NaN for unusable gravity."""
    n = _norm(projected_gravity)
    if not math.isfinite(n) or n < 1e-6:
        return math.nan
    down = [g / n for g in projected_gravity]  # unit gravity in base_link
    # axle height above the base = -(down . p); base height = r + (down . p), averaged over both wheels
    heights = [WHEEL_RADIUS + sum(d * p for d, p in zip(down, axle, strict=True)) for axle in axle_positions(leg_pos)]
    return 0.5 * (heights[0] + heights[1])


def is_down(tilt: float, height: float, cfg: SupervisorCfg) -> bool:
    """Fallen (tilted past ``fall_tilt``) or sitting/slumped (estimated base height below ``fall_height``)."""
    return tilt > cfg.fall_tilt or height < cfg.fall_height


##
# State machine
##


class Supervisor:
    """Per-robot policy switch. Call :meth:`update` once per control step, before running a policy."""

    def __init__(self, cfg: SupervisorCfg | None = None) -> None:
        self.cfg = cfg or SupervisorCfg()
        self.reset()

    # -- lifecycle

    def reset(self, mode: Mode = Mode.LIMP) -> None:
        """Start (or restart after a FAULT).

        ``LIMP`` (default, safest): the first update decides: LOCOMOTION once ready for ``ready_hold_s``, otherwise
        straight into RECOVERY (if allowed). ``LOCOMOTION``: start balancing at once, e.g. the user holds the robot
        upright and presses "start"; a robot that is in fact lying is handed to recovery after ``fall_hold_s``.
        """
        if mode not in (Mode.LIMP, Mode.LOCOMOTION):
            raise ValueError(f"can only start in LIMP or LOCOMOTION, not {mode}")
        self.mode = Mode.LIMP
        self.previous_mode = Mode.LIMP
        self.changed = True  # the caller starts with an empty history anyway
        self.time_in_mode = self.cfg.limp_retry_s  # act on the first update, don't wait in LIMP
        self.attempts = 0
        self.needs_help = False
        self.fault_reason: str | None = None
        self.transitions = 0
        self._fall_timer = 0.0
        self._ready_timer = 0.0
        self.tilt = math.nan
        self.height = math.nan
        self.ready = False
        self.down = False
        if mode is Mode.LOCOMOTION:
            self.mode = Mode.LOCOMOTION
            self.time_in_mode = 0.0

    def report_fault(self, reason: str) -> None:
        """Latch FAULT (for example: the policy produced NaN, the ESP32 link dropped)."""
        self.fault_reason = reason
        self._enter(Mode.FAULT)

    # -- outputs

    @property
    def leg_scale(self) -> float | None:
        """Leg action scale of the active policy; None when no policy should run."""
        if self.mode is Mode.LOCOMOTION:
            return LOCOMOTION_LEG_SCALE
        if self.mode is Mode.RECOVERY:
            return RECOVERY_LEG_SCALE
        return None

    @property
    def command_scale(self) -> float:
        """Multiply the user's velocity command by this (0 outside LOCOMOTION and right after entering it)."""
        if self.mode is not Mode.LOCOMOTION:
            return 0.0
        t = self.time_in_mode - self.cfg.command_hold_s
        if t <= 0.0:
            return 0.0
        if self.cfg.command_ramp_s <= 0.0:
            return 1.0
        return min(1.0, t / self.cfg.command_ramp_s)

    # -- step

    def update(
        self,
        dt: float,
        projected_gravity: Sequence[float],
        base_ang_vel: Sequence[float],
        leg_pos: Sequence[float],
        sensor_age: float = 0.0,
    ) -> Mode:
        """Advance by ``dt`` [s] with the newest sensor data; returns the mode to run this step.

        ``leg_pos`` is absolute [rad] in LEG_JOINTS order. ``sensor_age`` is the age of the oldest input [s].
        """
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be a positive finite number, got {dt}")
        self.changed = False
        if self.mode is Mode.FAULT:
            return self.mode

        values = [*projected_gravity, *base_ang_vel, *leg_pos]
        if len(projected_gravity) != 3 or len(base_ang_vel) != 3 or len(leg_pos) != 4:
            self.report_fault("sensor vector has the wrong length")
            return self.mode
        if not all(math.isfinite(v) for v in values) or not math.isfinite(sensor_age):
            self.report_fault("non-finite sensor data")
            return self.mode
        if sensor_age > self.cfg.sensor_timeout_s:
            self.report_fault(f"stale sensor data ({sensor_age * 1000:.0f} ms)")
            return self.mode
        g_norm = _norm(projected_gravity)
        if not 0.5 < g_norm < 1.5:  # unit vector expected; far off = free fall or a broken IMU stream
            self.report_fault(f"gravity vector norm {g_norm:.2f}")
            return self.mode

        cfg = self.cfg
        self.tilt = tilt_angle(projected_gravity)
        self.height = estimate_base_height(leg_pos, projected_gravity)
        leg_dev = max(abs(q - q0) for q, q0 in zip(leg_pos, NOMINAL_LEG_POS, strict=True))
        self.ready = (
            self.tilt < cfg.ready_tilt
            and abs(self.height - NOMINAL_BASE_HEIGHT) < cfg.ready_height_tol
            and _norm(base_ang_vel) < cfg.ready_ang_vel
            and leg_dev < cfg.ready_leg_dev
        )

        self.down = is_down(self.tilt, self.height, cfg)

        self.time_in_mode += dt
        self._fall_timer = self._fall_timer + dt if self.down else 0.0
        self._ready_timer = self._ready_timer + dt if self.ready else 0.0

        if self.mode is Mode.LOCOMOTION:
            if self._fall_timer >= cfg.fall_hold_s:
                self._start_recovery()
        elif self.mode is Mode.RECOVERY:
            if self._ready_timer >= cfg.ready_hold_s:
                self._enter(Mode.LOCOMOTION)
            elif self.time_in_mode >= cfg.recovery_timeout_s:
                self._enter(Mode.LIMP)
        elif self.mode is Mode.LIMP:
            if self._ready_timer >= cfg.ready_hold_s:
                self._enter(Mode.LOCOMOTION)
            elif not self.ready and self.time_in_mode >= cfg.limp_retry_s:
                self._start_recovery()
        return self.mode

    # -- internals

    def _start_recovery(self) -> None:
        if self.cfg.allow_get_up and self.attempts < self.cfg.max_recovery_attempts:
            self.attempts += 1
            self._enter(Mode.RECOVERY)
        else:
            self.needs_help = self.cfg.allow_get_up  # attempts used up: a person has to help
            self._enter(Mode.LIMP)

    def _enter(self, mode: Mode) -> None:
        if mode is self.mode:
            return
        self.previous_mode = self.mode
        self.mode = mode
        self.changed = True
        self.transitions += 1
        self.time_in_mode = 0.0
        self._fall_timer = 0.0
        self._ready_timer = 0.0
        if mode is Mode.LOCOMOTION:
            self.attempts = 0
            self.needs_help = False
