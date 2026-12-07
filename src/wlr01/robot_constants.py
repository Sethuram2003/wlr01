# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""WLR-01 v5.1 numbers shared by the simulation, the policy interface and the supervisor.

Pure Python (no Isaac Lab, no torch), so the same values can be imported by unit tests and copied 1:1 into the
phone app. Keep in sync with ``wlr01_description`` / ``make_urdf_v5.py``. Values marked [I] are estimates.
"""

from __future__ import annotations

##
# Joints (policy / firmware order)
##

LEG_JOINTS = ["left_hip_joint", "left_knee_joint", "right_hip_joint", "right_knee_joint"]
"""Leg joints in policy / servo-ID order (IDs 1-4)."""
WHEEL_JOINTS = ["left_wheel_joint", "right_wheel_joint"]
"""Wheel joints in policy order."""

##
# Geometry and nominal stance
##

NOMINAL_HIP = 0.8278  # rad, 47.43 deg: wheel under the hip, hip-to-axle 115 mm
NOMINAL_KNEE = 1.6556  # rad, 94.86 deg
NOMINAL_LEG_POS = (NOMINAL_HIP, NOMINAL_KNEE, NOMINAL_HIP, NOMINAL_KNEE)
"""Nominal stance in LEG_JOINTS order. This is the action offset and the zero of the ``leg_pos`` input."""
NOMINAL_BASE_HEIGHT = 0.157  # m, base_link above the ground in the nominal stance
WHEEL_RADIUS = 0.042  # m
HALF_TRACK = 0.0885  # m, wheel centre to the robot centre line
THIGH_LENGTH = 0.085  # m, hip axis -> knee axis
SHIN_LENGTH = 0.085  # m, knee axis -> wheel axle

BODY_HULL_XZ = ((-0.060, -0.045), (0.043, -0.045), (0.043, 0.040), (-0.043, 0.040), (-0.060, 0.001))
"""Outline of the body's lower collision boxes (main box + rear servo bay) in base_link x-z [m]. The body rests on
the ground through these points; ``BODY_HULL_XZ[0..1]`` z = -0.045 is the bottom face."""
BODY_HALF_WIDTH = 0.066  # m, half the main body box width (y)
BODY_ON_GROUND_HEIGHT = 0.045  # m, base_link height when the upright body lies flat on its bottom face

##
# Joint limits (URDF) and the soft limits used for action clipping
##

HIP_LIMITS = (-0.7854, 2.5307)  # rad
KNEE_LIMITS = (0.0, 2.4435)  # rad
SOFT_JOINT_POS_LIMIT_FACTOR = 0.95
"""Same factor as ``ArticulationCfg.soft_joint_pos_limit_factor``: the range shrinks about its middle."""


def soft_limits(limits: tuple[float, float], factor: float = SOFT_JOINT_POS_LIMIT_FACTOR) -> tuple[float, float]:
    """Isaac Lab's soft limit: ``mean -/+ 0.5 * range * factor``."""
    mean = 0.5 * (limits[0] + limits[1])
    half = 0.5 * (limits[1] - limits[0]) * factor
    return (mean - half, mean + half)


HIP_TARGET_LIMITS = soft_limits(HIP_LIMITS)  # (-0.7025, 2.4478) rad
KNEE_TARGET_LIMITS = soft_limits(KNEE_LIMITS)  # (0.0611, 2.3824) rad
LEG_TARGET_LIMITS = (HIP_TARGET_LIMITS, KNEE_TARGET_LIMITS, HIP_TARGET_LIMITS, KNEE_TARGET_LIMITS)
"""Absolute position-target clip per leg joint (LEG_JOINTS order), in simulation and on the robot."""

##
# Actuators
##

# ST3215 at 12 V: 2.94 Nm stall, 45 rpm no load. The servo's own ~2 A protection may cap the torque lower [I].
SERVO_EFFORT = 2.94  # N m
SERVO_VELOCITY = 4.71  # rad/s
# GM5208 + SimpleFOC Mini at 12 V [I]: KV and phase resistance are unpublished; measure with find_kv_rating.
WHEEL_EFFORT = 0.15  # N m
WHEEL_VELOCITY = 30.0  # rad/s (no-load speed used by the DC-motor torque-speed curve; also the target clip)
