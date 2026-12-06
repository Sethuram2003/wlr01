# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""WLR-01 v5.1 wheel-legged robot: articulation and actuator configuration.

Robot (from ``wlr01_description``, generated from the Fusion v5.1 model):

* serial legs: hip ST3215 -> thigh 85 mm -> knee ST3215 -> shin 85 mm -> GM5208 wheel (r 42 mm)
* 6 joints, policy order: left hip, left knee, right hip, right knee, left wheel, right wheel
* total mass 1.556 kg, CoG 72.9 mm above the axle in the nominal stance
* ``base_link`` = midpoint of the hip axes, 0.157 m above the ground in the nominal stance
* q = 0 is "both legs straight down"; nominal stance hip 0.8278 rad, knee 1.6556 rad
* signs: +hip swings the thigh back, +knee folds the shin, +wheel rolls the robot forward

Values marked [I] are estimates; replace them with bench identification (see the README).

By default the robot is spawned from the packaged URDF (``data/robots/wlr01/urdf/wlr01_isaac.urdf``). Set the
environment variable ``WLR01_USD`` to the absolute path of an already-converted USD (for example
``~/custom_robot_ws/src/wlr01_description/urdf/wlr01_isaac/wlr01_isaac.usda``) to spawn that instead.
"""

from __future__ import annotations

import os

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from . import WLR01_ASSETS_DIR

##
# Robot constants (keep in sync with wlr01_description / make_urdf_v5.py)
##

WLR01_URDF_PATH = WLR01_ASSETS_DIR / "robots" / "wlr01" / "urdf" / "wlr01_isaac.urdf"

LEG_JOINTS = ["left_hip_joint", "left_knee_joint", "right_hip_joint", "right_knee_joint"]
"""Leg joints in policy / servo-ID order (IDs 1-4)."""
WHEEL_JOINTS = ["left_wheel_joint", "right_wheel_joint"]
"""Wheel joints in policy order."""

NOMINAL_HIP = 0.8278  # rad, 47.43 deg: wheel under the hip, hip-to-axle 115 mm
NOMINAL_KNEE = 1.6556  # rad, 94.86 deg
NOMINAL_BASE_HEIGHT = 0.157  # m, base_link above the ground in the nominal stance
WHEEL_RADIUS = 0.042  # m
HALF_TRACK = 0.0885  # m, wheel centre to the robot centre line

# ST3215 at 12 V: 2.94 Nm stall, 45 rpm no load. The servo's own ~2 A protection may cap the torque lower [I].
SERVO_EFFORT = 2.94  # N m
SERVO_VELOCITY = 4.71  # rad/s
# GM5208 + SimpleFOC Mini at 12 V [I]: KV and phase resistance are unpublished; measure with find_kv_rating.
WHEEL_EFFORT = 0.15  # N m
WHEEL_VELOCITY = 30.0  # rad/s (no-load speed used by the DC-motor torque-speed curve)


def _spawn_cfg() -> sim_utils.SpawnerCfg:
    """URDF spawner by default; a pre-converted USD if ``WLR01_USD`` is set."""
    articulation_props = [
        # self-collision off: the CAD joint limits already keep the legs clear of the body
        PhysxArticulationCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=1
        ),
        NewtonArticulationCfg(self_collision_enabled=False),
    ]
    usd_path = os.environ.get("WLR01_USD")
    if usd_path:
        return sim_utils.UsdFileCfg(
            usd_path=os.path.expanduser(usd_path),
            activate_contact_sensors=False,
            articulation_props=articulation_props,
        )
    return sim_utils.UrdfFileCfg(
        asset_path=str(WLR01_URDF_PATH),
        fix_base=False,
        # folds the 12 fixed sensor frames (phone, IMU, cameras, LiDAR) into base_link -> 7 rigid bodies
        merge_fixed_joints=True,
        # collisions come from the URDF primitives (boxes + wheel cylinders), never from the visual meshes
        collision_from_visuals=False,
        self_collision=False,
        # gains are owned by the explicit actuator models below, so the USD drives carry zero gains
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        articulation_props=articulation_props,
    )


WLR01_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=_spawn_cfg(),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, NOMINAL_BASE_HEIGHT + 0.005),  # 5 mm drop so the tyres never start inside the ground
        joint_pos={
            ".*_hip_joint": NOMINAL_HIP,
            ".*_knee_joint": NOMINAL_KNEE,
            ".*_wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        # ST3215 bus servos: position-controlled by their own PID. Modelled as a delayed PD with torque clipping.
        # delay 1-4 physics steps (2-8 ms) covers the 500 Hz bus cycle + phone->ESP32 UDP jitter.
        # stiffness/damping/armature/friction are [I]: identify on the bench (step response of one servo).
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_knee_joint"],
            stiffness=12.0,  # N m/rad: 0.25 rad error saturates at 2.94 N m
            damping=0.4,  # N m s/rad
            armature=0.01,  # kg m^2: rotor inertia reflected through the ~1:345 gearbox [I]
            friction=0.03,  # N m: gearbox static friction [I]
            actuator_effort_limit=SERVO_EFFORT,
            actuator_velocity_limit=SERVO_VELOCITY,
            min_delay=1,
            max_delay=4,
        ),
        # GM5208 gimbal motors in SimpleFOC velocity mode: PD on velocity only (stiffness 0), with the
        # DC-motor torque-speed curve (torque falls to 0 at WHEEL_VELOCITY).
        "wheels": DCMotorCfg(
            joint_names_expr=[".*_wheel_joint"],
            stiffness=0.0,
            damping=0.03,  # N m s/rad: 5 rad/s error saturates at 0.15 N m [I]
            saturation_effort=WHEEL_EFFORT,
            actuator_effort_limit=WHEEL_EFFORT,
            actuator_velocity_limit=WHEEL_VELOCITY,
            armature=0.0,  # direct drive: the rotor is part of the wheel link inertia already
            friction=0.002,  # N m: bearing + cogging [I]
        ),
    },
)
"""WLR-01 v5.1 articulation, nominal stance, explicit actuator models."""
