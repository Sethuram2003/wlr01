# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""WLR-01 locomotion task (manager-based, flat ground): ``Wlr01-Locomotion-Robot``.

The policy keeps the two-wheeled legged robot upright at exactly its nominal height (0.157 m) with the body (and
so the phone) level and steady, and tracks a velocity command:

* forward / backward: ``lin_vel_x`` in the base frame [m/s]
* left / right: ``ang_vel_z`` (yaw rate) [rad/s]. A two-wheeled robot cannot move sideways, so "left/right"
  means turning on the spot or while driving. ``lin_vel_y`` is fixed to 0 and the xy tracking term
  therefore also punishes sideways sliding.
* stand: a share of the environments gets a zero command and must balance in place.

A fall (tilt > 50 deg, the supervisor's hand-over angle) **ends the episode**, so the policy learns to avoid falling
at almost any cost. Getting back up is a separate policy (``Wlr01-Recovery-Robot``, ``config/recovery``); the
phone-side supervisor (``wlr01/supervisor.py``) switches between the two.

Policy inputs are only what the real robot has: the phone IMU (angular velocity, gravity direction), the four
servo positions and speeds, the two wheel-encoder speeds, the command and the last sent targets. The critic also
sees the true base linear velocity, height and body masses (privileged, simulation only). The input/output contract
(250 inputs, 6 outputs) is shared with the recovery policy and documented in ``wlr01/interface.py``.

Actions at 100 Hz (physics 500 Hz, decimation 5), in the firmware joint order:
``[left hip, left knee, right hip, right knee]`` position offsets from the nominal stance (scale 0.25 rad), then
``[left wheel, right wheel]`` velocity targets (scale 15 rad/s). Targets are clipped to the soft joint limits and
+-30 rad/s, in simulation and on the robot.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from wlr01.assets.wlr01 import WLR01_CFG
from wlr01.interface import LEG_REF_SCALE, LOCOMOTION_LEG_SCALE, WHEEL_REF_SCALE, WHEEL_SCALE
from wlr01.robot_constants import (
    LEG_JOINTS,
    LEG_TARGET_LIMITS,
    NOMINAL_BASE_HEIGHT,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
    WHEEL_VELOCITY,
)
from wlr01.supervisor import SupervisorCfg

from ... import mdp

##
# Joint / body selections (firmware order kept with preserve_order=True)
##

LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True)
ALL_JOINTS = SceneEntityCfg("robot", joint_names=LEG_JOINTS + WHEEL_JOINTS, preserve_order=True)
BASE = SceneEntityCfg("robot", body_names="base_link")
LIMBS = SceneEntityCfg("robot", body_names=[".*_thigh_link", ".*_shin_link", ".*_wheel_link"])
WHEEL_BODIES = SceneEntityCfg("robot", body_names=["left_wheel_link", "right_wheel_link"], preserve_order=True)


##
# Robustness ranges (domain randomization). Widen these to make the policy tougher; narrow them if it stops learning.
##

FRICTION_RANGE = (0.3, 1.4)  # tyre-floor friction: wet/polished tile (0.3) ... rubber mat (1.4)
BASE_MASS_SCALE = (0.85, 1.30)  # body 0.80 kg -> 0.68 ... 1.04 kg (phone case, extra battery, cables, glue)
LIMB_MASS_SCALE = (0.85, 1.15)  # thighs, shins, wheels: print density / infill, motor variation
BASE_COM_RANGE = {"x": (-0.02, 0.02), "y": (-0.01, 0.01), "z": (-0.02, 0.02)}  # m

##
# Shared policy interface (see wlr01/interface.py) and the supervisor's hand-over thresholds
##

LEG_TARGET_CLIP = {name: lim for name, lim in zip(LEG_JOINTS, LEG_TARGET_LIMITS, strict=True)}
"""Absolute leg position-target clip (soft joint limits), the same on the robot."""
WHEEL_TARGET_CLIP = {name: (-WHEEL_VELOCITY, WHEEL_VELOCITY) for name in WHEEL_JOINTS}
ACTION_REF_SCALES = {"leg_pos": LEG_REF_SCALE, "wheel_vel": WHEEL_REF_SCALE}
"""Units of the ``actions`` input, identical for both policies."""
SUPERVISOR = SupervisorCfg()
FALL_TILT = SUPERVISOR.fall_tilt  # rad, 50 deg: locomotion episodes end here, the supervisor hands over here
MIN_BASE_HEIGHT = SUPERVISOR.fall_height  # m, 9 cm: sitting on the body edge (full crouch on the wheels: 10 cm)

##
# Physics backend presets (select with ``physics=<name>`` on the command line; default = Newton MJWarp)
##


@configclass
class Wlr01PhysicsCfg(PresetCfg):
    """Physics presets sized for one small robot per world on a flat plane."""

    isaacsim_physx = PhysxCfg()
    ovphysx = OvPhysxCfg()
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            # per world. Standing needs ~2 contacts, but a robot lying on the ground (recovery, supervisor world)
            # touches with several boxes at up to 4 points each; 4 pyramidal rows per contact + joint limits
            njmax=300,
            nconmax=64,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(),
        num_substeps=1,  # sim.dt is already 2 ms
        debug_mode=False,
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=40000.0, kd=300.0),  # stiff enough for 1.56 kg
    )
    default = newton_mjwarp


##
# Scene
##


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    """Flat ground, one WLR-01 per environment, a dome light."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        # Newton/MuJoCo combine two shapes' friction with max(). PhysX is told to do the same ("max" wins over the
        # robot's default "average"). The ground sits at the bottom of FRICTION_RANGE, so the effective tyre-floor
        # friction is exactly the value randomized on the robot, on every backend.
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="max",
            restitution_combine_mode="min",
            static_friction=FRICTION_RANGE[0],
            dynamic_friction=FRICTION_RANGE[0],
            restitution=0.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = WLR01_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


##
# MDP
##


@configclass
class CommandsCfg:
    """Velocity command: forward/backward speed and yaw rate."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.15,  # 15 % of the robots learn to stand still
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        marker_pos_offset=(0.0, 0.0, 0.35),
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.8, 0.8),  # m/s; wheel no-load limit is 30 rad/s * 0.042 m = 1.26 m/s
            lin_vel_y=(0.0, 0.0),  # cannot move sideways
            ang_vel_z=(-2.0, 2.0),  # rad/s
            heading=(-math.pi, math.pi),  # unused (heading_command=False)
        ),
    )


@configclass
class ActionsCfg:
    """Leg position targets around the nominal stance + wheel velocity targets, clipped like on the robot."""

    leg_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINTS,
        scale=LOCOMOTION_LEG_SCALE,
        use_default_offset=True,
        preserve_order=True,
        clip=LEG_TARGET_CLIP,
    )
    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINTS,
        scale=WHEEL_SCALE,
        use_default_offset=True,
        preserve_order=True,
        clip=WHEEL_TARGET_CLIP,
    )


@configclass
class ObservationsCfg:
    """Actor sees only real-robot signals; the critic adds privileged state."""

    @configclass
    class PolicyCfg(ObsGroup):
        """What the iPhone policy will get on the real robot (order = array order)."""

        base_ang_vel = ObsTerm(  # phone gyro, rotated into base_link
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.15, n_max=0.15), delay_max_lag=1
        )
        projected_gravity = ObsTerm(  # phone Core Motion gravity vector, rotated into base_link
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), delay_max_lag=1
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        leg_pos = ObsTerm(  # ST3215 position (4096 counts/turn) minus the nominal stance
            func=mdp.joint_pos_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        leg_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.3, n_max=0.3))
        wheel_vel = ObsTerm(  # MT6701 encoder speed
            func=mdp.joint_vel_rel, params={"asset_cfg": WHEELS}, noise=Unoise(n_min=-0.5, n_max=0.5)
        )
        # last targets actually sent, in units shared with the recovery policy (= last_action for this task)
        actions = ObsTerm(func=mdp.last_action_ref, params={"ref_scales": ACTION_REF_SCALES})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            # last 10 steps (0.1 s) of every term: lets the policy feel the floor grip and the load from how the
            # robot answered its recent actions (implicit system identification). 25 x 10 = 250 inputs.
            self.history_length = 10
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        """Noise-free policy inputs + true base velocity and height."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_height = ObsTerm(func=mdp.base_pos_z)
        body_mass = ObsTerm(func=mdp.body_mass, params={"asset_cfg": SceneEntityCfg("robot", body_names=".*")})
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        leg_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": LEGS})
        wheel_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": WHEELS})
        actions = ObsTerm(func=mdp.last_action_ref, params={"ref_scales": ACTION_REF_SCALES})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Domain randomization (startup), randomized resets, and pushes."""

    # -- startup: one draw per robot for the whole run (4096 robots = 4096 different floors / builds)
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": FRICTION_RANGE,
            "dynamic_friction_range": (FRICTION_RANGE[0], FRICTION_RANGE[1] - 0.1),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,  # dynamic <= static (PhysX); Newton has one coefficient
        },
    )
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": BASE,
            "mass_distribution_params": BASE_MASS_SCALE,
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )
    limb_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": LIMBS,
            "mass_distribution_params": LIMB_MASS_SCALE,
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={"asset_cfg": BASE, "com_range": BASE_COM_RANGE},
    )
    leg_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": LEGS,
            "stiffness_distribution_params": (0.7, 1.3),
            "damping_distribution_params": (0.6, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    wheel_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": WHEELS,
            "damping_distribution_params": (0.6, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    leg_joint_params = EventTerm(  # gearbox friction and reflected rotor inertia differ servo to servo
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": LEGS,
            "friction_distribution_params": (0.5, 2.0),
            "armature_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    wheel_joint_params = EventTerm(  # bearing drag and cogging
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": WHEELS,
            "friction_distribution_params": (0.5, 3.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # -- reset: varied, tilted, moving starts so the policy learns to catch itself. These also cover the states the
    #    recovery policy hands over in (tilt < 15 deg, legs within 0.3 rad of the stance, settling).
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.01),
                "roll": (-0.1, 0.1),
                "pitch": (-0.3, 0.3),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.3, 0.3),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (-0.2, 0.2),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": ALL_JOINTS, "position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0)},
    )

    # -- interval: shoves (someone bumping the robot)
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={
            "velocity_range": {
                "x": (-0.6, 0.6),
                "y": (-0.3, 0.3),
                "roll": (-0.3, 0.3),
                "pitch": (-0.6, 0.6),
                "yaw": (-1.0, 1.0),
            }
        },
    )


@configclass
class RewardsCfg:
    """Hold the exact height with a level, steady phone, track the command, move smoothly, never fall.

    Terms marked (upright) are multiplied by the upright gate (tilt < ~34 deg) in ``mdp/rewards.py``.
    """

    # -- task (upright)
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_upright_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.25}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_upright_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )

    # -- falling: the episode ends (losing all future reward) plus a one-off penalty, independent of dt
    termination_penalty = RewTerm(func=mdp.terminated_penalty, weight=-10.0)
    survival = RewTerm(func=mdp.survival_success_rate, weight=1.0)  # 0 reward; logs Metrics/success_rate

    # -- exact height: a sharp peak at 0.157 m (2 cm off -> 37 %) plus a wide L2 slope
    base_height_exp = RewTerm(
        func=mdp.base_height_exp, weight=2.0, params={"target_height": NOMINAL_BASE_HEIGHT, "std": 0.02}
    )
    base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-50.0, params={"target_height": NOMINAL_BASE_HEIGHT})

    # -- level, steady phone. The legs can shift the wheels under the body, so the body does not need to pitch to
    #    accelerate.
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-8.0)
    base_ang_vel_xy = RewTerm(func=mdp.base_ang_vel_xy_l2, weight=-0.3)  # (upright) no nodding / rocking
    base_lin_vel_z = RewTerm(func=mdp.base_lin_vel_z_l2, weight=-2.0)  # (upright) no bobbing
    base_lin_acc = RewTerm(func=mdp.base_lin_acc_l1, weight=-0.02, params={"asset_cfg": BASE})  # (upright) no jolts

    # -- posture (upright): legs free to move fore/aft for balance, but symmetric and near the stance on average
    leg_deviation = RewTerm(func=mdp.leg_deviation_l1, weight=-0.05, params={"asset_cfg": LEGS})
    leg_symmetry = RewTerm(
        func=mdp.leg_symmetry_l2,
        weight=-2.0,
        params={
            "left_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS[0:2], preserve_order=True),
            "right_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS[2:4], preserve_order=True),
        },
    )
    wheel_lift = RewTerm(  # (upright)
        func=mdp.wheel_lift, weight=-20.0, params={"wheel_radius": WHEEL_RADIUS, "asset_cfg": WHEEL_BODIES}
    )
    stand_still = RewTerm(  # (upright)
        func=mdp.stand_still_l2, weight=-0.01, params={"command_name": "base_velocity", "asset_cfg": ALL_JOINTS}
    )

    # -- smoothness and hardware limits (always)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-3, params={"asset_cfg": LEGS})
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-5.0e-7, params={"asset_cfg": LEGS})
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    leg_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": LEGS})


@configclass
class TerminationsCfg:
    """Timeout, falling over (the supervisor's hand-over angle), body on the ground, or a diverged simulation."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    fell_over = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": FALL_TILT})
    base_too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": MIN_BASE_HEIGHT})
    invalid_state = DoneTerm(func=mdp.invalid_state)


##
# Environment
##


@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """WLR-01 locomotion: balance, drive forward/backward, turn left/right. Falls end the episode."""

    sim: SimulationCfg = SimulationCfg(physics=Wlr01PhysicsCfg())
    scene: LocomotionSceneCfg = LocomotionSceneCfg(num_envs=4096, env_spacing=1.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        """Simulation timing and viewer."""
        # 500 Hz physics, 100 Hz policy (the phone's control loop rate)
        self.decimation = 5
        self.episode_length_s = 20.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        # close-up default camera for --viz (the robot is ~0.3 m tall)
        self.sim.visualizer_cfgs.eye = (1.5, 1.5, 0.8)
        self.sim.visualizer_cfgs.lookat = (0.0, 0.0, 0.15)

    def play_mode(self) -> None:
        """Playback: no shoves, cleaner commands."""
        super().play_mode()
        self.events.push_robot = None
        self.commands.base_velocity.resampling_time_range = (4.0, 4.0)
