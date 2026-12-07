# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""WLR-01 recovery task: ``Wlr01-Recovery-Robot``. Get back onto the wheels and hand over to locomotion.

Every episode starts in a state the supervisor hands over in (``mdp.reset_recovery_start``):

* 40 % lying face-down / face-up, 12 % on a side (dropped, legs in the stance or anywhere in their range);
* 20 % mid-fall: wheels on the ground, body tilted 30-63 deg and still rotating into the fall;
* 15 % sitting: resting on the edge of the body and both wheels, leaning 20-63 deg forward or backward;
* 8 % crouched: upright on the wheels in a deep squat (base 10-14 cm instead of 15.7 cm);
* 5 % nearly upright: a hand-over of a robot that turns out not to have fallen; it must just settle and hold.

The policy is rewarded for getting upright, up to the stance height, into the stance pose and still, and above all
for meeting the supervisor's *ready* test (the exact condition for handing back to locomotion), every step it holds
it. The episode never ends early: 8 s = the supervisor's recovery timeout.

Sitting is statically stable and nearly upright, so without care it is a local optimum (no balancing, most of the
uprightness reward). Hence: a height reward with a slope all the way down to the body-on-the-ground height, the
rest reward paid only at the stance height, a penalty for sitting (the supervisor's *down* by height), and sitting
and crouched starts so the policy practises standing up from there.

Same robot, randomization, physics, 250 inputs and 6 outputs as the locomotion task (``wlr01/interface.py``). The
only interface differences: the drive command is always zero, and the leg action scale is 0.75 rad (full joint
range) instead of 0.25 rad. The ``actions`` input stays in the shared reference units.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from wlr01.interface import RECOVERY_LEG_SCALE
from wlr01.robot_constants import BODY_ON_GROUND_HEIGHT, LEG_JOINTS, NOMINAL_BASE_HEIGHT, WHEEL_RADIUS

from ... import mdp
from ..robot.env_cfg import LEGS, SUPERVISOR, WHEEL_BODIES, WHEELS, EventCfg, LocomotionEnvCfg

##
# MDP
##


@configclass
class RecoveryCommandsCfg:
    """Always zero: the recovery policy gets the same command input as locomotion, but it is never used."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e6, 1.0e6),
        rel_standing_envs=1.0,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=(0.0, 0.0)
        ),
    )


@configclass
class RecoveryEventCfg(EventCfg):
    """Locomotion's randomization and resets, then every robot is put into a recovery start state."""

    reset_recovery = EventTerm(  # declared after reset_base / reset_joints, so it overwrites them
        func=mdp.reset_recovery_start,
        mode="reset",
        params={
            "leg_cfg": LEGS,
            "mode_weights": {
                "lying": 0.40,
                "side": 0.12,
                "tipping": 0.20,
                "sitting": 0.15,
                "crouched": 0.08,
                "standing": 0.05,
            },
            "probability": 1.0,
        },
    )


@configclass
class RecoveryRewardsCfg:
    """Get up, reach the stance, come to rest, be *ready*; protect the phone and the servos."""

    # -- getting up (dense)
    upright = RewTerm(func=mdp.upright, weight=2.0)
    upright_height = RewTerm(  # sharp: the exact stance height
        func=mdp.upright_height_exp, weight=2.0, params={"target_height": NOMINAL_BASE_HEIGHT, "std": 0.03}
    )
    height_progress = RewTerm(  # broad: a slope from sitting / squatting all the way up to the stance height
        func=mdp.upright_height_linear,
        weight=2.0,
        params={"target_height": NOMINAL_BASE_HEIGHT, "floor_height": BODY_ON_GROUND_HEIGHT},
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    sitting = RewTerm(  # resting on the body edge with the wheels down: the supervisor would call that a fall
        func=mdp.low_base,
        weight=-1.0,
        params={"min_height": SUPERVISOR.fall_height, "max_tilt": SUPERVISOR.fall_tilt},
    )

    # -- finish like the locomotion policy expects: in the stance, at rest, on both wheels
    stance_pose = RewTerm(func=mdp.stance_pose_exp, weight=1.0, params={"asset_cfg": LEGS, "std": 0.35})
    still = RewTerm(  # only at the stance height: sitting or squatting still earns nothing
        func=mdp.still_upright_exp,
        weight=1.0,
        params={"ang_vel_std": 1.0, "lin_vel_std": 0.3, "min_height": NOMINAL_BASE_HEIGHT - 0.03},
    )
    leg_symmetry = RewTerm(
        func=mdp.leg_symmetry_l2,
        weight=-0.5,
        params={
            "left_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS[0:2], preserve_order=True),
            "right_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS[2:4], preserve_order=True),
        },
    )
    wheel_lift = RewTerm(  # (upright) no hopping once up
        func=mdp.wheel_lift, weight=-10.0, params={"wheel_radius": WHEEL_RADIUS, "asset_cfg": WHEEL_BODIES}
    )

    # -- success: the supervisor's hand-over test, paid every step it holds
    handover_ready = RewTerm(
        func=mdp.handover_ready,
        weight=3.0,
        params={
            "leg_cfg": LEGS,
            "max_tilt": SUPERVISOR.ready_tilt,
            "target_height": NOMINAL_BASE_HEIGHT,
            "height_tol": SUPERVISOR.ready_height_tol,
            "max_ang_vel": SUPERVISOR.ready_ang_vel,
            "max_leg_dev": SUPERVISOR.ready_leg_dev,
        },
    )

    # -- protect the phone: no slamming the body down (after the landing of the reset drop)
    body_slam = RewTerm(func=mdp.body_slam_l2, weight=-2.0, params={"speed_limit": 0.5, "grace_s": 0.5})

    # -- servos near stall heat up fast: penalize torque, and commanding more than the servo can give
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-3, params={"asset_cfg": LEGS})
    torque_saturation = RewTerm(func=mdp.applied_torque_limits, weight=-5.0e-3, params={"asset_cfg": LEGS})
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": LEGS})
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-5.0e-3)
    leg_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": LEGS})
    wheel_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-4, params={"asset_cfg": WHEELS})


@configclass
class RecoveryTerminationsCfg:
    """Never ends early (it has to get up from anything); only the timeout and a diverged simulation."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    invalid_state = DoneTerm(func=mdp.invalid_state)


##
# Environment
##


@configclass
class RecoveryEnvCfg(LocomotionEnvCfg):
    """WLR-01 recovery: get up from lying, side, mid-fall, sitting and crouched starts, finish ready for locomotion."""

    commands: RecoveryCommandsCfg = RecoveryCommandsCfg()
    rewards: RecoveryRewardsCfg = RecoveryRewardsCfg()
    terminations: RecoveryTerminationsCfg = RecoveryTerminationsCfg()
    events: RecoveryEventCfg = RecoveryEventCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = SUPERVISOR.recovery_timeout_s
        # full joint range: getting up needs big leg swings (the actions input stays in reference units)
        self.actions.leg_pos.scale = RECOVERY_LEG_SCALE
        # milder, more frequent shoves: knocks a robot that is getting up back over now and then
        self.events.push_robot.interval_range_s = (2.0, 5.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-0.4, 0.4),
            "y": (-0.2, 0.2),
            "roll": (-0.3, 0.3),
            "pitch": (-1.0, 1.0),
            "yaw": (-0.5, 0.5),
        }

    def play_mode(self) -> None:
        """Playback: no shoves, full-length episodes so every get-up and the hold after it can be watched."""
        super().play_mode()
        self.episode_length_s = SUPERVISOR.recovery_timeout_s
