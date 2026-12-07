# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""World for ``scripts/supervisor_play.py``: both policies + the supervisor, robots get knocked over.

Built on the locomotion task (its actions are the locomotion units; the script converts recovery actions), with:

* no fall terminations: the supervisor, not a reset, has to deal with falls;
* hard shoves every 4-8 s that knock some robots over;
* 30 % of the episodes start on the ground (lying, side, mid-fall or sitting on the body edge);
* long episodes (60 s) and no IMU delay / noise, so the script can check its own observation pipeline against the
  environment's exactly (it adds sensor noise itself when asked).
"""

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from ... import mdp
from ..robot.env_cfg import LEGS, EventCfg, LocomotionEnvCfg


@configclass
class SupervisorEventCfg(EventCfg):
    """Locomotion resets, then 30 % of the robots start on the ground."""

    start_fallen = EventTerm(
        func=mdp.reset_recovery_start,
        mode="reset",
        params={
            "leg_cfg": LEGS,
            "mode_weights": {"lying": 0.4, "side": 0.1, "tipping": 0.3, "sitting": 0.2},
            "probability": 0.3,
        },
    )


@configclass
class SupervisorTerminationsCfg:
    """Only the timeout and a diverged simulation: falls are the supervisor's job."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    invalid_state = DoneTerm(func=mdp.invalid_state)


@configclass
class SupervisorPlayEnvCfg(LocomotionEnvCfg):
    """Locomotion world without fall resets, with hard shoves and fallen starts."""

    events: SupervisorEventCfg = SupervisorEventCfg()
    terminations: SupervisorTerminationsCfg = SupervisorTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.5
        self.episode_length_s = 60.0
        self.commands.base_velocity.resampling_time_range = (4.0, 6.0)
        # shoves strong enough to topple the robot now and then (the locomotion task trains with ~1/3 of this)
        self.events.push_robot.interval_range_s = (4.0, 8.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-1.0, 1.0),
            "y": (-0.5, 0.5),
            "roll": (-1.5, 1.5),
            "pitch": (-3.5, 3.5),
            "yaw": (-1.5, 1.5),
        }
        # the script builds the observations itself; without delay the environment's copy matches it exactly
        self.observations.policy.base_ang_vel.delay_max_lag = 0
        self.observations.policy.projected_gravity.delay_max_lag = 0

    def play_mode(self) -> None:
        """Keep the shoves (LocomotionEnvCfg.play_mode removes them); no observation noise; <= 50 robots."""
        ManagerBasedRLEnvCfg.play_mode(self)
