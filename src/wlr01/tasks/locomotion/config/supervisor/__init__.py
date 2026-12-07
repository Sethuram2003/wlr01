# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Simulation world for testing the two policies together with the supervisor (``scripts/supervisor_play.py``).

Not a training task: it has no agent entry point. Falls do not end episodes, robots get shoved over, and a share of
them starts on the ground.
"""

import gymnasium as gym

gym.register(
    id="Wlr01-Supervisor-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:SupervisorPlayEnvCfg"},
)
