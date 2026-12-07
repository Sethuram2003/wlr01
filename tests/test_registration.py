# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import wlr01.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Wlr01-Locomotion-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wlr01.tasks.locomotion.config.robot.env_cfg:LocomotionEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Wlr01-Recovery-Robot": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wlr01.tasks.locomotion.config.recovery.env_cfg:RecoveryEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Wlr01-Supervisor-Play": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "wlr01.tasks.locomotion.config.supervisor.env_cfg:SupervisorPlayEnvCfg",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
