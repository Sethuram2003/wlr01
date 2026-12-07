# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO settings for the WLR-01 locomotion task (``Wlr01-Locomotion-Robot``)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 4096 envs x 24 steps = 98k samples per iteration (0.24 s of robot time per env)
    num_steps_per_env = 24
    max_iterations = 5000  # heavy domain randomization: balancing by ~300, robust tracking by ~3000-5000
    save_interval = 200
    # logs/rsl_rl/wlr01_locomotion/<run>/ ; runs from before the split are in logs/rsl_rl/wlr01_balance_drive/
    experiment_name = "wlr01_locomotion"
    # actor: real-robot signals only; critic: + true base velocity and height (asymmetric actor-critic)
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    # actor input = 10-step history of 25 signals = 250 values
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        # small start noise: the wheel action is scaled by 15 rad/s, so std 1.0 would spin the wheels wildly
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
