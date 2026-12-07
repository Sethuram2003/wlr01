# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO settings for the WLR-01 recovery task (``Wlr01-Recovery-Robot``)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 4096 envs x 24 steps = 98k samples per iteration; episodes are 8 s (800 steps)
    num_steps_per_env = 24
    max_iterations = 4000  # first get-ups from lying ~500-1500, reliable + still at hand-over by ~3000-4000
    save_interval = 200
    experiment_name = "wlr01_recovery"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    # same 250 inputs / 6 outputs / network as the locomotion policy, so the phone pipeline is identical
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        # more exploration than locomotion: getting up has to discover big, fast leg swings
        # (std 0.8 x 0.75 rad = 0.6 rad of leg-target noise; 0.8 x 15 = 12 rad/s on the wheels)
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8),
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
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,  # ~2 s horizon: a get-up takes 1-3 s before the ready reward starts
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
