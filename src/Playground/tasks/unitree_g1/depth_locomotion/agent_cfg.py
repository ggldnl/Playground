# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL settings for walking with a depth camera with the Unitree G1."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
)

from ..blind_locomotion.agent_cfg import PPORunnerCfg

TEACHER_LAYERS = [512, 256, 128]


@configclass
class TeacherRunnerCfg(PPORunnerCfg):
    """PPO for the teacher."""

    max_iterations = 6000
    save_interval = 250
    experiment_name = "unitree_g1_depth_teacher"
    obs_groups = {"actor": ["proprio", "height_scan"], "critic": ["proprio", "height_scan"]}

    def __post_init__(self):
        self.actor.hidden_dims = TEACHER_LAYERS
        self.critic.hidden_dims = TEACHER_LAYERS


@configclass
class StudentRunnerCfg(RslRlDistillationRunnerCfg):
    """Distillation of the teacher into the depth student."""

    seed = 42
    num_steps_per_env = 24
    max_iterations = 24000
    save_interval = 250
    experiment_name = "unitree_g1_depth_student"
    obs_groups = {"student": ["proprio_history", "depth"], "teacher": ["proprio", "height_scan"]}
    student = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            padding="zeros",
            activation="relu",
            flatten=True,
        ),
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.1),
    )
    teacher = RslRlMLPModelCfg(  # must match the actor in TeacherRunnerCfg
        hidden_dims=TEACHER_LAYERS,
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="Playground.learning.distillation:MirrorDistillation",
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
        max_grad_norm=1.0,
        optimizer="adam",
        loss_type="mse",
    )
