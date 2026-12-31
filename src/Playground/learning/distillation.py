# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Distillation that also trains the depth student on mirrored samples."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict

from isaaclab_tasks.core.velocity.config.g1.agents.distillation import MirrorDistillation as IsaacLabMirrorDistillation

from .symmetry import mirror_group, mirror_joints

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv


class Mirror:
    """Mirror the student task's observations and actions."""

    def __init__(self, env: VecEnv) -> None:
        self.env = env.unwrapped

    @torch.no_grad()
    def observations(self, obs: TensorDict) -> TensorDict:
        """Mirror every group. Each depth image is replaced by the flipped image of the camera on the other side."""
        mirrored = {k: mirror_group(self.env, k, v) for k, v in obs.items() if not k.startswith("depth")}
        mirrored["depth"] = obs["depth_mirror"].flip(-1)
        mirrored["depth_mirror"] = obs["depth"].flip(-1)
        return TensorDict(mirrored, batch_size=obs.batch_size)

    @torch.no_grad()
    def actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Mirror joint-position actions."""
        return mirror_joints(self.env, actions)


class MirrorDistillation(IsaacLabMirrorDistillation):
    """Isaac Lab's mirrored distillation with a mirror that is not specific to the G1.

    The update step and loading the teacher from a PPO checkpoint are inherited.
    """

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MirrorDistillation:
        """Construct the algorithm and attach the mirror."""
        alg = Distillation.construct_algorithm(obs, env, cfg, device)
        if alg.student.is_recurrent or alg.teacher.is_recurrent:
            raise ValueError("Mirrored distillation requires feed-forward student and teacher networks")
        alg.mirror = Mirror(env)
        return alg

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Update the student's input normalization with original and mirrored samples, then store the step."""
        self.student.update_normalization(self.mirror.observations(obs))
        self.student.update_normalization(obs)
        return Distillation.process_env_step(self, obs, rewards, dones, extras)
