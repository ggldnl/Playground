# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left/right mirroring of joint-position actions and locomotion observations.

Works for any robot whose paired joints are named ``left_*`` / ``right_*``. Joint observations must
list the same joints as the ``joint_pos`` action, in the same order. Adapted from Isaac Lab's
``isaaclab_tasks.core.velocity.mdp.symmetry.g1``, which only supports the G1's joint names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

VECTOR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}
JOINT_TERMS = ("joint_pos", "joint_vel", "actions")
# Checked in order: "elbow_yaw" must match "_yaw_" before "elbow".
NAME_SIGNS = (
    ("_pitch_", 1.0),
    ("_roll_", -1.0),
    ("_yaw_", -1.0),
    ("knee", 1.0),
    ("elbow", 1.0),
    ("hand_thumb_0", 1.0),
)


def other_side(name: str) -> str:
    """Name of the joint on the other side, or the same name for a central joint."""
    if name.startswith("left_"):
        return "right_" + name.removeprefix("left_")
    if name.startswith("right_"):
        return "left_" + name.removeprefix("right_")
    return name


def mirror_map(
    names: list[str], limits: list[tuple[float, float]], default: list[float]
) -> tuple[list[int], list[float]]:
    """Return, per joint, the index of its mirror joint and the sign to apply.

    The sign comes from the joint limits (equal on both sides or negated) and from the joint name. An error is
    raised if they disagree, if neither decides, or if the default pose is not symmetric.
    """
    perm, signs = [], []
    for i, name in enumerate(names):
        j = names.index(other_side(name))
        (lo_i, hi_i), (lo_j, hi_j) = limits[i], limits[j]
        same = abs(lo_i - lo_j) < 1e-4 and abs(hi_i - hi_j) < 1e-4
        negated = abs(lo_i + hi_j) < 1e-4 and abs(hi_i + lo_j) < 1e-4
        by_limits = None if same == negated else (1.0 if same else -1.0)
        by_name = next((sign for token, sign in NAME_SIGNS if token in name), None)
        if by_limits is not None and by_name is not None and by_limits != by_name:
            raise ValueError(f"{name}: joint limits and joint name give opposite mirror signs")
        sign = by_limits if by_limits is not None else by_name
        if sign is None:
            raise ValueError(f"{name}: cannot determine the mirror sign; add it to NAME_SIGNS")
        if abs(sign * default[j] - default[i]) > 1e-4:
            raise ValueError(f"{name}: default pose is not left/right symmetric")
        perm.append(j)
        signs.append(sign)
    return perm, signs


def _joint_map(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    cached = getattr(env, "_playground_mirror_map", None)
    if cached is None:
        robot = env.scene["robot"]
        action = env.action_manager.get_term("joint_pos").cfg
        ids, names = robot.find_joints(action.joint_names, preserve_order=action.preserve_order)
        perm, signs = mirror_map(
            names,
            robot.data.joint_pos_limits.torch[0, ids].tolist(),
            robot.data.default_joint_pos.torch[0, ids].tolist(),
        )
        cached = torch.tensor(perm, device=env.device), torch.tensor(signs, device=env.device)
        env._playground_mirror_map = cached
    return cached


def mirror_joints(env: ManagerBasedRLEnv, values: torch.Tensor) -> torch.Tensor:
    """Mirror values along the last dimension, given for the joints of the action term in the same order."""
    perm, signs = _joint_map(env)
    if values.shape[-1] != perm.numel():
        raise ValueError(f"Expected values for the {perm.numel()} controlled joints, got {values.shape[-1]}")
    return values[..., perm] * signs


def mirror_group(env: ManagerBasedRLEnv, group: str, obs: torch.Tensor) -> torch.Tensor:
    """Mirror a concatenated observation group. Terms with history hold one frame after another."""
    blocks, offset = [], 0
    manager = env.observation_manager
    for name, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group], strict=True):
        size = int(torch.Size(shape).numel())
        block = obs[:, offset : offset + size]
        offset += size
        if name in VECTOR_SIGNS:
            signs = torch.tensor(VECTOR_SIGNS[name], device=obs.device)
            mirrored = block.unflatten(1, (-1, 3)) * signs
        elif name in JOINT_TERMS:
            mirrored = mirror_joints(env, block.unflatten(1, (-1, env.action_manager.total_action_dim)))
        elif name == "height_scan":
            pattern = env.scene["height_scanner"].cfg.pattern_cfg
            columns = round(pattern.size[0] / pattern.resolution) + 1
            mirrored = block.unflatten(1, (-1, columns)).flip(1)
        else:
            raise ValueError(f"No mirroring is defined for observation term '{name}'")
        blocks.append(mirrored.flatten(1))
    return torch.cat(blocks, dim=1)


@torch.no_grad()
def augment_with_mirrored(
    env: ManagerBasedRLEnv, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """RSL-RL symmetry hook: append the mirrored samples after the original ones."""
    env = env.unwrapped
    if obs is not None:
        mirrored = TensorDict({k: mirror_group(env, k, v) for k, v in obs.items()}, batch_size=obs.batch_size)
        obs = torch.cat([obs, mirrored])
    if actions is not None:
        actions = torch.cat([actions, mirror_joints(env, actions)])
    return obs, actions
