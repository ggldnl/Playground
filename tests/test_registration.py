# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym
import pytest

from isaaclab.utils.string import string_to_callable

import Playground.tasks  # noqa: F401

SKILLS = {
    "Blind-Locomotion": ("blind_locomotion", "BlindEnvCfg", "PPORunnerCfg"),
    "Depth-Locomotion-Teacher": ("depth_locomotion", "TeacherEnvCfg", "TeacherRunnerCfg"),
    "Depth-Locomotion-Student": ("depth_locomotion", "StudentEnvCfg", "StudentRunnerCfg"),
}
ROBOTS = {"Unitree-G1": "unitree_g1", "Booster-T2": "booster_t2"}


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("skill", SKILLS)
def test_task_registration(skill, robot):
    """Every task must be registered with configurations that can be built."""
    folder, env_cfg, agent_cfg = SKILLS[skill]
    package = f"Playground.tasks.{ROBOTS[robot]}.{folder}"
    spec = gym.spec(f"Playground-{skill}-{robot}")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["default_agent"] == "rsl_rl"
    assert spec.kwargs["env_cfg_entry_point"] == f"{package}.env_cfg:{env_cfg}"
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == f"{package}.agent_cfg:{agent_cfg}"
    string_to_callable(spec.kwargs["env_cfg_entry_point"])()
    string_to_callable(spec.kwargs["rsl_rl_cfg_entry_point"])()
