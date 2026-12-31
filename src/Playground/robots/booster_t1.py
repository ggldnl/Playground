# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Booster T1 (23 DoF)."""

# TODO: convert the URDF to USD and add its ArticulationCfg and action scale here.

TORSO = "trunk"
"""Name of the upper-body link."""

FEET = ".*_ankle_roll_link"
"""Regex matching the two foot links."""
