# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check that walking controls the G1's body joints and leaves its fingers alone."""

import re

from Playground.robots import unitree_g1 as g1
from Playground.tasks.unitree_g1.blind_locomotion.env_cfg import BlindEnvCfg


def test_policy_joints():
    """Actions and joint observations must use the same fixed list, or mirroring and old checkpoints break."""
    assert len(set(g1.BODY_JOINTS)) == 29
    assert not [name for name in g1.BODY_JOINTS if any(re.fullmatch(p, name) for p in g1.FINGERS)]
    cfg = BlindEnvCfg()
    selections = [cfg.actions.joint_pos]
    for group in (cfg.observations.proprio, cfg.observations.proprio_history):
        selections += [group.joint_pos.params["asset_cfg"], group.joint_vel.params["asset_cfg"]]
    for selection in selections:
        assert selection.joint_names == g1.BODY_JOINTS
        assert selection.preserve_order
