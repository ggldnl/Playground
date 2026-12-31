# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the T2's hand-written names and values against its URDF, and the left/right mirroring built from them."""

import re
import xml.etree.ElementTree as ET

import pytest

from Playground.learning.symmetry import mirror_map
from Playground.robots import booster_t2 as t2
from Playground.tasks.booster_t2.blind_locomotion.env_cfg import BlindEnvCfg

URDF = ET.parse(t2.BOOSTER_T2_CFG.spawn.asset_path).getroot()
JOINTS = {j.get("name"): j.find("limit").attrib for j in URDF.findall("joint") if j.get("type") == "revolute"}
HANDS_URDF = ET.parse(t2.BOOSTER_T2_REVO2_CFG.spawn.asset_path).getroot()
FINGERS = {
    j.get("name"): j for j in HANDS_URDF.findall("joint") if j.get("type") == "revolute" and j.get("name") not in JOINTS
}
LINKS = [link.get("name") for link in URDF.findall("link")]


def match(patterns, names):
    return [name for name in names if any(re.fullmatch(p, name) for p in patterns)]


def test_links():
    assert match([t2.TORSO], LINKS) == ["trunk"]
    assert match([t2.FEET], LINKS) == ["left_ankle_roll_link", "right_ankle_roll_link"]


def test_joint_groups_cover_every_joint_once():
    groups = (t2.HIPS_AND_KNEES, t2.ANKLES, t2.WAIST, t2.ARMS, t2.HEAD)
    assert sorted(name for group in groups for name in match(group, JOINTS)) == sorted(JOINTS)


def test_policy_joints():
    """The robot has hands, but walking must not control them.

    Actions and joint observations must use the same fixed list, or mirroring and old checkpoints break.
    """
    assert sorted(t2.BODY_JOINTS) == sorted(JOINTS)
    cfg = BlindEnvCfg()
    assert cfg.scene.robot.spawn.asset_path == t2.BOOSTER_T2_REVO2_CFG.spawn.asset_path
    selections = [cfg.actions.joint_pos]
    for group in (cfg.observations.proprio, cfg.observations.proprio_history):
        selections += [group.joint_pos.params["asset_cfg"], group.joint_vel.params["asset_cfg"]]
    for selection in selections:
        assert selection.joint_names == t2.BODY_JOINTS
        assert selection.preserve_order


def test_hands():
    """The hands must add only finger joints: 6 motors per hand, and the coupled joints that have none."""
    joints = {j.get("name") for j in HANDS_URDF.findall("joint") if j.get("type") == "revolute"}
    assert set(t2.BODY_JOINTS) <= joints
    motorized = {name for name, joint in FINGERS.items() if joint.find("mimic") is None}
    assert sorted(t2.REVO2_JOINTS) == sorted(motorized)
    assert sorted(match(t2.REVO2_COUPLED_JOINTS, FINGERS)) == sorted(set(FINGERS) - motorized)
    for name in t2.REVO2_JOINTS:
        (motor,) = [motor for pattern, motor in t2.REVO2_MOTORS.items() if re.fullmatch(pattern, name)]
        limit = FINGERS[name].find("limit").attrib
        assert motor == pytest.approx((float(limit["effort"]), float(limit["velocity"])), rel=0.01)


@pytest.mark.parametrize("joint", JOINTS)
def test_motor_data(joint):
    (motor,) = [motor for pattern, motor in t2.MOTORS.items() if re.fullmatch(pattern, joint)]
    assert motor[0] == pytest.approx(float(JOINTS[joint]["effort"]), rel=0.01)
    assert motor[1] == pytest.approx(float(JOINTS[joint]["velocity"]), rel=0.01)


def test_mirroring():
    names = list(JOINTS)
    pose = t2.BOOSTER_T2_CFG.init_state.joint_pos
    limits = [(float(JOINTS[n]["lower"]), float(JOINTS[n]["upper"])) for n in names]
    default = [next((v for p, v in pose.items() if re.fullmatch(p, n)), 0.0) for n in names]
    perm, signs = mirror_map(names, limits, default)
    mirrored = {name: (names[j], sign) for name, j, sign in zip(names, perm, signs, strict=True)}
    assert mirrored["left_knee_pitch_joint"] == ("right_knee_pitch_joint", 1.0)
    assert mirrored["left_elbow_yaw_joint"] == ("right_elbow_yaw_joint", -1.0)
    assert mirrored["waist_pitch_joint"] == ("waist_pitch_joint", 1.0)
    assert mirrored["waist_yaw_joint"] == ("waist_yaw_joint", -1.0)
