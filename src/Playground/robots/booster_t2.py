# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Booster T2 with 31 body joints, with Revo2 hands or without hands.

All skills should use the robot with hands, so that policies can be swapped while the robot is running. Booster also
publishes the T2 with JZ grippers, YS grippers and Wuji hands; those URDFs are in the assets folder but not set up here.

The URDFs and meshes come from https://github.com/BoosterRobotics/booster_assets (commit 12a9751). Isaac Lab converts
a URDF to USD the first time a task starts, which needs its URDF importer: ``uv sync --extra importers``.
"""

import math

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UrdfFileCfg
from isaaclab.utils import replace
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from Playground.assets import PLAYGROUND_ASSETS_DIR

##
# Names
##

TORSO = "trunk"
"""Upper-body link. It is also the robot's root: the waist and legs hang below it."""
TORSO_PRIM = "Geometry/trunk"
"""Path of the upper-body link below the robot's prim. The URDF importer nests every link inside its parent."""
FEET = ".*_ankle_roll_link"

BODY_JOINTS = [
    "aa_head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]
"""Joints controlled by the locomotion policies, in the order of their inputs and outputs.

Trained checkpoints depend on this order, so do not change it. Finger joints do not belong here.
"""

HIPS_AND_KNEES = [".*_hip_.*", ".*_knee_pitch_joint"]
HIPS_ROLL_YAW = [".*_hip_roll_joint", ".*_hip_yaw_joint"]
ANKLES = [".*_ankle_pitch_joint", ".*_ankle_roll_joint"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARMS = [".*_shoulder_.*_joint", ".*_elbow_.*_joint", ".*_wrist_.*_joint"]
HEAD = ["aa_head_yaw_joint", "head_pitch_joint"]

REVO2_JOINTS = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "thumb_metacarpal",
        "thumb_proximal",
        "index_proximal",
        "middle_proximal",
        "ring_proximal",
        "pinky_proximal",
    )
]
"""Finger joints with a motor. These are the ones a manipulation policy should control, in this order."""
REVO2_COUPLED_JOINTS = [".*_(thumb|index|middle|ring|pinky)_distal_joint"]
"""Finger joints without a motor: each follows the proximal joint of its finger."""

##
# Geometry
##

SOLE_SIZE = (0.2128, 0.0816, 0.02)
"""Length, width and thickness of the sole [m], measured on the foot mesh."""
SOLE_OFFSET = (0.0418, 0.0, -0.0225)
"""Center of the sole in the foot link's frame [m]."""

##
# Control
##

MOTORS = {
    # joints: (effort limit [Nm], velocity limit [rad/s], armature [kg m^2])
    ".*_(hip_pitch|hip_roll|hip_yaw|knee_pitch)_joint": (135.0, 20.94, 0.0281),
    ".*_ankle_pitch_joint": (132.0, 16.64, 0.035894),
    ".*_ankle_roll_joint": (72.0, 23.77, 0.013336),
    "waist_yaw_joint": (135.0, 20.94, 0.0281),
    "waist_pitch_joint": (138.0, 11.89, 0.039514),
    "waist_roll_joint": (144.0, 9.51, 0.052412),
    ".*_shoulder_pitch_joint": (74.0, 23.46, 0.017),
    ".*_(shoulder_roll|elbow_pitch|elbow_yaw)_joint": (60.0, 23.77, 0.0137),
    ".*_wrist_.*_joint": (22.0, 18.54, 0.007209),
    "(aa_head_yaw|head_pitch)_joint": (22.0, 18.54, 0.007209),
}
"""Motor data from Booster's own training code, https://github.com/BoosterRobotics/booster_train."""

_OMEGA = 2 * math.pi * 8.0  # Booster tunes the joints to 8 Hz with a damping ratio of 2
STIFFNESS = {joints: armature * _OMEGA**2 for joints, (_, _, armature) in MOTORS.items()}
DAMPING = {joints: 2 * 2.0 * armature * _OMEGA for joints, (_, _, armature) in MOTORS.items()}

ACTION_SCALE = {joints: 0.25 * effort / STIFFNESS[joints] for joints, (effort, _, _) in MOTORS.items()}
"""Joint offset [rad] for an action of 1. Every skill must use it, so that policies can be swapped."""

REVO2_MOTORS = {
    # joints: (effort limit [Nm], velocity limit [rad/s])
    ".*_thumb_metacarpal_joint": (0.5, 2.618),
    ".*_thumb_proximal_joint": (1.1, 2.53),
    ".*_(index|middle|ring|pinky)_proximal_joint": (2.0, 2.268),
}
"""Motor limits from the URDF."""

BOOSTER_T2_CFG = ArticulationCfg(
    spawn=UrdfFileCfg(
        asset_path=str(PLAYGROUND_ASSETS_DIR / "robots" / "booster_t2" / "T2_31dof.urdf"),
        fix_base=False,
        joint_drive=UrdfFileCfg.JointDriveCfg(gains=UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.98),
        joint_pos={
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_pitch_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": -1.3,
            "right_shoulder_roll_joint": 1.3,
            "left_elbow_yaw_joint": -0.5,
            "right_elbow_yaw_joint": 0.5,
        },
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "all": ImplicitActuatorCfg(
            joint_names_expr=list(MOTORS),
            joint_effort_limit={joints: effort for joints, (effort, _, _) in MOTORS.items()},
            joint_velocity_limit={joints: velocity for joints, (_, velocity, _) in MOTORS.items()},
            stiffness=STIFFNESS,
            damping=DAMPING,
            armature={joints: armature for joints, (_, _, armature) in MOTORS.items()},
        ),
    },
)
"""Booster T2 in a slight crouch with its arms down. Motor delay and torque-speed curves are not modeled."""

BOOSTER_T2_REVO2_CFG = replace(
    BOOSTER_T2_CFG,
    spawn=replace(
        BOOSTER_T2_CFG.spawn,
        asset_path=str(PLAYGROUND_ASSETS_DIR / "robots" / "booster_t2" / "T2_31dof_Revo2Hand.urdf"),
    ),
    actuators={
        **BOOSTER_T2_CFG.actuators,
        # TODO: Booster publishes no gains for the hands. Tune these before training manipulation.
        "fingers": ImplicitActuatorCfg(
            joint_names_expr=REVO2_JOINTS,
            joint_effort_limit={joints: effort for joints, (effort, _) in REVO2_MOTORS.items()},
            joint_velocity_limit={joints: velocity for joints, (_, velocity) in REVO2_MOTORS.items()},
            stiffness=2.0,
            damping=0.1,
            armature=0.001,
        ),
        "coupled_fingers": ImplicitActuatorCfg(
            joint_names_expr=REVO2_COUPLED_JOINTS, stiffness=0.0, damping=0.0, armature=0.001
        ),
    },
)
"""Booster T2 with a five-finger Revo2 hand on each arm. Fingers stay open unless a policy controls them."""
