# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 with 29 body joints and two 7-joint Dex3 hands."""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

##
# Names
##

TORSO = "torso_link"
"""Upper-body link. The robot's root is the pelvis, below the waist."""
TORSO_PRIM = "torso_link"
"""Path of the upper-body link below the robot's prim."""
FEET = ".*_ankle_roll_link"

BODY_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
"""Joints controlled by the locomotion policies, in the order of their inputs and outputs.

Trained checkpoints depend on this order, so do not change it. Finger joints do not belong here.
"""

HIPS_AND_KNEES = [".*_hip_.*", ".*_knee_joint"]
HIPS_ROLL_YAW = [".*_hip_roll_joint", ".*_hip_yaw_joint"]
ANKLES = [".*_ankle_pitch_joint", ".*_ankle_roll_joint"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARMS = [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
FINGERS = [".*_hand_.*_joint"]
"""Joints of the hands, for manipulation policies."""

##
# Geometry
##

SOLE_SIZE = (0.2031, 0.0655, 0.0185)
"""Length, width and thickness of the sole [m]."""
SOLE_OFFSET = (0.0359, 0.0, -0.0252)
"""Center of the sole in the foot link's frame [m]."""

##
# Control
##

ACTION_SCALE = {
    ".*_hip_pitch_joint": 0.11,
    ".*_hip_(roll|yaw)_joint": 0.1467,
    ".*_knee_joint": 0.1738,
    ".*_ankle_.*_joint": 0.625,
    "waist_yaw_joint": 0.11,
    "waist_(roll|pitch)_joint": 0.0625,
    ".*_shoulder_.*_joint": 0.1563,
    ".*_elbow_joint": 0.1563,
    ".*_wrist_roll_joint": 0.1563,
    ".*_wrist_(pitch|yaw)_joint": 0.0313,
}
"""Joint offset [rad] for an action of 1. Every skill must use it, so that policies can be swapped."""
FINGER_ACTION_SCALE = 0.0153
"""Isaac Lab's value for the finger joints. It only allows small motions, so manipulation will need a larger one."""

UNITREE_G1_CFG = ArticulationCfg(
    spawn=UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/G1/g1_29dof.usd",
        variants={"Colliders": "minimal"},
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
        pos=(0.0, 0.0, 0.793),
        joint_pos={
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_elbow_joint": 0.87,
            ".*_shoulder_pitch_joint": 0.35,
            "left_shoulder_roll_joint": 0.16,
            "right_shoulder_roll_joint": -0.16,
        },
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_joint", "waist_yaw_joint"],
            joint_effort_limit=300.0,
            stiffness={
                ".*_hip_pitch_joint": 200.0,
                ".*_hip_roll_joint": 150.0,
                ".*_hip_yaw_joint": 150.0,
                ".*_knee_joint": 200.0,
                "waist_yaw_joint": 200.0,
            },
            damping=5.0,
            armature=0.01,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_.*"], joint_effort_limit=20.0, stiffness=20.0, damping=2.0, armature=0.01
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            joint_effort_limit=50.0,
            stiffness=200.0,
            damping=5.0,
            armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
            joint_effort_limit=300.0,
            stiffness=40.0,
            damping=10.0,
            armature=0.01,
        ),
        "hands": ImplicitActuatorCfg(
            joint_names_expr=[".*_hand_.*"], joint_effort_limit=300.0, stiffness=40.0, damping=10.0, armature=0.001
        ),
    },
)
"""Same robot, pose and gains as Isaac Lab's ``Isaac-Velocity-Rough-G1-29DoF`` task."""
