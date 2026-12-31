# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Walking over rough terrain with a depth camera, for the Booster T2.

A teacher that is given the terrain heights is trained with reinforcement learning. The student then learns to
imitate it from proprioception and depth images. Both extend the robot's blind task.
"""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg, RayCasterCfg, patterns
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.utils.tensor_processors import TensorProcessorCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab_tasks.core.velocity import velocity_env_cfg as velocity
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from Playground import mdp
from Playground.robots import booster_t2 as t2
from Playground.terrains import ROUGH_TERRAINS_CFG

from ..blind_locomotion import env_cfg as blind

TORSO_PATH = f"{{ENV_REGEX_NS}}/Robot/{t2.TORSO_PRIM}"

# Newton has no near clipping plane, so a camera inside the robot's shell would only see the shell. Culling back faces
# lets it look out. "max" reports rays that hit nothing as far away instead of as distance zero.
NEWTON_RENDERER_CFG = NewtonWarpRendererCfg(enable_backface_culling=True, depth_clipping_behavior="max")

DEPTH_MAX_RANGE = 3.0
CAMERA_FOV = 87.0
"""Horizontal field of view [deg]. TODO: this is the G1 camera's value; replace it with the T2 camera's."""
CAMERA_POS = (0.12037, 0.035, -0.04486)
CAMERA_ROT = (0.0, 0.36654, 0.0, 0.93040)
"""The T2's waist stereo camera, as placed in Booster's URDF: on the trunk, looking 43 degrees down."""

##
# Teacher
##


@configclass
class TeacherSceneCfg(blind.SceneCfg):
    """Robot on rough terrain, with a scanner that measures the ground height around it."""

    terrain = velocity.MySceneCfg().terrain
    terrain.terrain_generator = ROUGH_TERRAINS_CFG
    height_scanner = RayCasterCfg(
        prim_path=TORSO_PATH,
        update_period=0.02,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class TeacherObservationsCfg:
    """Current robot state and terrain heights."""

    @configclass
    class HeightScanCfg(ObsGroup):
        """Terrain heights relative to the robot."""

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )
        enable_corruption = True
        concatenate_terms = True

    proprio: blind.ObservationsCfg.ProprioCfg = blind.ObservationsCfg.ProprioCfg()
    height_scan: HeightScanCfg = HeightScanCfg()


@configclass
class TeacherRewardsCfg(blind.RewardsCfg):
    """Blind-walking rewards plus terrain-aware terms."""

    lin_vel_z_l2 = None  # climbing needs vertical motion
    root_height = RewTerm(
        func=mdp.pelvis_height_deficit_l2,
        weight=-10.0,
        params={
            "target_height": 0.83,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    root_downward_speed = RewTerm(func=mdp.root_downward_speed_l2, weight=-1.0, params={"speed_limit": 0.5})
    feet_support_edge = RewTerm(
        func=mdp.feet_support_edge_distance,
        weight=-5.0,
        params={
            "sensor_cfg": blind.FEET_CONTACT,
            "asset_cfg": blind.FEET_BODIES,
            "sole_size": t2.SOLE_SIZE,
            "sole_offset": t2.SOLE_OFFSET,
        },
    )


@configclass
class TeacherTerminationsCfg(blind.TerminationsCfg):
    """Also end the episode when the robot has collapsed."""

    root_height = DoneTerm(
        func=mdp.pelvis_below_terrain_clearance,
        params={
            "minimum_height": -math.inf,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )


@configclass
class TeacherCurriculumCfg(velocity.CurriculumCfg):
    """Move to harder terrain with progress, and switch on the height termination after 500 iterations."""

    root_height = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "terminations.root_height.params.minimum_height",
            "modify_fn": mdp.set_value_after_steps,
            "modify_params": {"value": 0.58, "num_steps": 12000},
        },
    )


@configclass
class TeacherEnvCfg(blind.BlindEnvCfg):
    """Teacher that is given the terrain heights around the robot."""

    seed = 42
    scene: TeacherSceneCfg = TeacherSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: TeacherObservationsCfg = TeacherObservationsCfg()
    rewards: TeacherRewardsCfg = TeacherRewardsCfg()
    terminations: TeacherTerminationsCfg = TeacherTerminationsCfg()
    curriculum: TeacherCurriculumCfg = TeacherCurriculumCfg()


##
# Student
##


@configclass
class StudentSceneCfg(TeacherSceneCfg):
    """Teacher scene with the depth camera and its mirror image, which is only used for training."""

    @configclass
    class DepthCameraCfg(CameraCfg):
        """Depth camera on the upper body."""

        update_period = 0.0
        update_latest_camera_pose = True
        renderer_cfg = MultiBackendRendererCfg(newton_warp=NEWTON_RENDERER_CFG, default=NEWTON_RENDERER_CFG)
        width = 64
        height = 38
        data_types = ["distance_to_image_plane"]
        spawn = PinholeCameraCfg(
            focal_length=1.93,
            horizontal_aperture=2.0 * 1.93 * math.tan(math.radians(CAMERA_FOV / 2.0)),
            clipping_range=(0.05, 10.0),
        )

    depth_camera = DepthCameraCfg(
        prim_path=f"{TORSO_PATH}/depth_camera",
        offset=CameraCfg.OffsetCfg(pos=CAMERA_POS, rot=CAMERA_ROT, convention="world"),
    )
    depth_camera_mirror = DepthCameraCfg(
        prim_path=f"{TORSO_PATH}/depth_camera_mirror",
        offset=CameraCfg.OffsetCfg(
            pos=(CAMERA_POS[0], -CAMERA_POS[1], CAMERA_POS[2]), rot=CAMERA_ROT, convention="world"
        ),
    )


@configclass
class StudentObservationsCfg(TeacherObservationsCfg):
    """Proprioception history and depth for the student, and noise-free inputs for the teacher."""

    @configclass
    class DepthCfg(ObsGroup):
        """Last three depth images, scaled to [0, 1]."""

        depth = ObsTerm(
            func=mdp.image_depth,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "data_type": "distance_to_image_plane",
                "normalize": False,
                "frame_stack": 3,
                "channel_first": True,
            },
            tensor_processors=[TensorProcessorCfg(func=mdp.clean_depth, params={"max_range": DEPTH_MAX_RANGE})],
            clip=(0.0, DEPTH_MAX_RANGE),
            scale=1.0 / DEPTH_MAX_RANGE,
        )
        enable_corruption = False
        concatenate_terms = True

    proprio_history: blind.ObservationsCfg.ProprioHistoryCfg = blind.ObservationsCfg.ProprioHistoryCfg()
    depth: DepthCfg = DepthCfg()
    depth_mirror: DepthCfg = DepthCfg()

    def __post_init__(self):
        self.proprio.enable_corruption = False
        self.height_scan.enable_corruption = False
        self.depth_mirror.depth.params["sensor_cfg"] = SceneEntityCfg("depth_camera_mirror")


@configclass
class StudentEnvCfg(TeacherEnvCfg):
    """Student that sees the terrain only through the depth camera."""

    scene: StudentSceneCfg = StudentSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: StudentObservationsCfg = StudentObservationsCfg()
