# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Blind walking for the Booster T2: track velocity commands on flat ground using proprioception only."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.core.velocity import velocity_env_cfg as velocity

from Playground import mdp
from Playground.robots import booster_t2 as t2

FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=t2.FEET)
FEET_BODIES = SceneEntityCfg("robot", body_names=t2.FEET)
BODY_JOINTS = SceneEntityCfg("robot", joint_names=t2.BODY_JOINTS, preserve_order=True)


@configclass
class SceneCfg(velocity.MySceneCfg):
    """Booster T2 on a flat plane."""

    robot = replace(t2.BOOSTER_T2_REVO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{t2.TORSO_PRIM}(/.*_link)?",
        history_length=3,
        track_air_time=True,
        update_period=0.005,
    )
    height_scanner = None
    terrain = velocity.MySceneCfg().terrain
    terrain.terrain_type = "plane"
    terrain.terrain_generator = None


@configclass
class CommandsCfg(velocity.CommandsCfg):
    """Walk forward at up to 1 m/s while turning."""

    def __post_init__(self):
        self.base_velocity.vel_yaw_success_threshold = 0.8
        self.base_velocity.marker_pos_offset = (0.0, 0.0, 0.9)
        self.base_velocity.ranges.lin_vel_x = (0.0, 1.0)
        self.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)


@configclass
class ActionsCfg:
    """Position targets for the body joints, around the default pose. The hands stay open."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=t2.BODY_JOINTS,
        preserve_order=True,
        scale=t2.ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Proprioception for the policy, and the true state for the critic."""

    @configclass
    class ProprioCfg(velocity.ObservationsCfg.PolicyCfg):
        """Current robot state, including the base velocity that a real robot cannot measure."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": BODY_JOINTS}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": BODY_JOINTS}, noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        height_scan = None

    @configclass
    class ProprioHistoryCfg(ProprioCfg):
        """Last five frames of what a real robot can measure."""

        base_lin_vel = None
        history_length = 5

    proprio: ProprioCfg = ProprioCfg()
    proprio_history: ProprioHistoryCfg = ProprioHistoryCfg()

    def __post_init__(self):
        self.proprio.enable_corruption = False


@configclass
class EventsCfg(velocity.EventsCfg):
    """Randomization and resets."""

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=t2.TORSO),
            "mass_distribution_params": (1 / 1.25, 1.25),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    base_com = None
    base_external_force_torque = None
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )


@configclass
class RewardsCfg:
    """Velocity tracking plus penalties that shape the gait."""

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # -- gait
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=1.0,
        params={"command_name": "base_velocity", "sensor_cfg": FEET_CONTACT, "threshold": 0.4},
    )
    # Without this penalty, Isaac Lab's G1 teacher learned to hop instead of walking.
    feet_flight = RewTerm(func=mdp.feet_flight, weight=-4.0, params={"sensor_cfg": FEET_CONTACT})
    feet_slide = RewTerm(
        func=mdp.feet_slide, weight=-0.5, params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET_BODIES}
    )

    # -- body motion
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)

    # -- effort and smoothness
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.25e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.HIPS_AND_KNEES)},
    )
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.HIPS_AND_KNEES + t2.ANKLES)},
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.ANKLES)},
    )

    # -- posture: stay near the default pose in joints that walking does not need
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.HIPS_ROLL_YAW)},
    )
    joint_deviation_waist = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.WAIST)},
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.ARMS)},
    )
    joint_deviation_head = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=t2.HEAD)},
    )


@configclass
class TerminationsCfg:
    """End the episode on timeout or when the upper body touches something."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    torso_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=t2.TORSO), "threshold": 1.0},
    )


@configclass
class BlindEnvCfg(velocity.LocomotionVelocityRoughEnvCfg):
    """Booster T2 walking on flat ground without a camera or terrain information."""

    sim: SimulationCfg = replace(velocity.VELOCITY_SIM_CFG, physics=velocity.RoughPhysicsCfg())
    sim.physics.newton_mjwarp.solver_cfg.njmax = 300
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: velocity.CurriculumCfg = velocity.CurriculumCfg(terrain_levels=None)
