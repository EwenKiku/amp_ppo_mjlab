from __future__ import annotations

import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from src.assets.robots.rp1.rp1_constants import (
  RP1_ACTION_SCALE,
  RP1_FOOT_GEOM_EXPR,
  get_rp1_robot_cfg,
)
from src.tasks.amp import mdp as amp_mdp
from src.tasks.amp.mdp.sensor import FootContactSensorCfg
from src.tasks.amp.mdp import VelocityMotionCommandCfg

MOTION_DIR = str(Path(__file__).resolve().parents[4] / "assets" / "motions" / "amp" / "rp1")

MOTION_WEIGHTS = {
  "idle_turn_000_R_long_002__A548": 1.0,
  "idle_turn_000_R_long_002__A548_M": 1.0,
  "idle_turn_045_R_long_002__A548": 1.0,
  "idle_turn_045_R_long_002__A548_M": 1.0,
  "jog_forward_loop_001__A026": 1.0,
  "jog_forward_loop_003__A039": 1.0,
  "jog_forward_start_003__A026": 1.0,
  "walk_180_R_001__A327": 1.0,
  "walk_180_R_001__A327_M": 1.0,
  "walk_180_R_001__A333": 1.0,
  "walk_180_R_001__A333_M": 1.0,
  "walk_180_R_002__A347": 1.0,
  "walk_180_R_002__A347_M": 1.0,
  "walk_arc_cw_loop_001__A050": 1.0,
  "walk_arc_cw_loop_001__A050_M": 1.0,
  "walk_arc_cw_loop_001__A096": 1.0,
  "walk_arc_cw_loop_001__A096_M": 1.0,
  "walk_backward_stop_006__A022": 1.0,
  "walk_ff_stop_225_001__A052": 1.0,
  "walk_ff_stop_225_001__A052_M": 1.0,
  "walk_sideway_045_loop_001__A035": 1.0,
  "walk_sideway_045_loop_001__A035_M": 1.0,
  "walk_sideway_045_start_002__A024": 1.0,
  "walk_sideway_045_start_002__A024_M": 1.0,
  "walk_sideway_135_loop_003__A023": 1.0,
  "walk_sideway_135_loop_003__A023_M": 1.0,
}

FEET_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
KEY_BODY_NAMES = FEET_BODIES + ("left_wrist_link", "right_wrist_link")


def _observations(joints: SceneEntityCfg) -> dict[str, ObservationGroupCfg]:
  def un(x: float) -> Unoise:
    return Unoise(n_min=-x, n_max=x)
  actor = {
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, noise=un(0.2)),
    "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity, noise=un(0.05)),
    "command": ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "twist"}),
    "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel, params={"asset_cfg": joints}, noise=un(0.01)),
    "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel, params={"asset_cfg": joints}, noise=un(0.5)),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }

  critic = {
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel),
    "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
    "command": ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "twist"}),
    "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel, params={"asset_cfg": joints}),
    "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel, params={"asset_cfg": joints}),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }

  disc = {
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel),
    "joint_pos": ObservationTermCfg(func=amp_mdp.joint_pos, params={"asset_cfg": joints}),
    "joint_vel": ObservationTermCfg(func=amp_mdp.joint_vel, params={"asset_cfg": joints}),
    "key_body_pos_b": ObservationTermCfg(
      func=amp_mdp.key_body_pos_b,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=KEY_BODY_NAMES, preserve_order=True)},
    ),
  }

  disc_demo = {
    "ref_root_vel_b": ObservationTermCfg(func=amp_mdp.ref_root_vel_b, params={"command_name": "twist"}),
    "ref_root_ang_vel_b": ObservationTermCfg(func=amp_mdp.ref_root_ang_vel_b, params={"command_name": "twist"}),
    "ref_joint_pos": ObservationTermCfg(func=amp_mdp.ref_joint_pos, params={"command_name": "twist", "joint_names": None}),
    "ref_joint_vel": ObservationTermCfg(func=amp_mdp.ref_joint_vel, params={"command_name": "twist", "joint_names": None}),
    "ref_key_body_pos_b": ObservationTermCfg(func=amp_mdp.ref_key_body_pos_b, params={"command_name": "twist"}),
  }

  return {
    "actor": ObservationGroupCfg(terms=actor, enable_corruption=True, history_length=5, history_ordering="time"),
    "critic": ObservationGroupCfg(terms=critic, enable_corruption=False, history_length=5, history_ordering="time"),
    "disc": ObservationGroupCfg(terms=disc, enable_corruption=False, concatenate_dim=-1, history_length=10, flatten_history_dim=False),
    "disc_demo": ObservationGroupCfg(terms=disc_demo, enable_corruption=False, concatenate_dim=-1),
  }


def _rewards(joints: SceneEntityCfg) -> dict[str, RewardTermCfg]:
    return {
        "track_lin_vel_xy_exp": RewardTermCfg(
            func=amp_mdp.track_lin_vel_xy_yaw_frame_exp,
            weight=3.0,
            params={"command_name": "twist", "std": 0.5},
        ),
        "track_ang_vel_z_exp": RewardTermCfg(
            func=amp_mdp.track_ang_vel_z_world_exp,
            weight=3.0,
            params={"command_name": "twist", "std": 0.3},
        ),

        "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=1.0),

        "alternating_foot_touchdown": RewardTermCfg(
            func=amp_mdp.alternating_foot_touchdown,
            weight=2.0,
            params={
                "command_name": "twist",
                "sensor_name": "feet_contact",
                "min_air_time": 0.12,
                "max_air_time": 0.6,
                "command_threshold": 0.05,
                "double_support_window": 0.20,
                "double_support_cost": 1.0,
                "max_flight_time": 0.20,
                "contact_force_threshold": 10.0,
                "touchdown_reward": 0.25,
                "min_progress_ratio": 0.25,
            },
        ),

        "commanded_still": RewardTermCfg(
            func=amp_mdp.commanded_still_penalty,
            weight=-1.5,
            params={
                "command_name": "twist",
                "still_speed": 0.05,
                "still_yaw_rate": 0.1,
                "linear_command_threshold": 0.05,
                "yaw_command_threshold": 0.1,
                "min_progress_ratio": 0.5,
            },
        ),
        "stand_still_without_cmd": RewardTermCfg(
            func=amp_mdp.stand_still_posture,
            weight=-1.5,
            params={
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "arm_asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_joint"),
                ),
                "hip_roll_asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_roll_joint"),
                "arm_scale": 0.5,
                "hip_roll_scale": 3.0,
                "transition_s": 0.4,
            },
        ),

        "lin_vel_z_l2": RewardTermCfg(
            func=amp_mdp.lin_vel_z_l2, weight=-0.1, params={"use_upright": False}
        ),
        "ang_vel_xy_l2": RewardTermCfg(
            func=amp_mdp.ang_vel_xy_l2, weight=-0.1, params={"use_upright": False}
        ),
        "flat_orientation_l2": RewardTermCfg(
            func=envs_mdp.flat_orientation_l2, weight=-1.0
        ),
        "joint_vel_l2": RewardTermCfg(
            func=envs_mdp.joint_vel_l2,
            weight=-2e-4,
            params={"asset_cfg": joints},
        ),
        "joint_acc_l2": RewardTermCfg(
            func=envs_mdp.joint_acc_l2,
            weight=-1e-7,
            params={"asset_cfg": joints},
        ),
        "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.05),
        "joint_energy": RewardTermCfg(func=amp_mdp.energy, weight=-1e-4),
        "joint_torques_l2": RewardTermCfg(func=amp_mdp.joint_torques_l2, weight=-1e-5),

        "joint_pos_limits": RewardTermCfg(
            func=envs_mdp.joint_pos_limits,
            weight=-10.0,
            params={"asset_cfg": joints},
        ),

        "landing_velocity": RewardTermCfg(
            func=amp_mdp.landing_velocity,
            weight=-0.05,
            params={
                "sensor_name": "feet_contact",
                "normal_weight": 10.0,
                "tangential_weight": 2.0,
                "contact_force_threshold": 120.0,
            },
        ),
        "feet_slide": RewardTermCfg(
            func=amp_mdp.feet_slide,
            weight=-0.3,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_BODIES, preserve_order=True),
                "contact_history_length": 3,
                "sensor_name": "feet_contact",
            },
        ),
        # A stub costs 0.04 for that step. Normal push-off stays under this ratio.
        "feet_stumble": RewardTermCfg(
            func=amp_mdp.feet_stumble,
            weight=-2.0,
            params={"sensor_name": "feet_contact", "ratio": 5.0},
        ),

        "undesired_contacts": RewardTermCfg(
            func=amp_mdp.undesired_contacts,
            weight=-5.0,
            params={"sensor_name": "base_contact", "threshold": 1.0},
        ),

    }


def _events(play: bool) -> dict[str, EventTermCfg]:
  if play:
    return {
      "reset_base": EventTermCfg(
        func=envs_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
      ),
      "reset_robot_joints": EventTermCfg(
          func=envs_mdp.reset_joints_by_offset,
          mode="reset",
          params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
      ),
    }
  return {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(RP1_FOOT_GEOM_EXPR,)),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,
      },
    ),

    "add_base_mass": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("waist_yaw_link",)),
        "operation": "add",
        "ranges": (-2.0, 2.0),
      },
    ),

    "randomize_rigid_body_com": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("waist_yaw_link",)),
        "operation": "add",
        "ranges": {0: (-0.04, 0.04), 1: (-0.04, 0.04), 2: (-0.04, 0.04)},
      },
    ),

    "scale_link_mass": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("left_.*_link", "right_.*_link")),
        # e^{2α} is the mass scale; inertia scales by the same factor.
        "alpha_range": (0.5 * math.log(0.8), 0.5 * math.log(1.2)),
      },
    ),

    "scale_actuator_gains": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.pd_gains,
      params={"kp_range": (0.75, 1.25), "kd_range": (0.75, 1.25), "operation": "scale"},
    ),


    "scale_joint_friction": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.joint_friction,
      params={"ranges": (0.5, 1.5), "operation": "scale"},
    ),

    "scale_joint_armature": EventTermCfg(
      mode="startup",
      func=envs_mdp.dr.joint_armature,
      params={"ranges": (0.8, 1.2), "operation": "scale"},
    ),


    "randomize_joint_default_pos": EventTermCfg(
      mode="startup",
      func=amp_mdp.randomize_default_joint_pos,
      params={"offset_range": (-0.01, 0.01)},
    ),

    # -- reset
    "reset_base": EventTermCfg(
      mode="reset",
      func=envs_mdp.reset_root_state_uniform,
      params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
        "velocity_range": {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
            "z": (-0.2, 0.2),
            "roll": (-0.2, 0.2),
            "pitch": (-0.2, 0.2),
            "yaw": (-0.2, 0.2),
        },
      },
    ),

    "reset_robot_joints": EventTermCfg(
      mode="reset",
      func=envs_mdp.reset_joints_by_offset,
      params={"position_range": (-0.15, 0.15), "velocity_range": (0.0, 0.0)},
    ),

    # -- interval
    "push_robot": EventTermCfg(
      mode="interval",
      func=envs_mdp.push_by_setting_velocity,
      interval_range_s=(10.0, 15.0),
      params={"velocity_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (-0.2, 0.2),
          "roll": (-0.52, 0.52),
          "pitch": (-0.52, 0.52),
          "yaw": (-0.78, 0.78),
        }
      },
    ),

    "final_obs": EventTermCfg(
      mode="step",
      func=amp_mdp.compute_final_obs,
      params={"groups": ("disc", "disc_demo")},  # 防止reset是用的obs被丢弃
    )
  }


def _scene(play: bool) -> SceneCfg:
  return SceneCfg(
    num_envs=1 if play else 4096,
    env_spacing=2.5,
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": get_rp1_robot_cfg()},
    sensors=(
      FootContactSensorCfg(
        name="feet_contact",
        primary=ContactMatch(mode="body", pattern=FEET_BODIES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force", "pos"),
        reduce="netforce",
        history_length=5,
      ),
      ContactSensorCfg(
          name="base_contact",
          primary=ContactMatch(mode="body", pattern=( ".*_hip_pitch_link", ".*_hip_roll_link", ".*_shoulder_pitch_link", ".*_elbow_link", ".*_wrist.*",), entity="robot"),
          secondary=ContactMatch(mode="body", pattern="terrain"),
          fields=("found", "force"),
          reduce="netforce",
          history_length=3,
      ),

    ),
  )


def rp1_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  joints = SceneEntityCfg("robot")
  cfg = ManagerBasedRlEnvCfg(
    decimation=4,
    episode_length_s=20.0,
    scene=_scene(play),
    observations=_observations(joints),
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=dict(RP1_ACTION_SCALE),
        use_default_offset=True,
      ),
    },
    commands={
      "twist": VelocityMotionCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 5.0),
        rel_standing_envs=0.2,
        rel_heading_envs=0.1,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=play,
        ranges=UniformVelocityCommandCfg.Ranges(
          lin_vel_x=(-0.6, 2.5),
          lin_vel_y=(-0.6, 0.6),
          ang_vel_z=(-1.5, 1.5),
          heading=(-math.pi, math.pi),
        ),
        motion_dir=MOTION_DIR,
        motion_weights=dict(MOTION_WEIGHTS),
        key_body_names=KEY_BODY_NAMES,
        random_fetch=False,
        velocity_matching=True,
        standing_threshold=0.05,
        target_fps=None,
        quaternion_order="wxyz",
        velocity_window_s=1.0,
        velocity_stride_s=0.25,
        velocity_scales=(0.25, 0.25, 0.5),
        velocity_temperature=0.5,
      ),
    },
    events=_events(play),
    rewards=_rewards(joints),
    terminations={
      "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
      "base_contact": TerminationTermCfg(
        func=vel_mdp.illegal_contact,
        params={"sensor_name": "base_contact", "force_threshold": 1.0},
      ),
      "base_height": TerminationTermCfg(
        func=envs_mdp.root_height_below_minimum, params={"minimum_height": 0.35}
      ),
      "bad_orientation": TerminationTermCfg(
        func=envs_mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
      ),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      njmax=300,
      nconmax=128,
      mujoco=MujocoCfg(timestep=0.005, iterations=30, ls_iterations=50),
    ),
  )

  if play:
    cfg.episode_length_s = 40.0
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.rel_standing_envs = 0.0
    twist.rel_heading_envs = 0.0
    twist.ranges.lin_vel_x = (0.3, 0.5)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    # twist.ranges.heading = (0.0, 0.0)
    cfg.observations["actor"].enable_corruption = False
    cfg.terminations.pop("base_contact", None)
  return cfg
