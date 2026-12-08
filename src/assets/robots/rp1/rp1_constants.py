"""RoboParty RP1 (24 DoF) entity and delayed DC motor configuration."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RP1_DIR = Path(__file__).resolve().parent
RP1_24DOF_XML = RP1_DIR / "mjcf" / "robot_24dof.xml"

RP1_FOOT_SCAN_SITES: tuple[str, str] = ("left_foot_scan", "right_foot_scan")
RP1_FOOT_GEOM_EXPR = r"^(left|right)_foot_.*_collision$"


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(RP1_24DOF_XML))
  # mjlab creates its own actuators and sensors.
  for act in list(spec.actuators):
    spec.delete(act)
  for sensor in list(spec.sensors):
    spec.delete(sensor)
  # Origins for the rough-terrain foot height scanners (IsaacLab offset x=0.025).
  for side, site_name in zip(("left", "right"), RP1_FOOT_SCAN_SITES, strict=True):
    body = spec.body(f"{side}_ankle_roll_link")
    body.add_site(name=site_name, pos=(0.025, 0.0, 0.0), size=(0.005, 0.005, 0.005))
  return spec


def rp1_actuator_cfgs() -> tuple[DcMotorActuatorCfg, ...]:
  """Build the four motor groups from the RoboParty torque-speed curves."""
  # Stall torque = plateau torque / (1 - plateau end speed / maximum speed).
  # Each group's 0–2 step delay is held for the duration of an episode.
  return (
    # Waist, hip pitch/roll and knees. Rated at 44 Nm and 8.37758 rad/s.
    DcMotorActuatorCfg(
      target_names_expr=(
        ".*_hip_pitch_joint",
        ".*_hip_roll_joint",
        ".*_knee_joint",
        "waist_roll_joint",
        "waist_yaw_joint",
      ),
      stiffness=120.0,
      damping=7.5,
      effort_limit=140.0,
      saturation_effort=140.0 / (1.0 - 8.37758 / 13.61357),
      velocity_limit=13.61357,
      armature=0.02908560,
      frictionloss=0.1,
      viscous_damping=0.01,
      delay_min_lag=0,
      delay_max_lag=2,
      delay_update_period=100_000,
      delay_per_env_phase=False,
      delay_hold_prob=0.0,
    ),
    # Hip yaw and shoulder pitch. Rated at 14 Nm and 6.28319 rad/s.
    DcMotorActuatorCfg(
      target_names_expr=(".*_hip_yaw_joint", ".*_shoulder_pitch_joint"),
      stiffness=35.0,
      damping=2.5,
      effort_limit=55.0,
      saturation_effort=55.0 / (1.0 - 6.28319 / 16.23156),
      velocity_limit=16.23156,
      armature=0.00884000,
      frictionloss=0.1,
      viscous_damping=0.01,
      delay_min_lag=0,
      delay_max_lag=2,
      delay_update_period=100_000,
      delay_per_env_phase=False,
      delay_hold_prob=0.0,
    ),
    # Ankles. Rated at 20 Nm and 6.28319 rad/s.
    DcMotorActuatorCfg(
      target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
      stiffness=25.0,
      damping=1.5,
      effort_limit=64.0,
      saturation_effort=64.0 / (1.0 - 14.66077 / 15.70796),
      velocity_limit=15.70796,
      armature=0.006266268,
      frictionloss=0.1,
      viscous_damping=0.01,
      delay_min_lag=0,
      delay_max_lag=2,
      delay_update_period=100_000,
      delay_per_env_phase=False,
      delay_hold_prob=0.0,
    ),
    # Shoulder roll/yaw, elbows and wrists. Rated at 10 Nm and 6.28319 rad/s.
    DcMotorActuatorCfg(
      target_names_expr=(
        ".*_shoulder_roll_joint",
        ".*_shoulder_yaw_joint",
        ".*_elbow_joint",
        ".*_wrist_joint",
      ),
      stiffness=12.5,
      damping=0.75,
      effort_limit=32.0,
      saturation_effort=32.0 / (1.0 - 14.66077 / 15.70796),
      velocity_limit=15.70796,
      armature=0.00313313,
      frictionloss=0.1,
      viscous_damping=0.01,
      delay_min_lag=0,
      delay_max_lag=2,
      delay_update_period=100_000,
      delay_per_env_phase=False,
      delay_hold_prob=0.0,
    ),
  )


RP1_ACTUATORS = rp1_actuator_cfgs()

# Radians per unit policy action relative to RP1_DEFAULT_JOINT_POS.
# Allow larger sagittal strides while keeping ankle and trunk corrections small.
# These gains scale the target offsets, not the joint limits or policy std.
RP1_ACTION_SCALE: dict[str, float] = {
  "(left|right)_hip_pitch_joint": 0.25,
  "(left|right)_hip_roll_joint": 0.25,
  "(left|right)_hip_yaw_joint": 0.25,
  "(left|right)_knee_joint": 0.25,
  "(left|right)_ankle_pitch_joint": 0.25,
  "(left|right)_ankle_roll_joint": 0.25,
  "waist_roll_joint": 0.25,
  "waist_yaw_joint": 0.25,
  "(left|right)_shoulder_pitch_joint": 0.25,
  "(left|right)_shoulder_roll_joint": 0.25,
  "(left|right)_shoulder_yaw_joint": 0.25,
  "(left|right)_elbow_joint": 0.25,
  "(left|right)_wrist_joint": 0.25,
}

RP1_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={RP1_FOOT_GEOM_EXPR: 3, ".*": 1},
  priority={RP1_FOOT_GEOM_EXPR: 1, ".*": 0},
)

# mjlab resolves patterns first-match-wins, so the catch-all must come last.
RP1_DEFAULT_JOINT_POS: dict[str, float] = {
  "left_hip_pitch_joint": -0.1,
  "left_knee_joint": -0.3,
  "left_ankle_pitch_joint": -0.2,
  "left_shoulder_pitch_joint": 0.2,
  "left_shoulder_roll_joint": 0.2,
  "left_elbow_joint": -1.2,
  "right_hip_pitch_joint": 0.1,
  "right_knee_joint": 0.3,
  "right_ankle_pitch_joint": -0.2,
  "right_shoulder_pitch_joint": -0.2,
  "right_shoulder_roll_joint": -0.2,
  "right_elbow_joint": 1.2,
  ".*": 0.0,
}

RP1_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.78),
  joint_pos=dict(RP1_DEFAULT_JOINT_POS),
  joint_vel={".*": 0.0},
)

RP1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=RP1_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_rp1_robot_cfg() -> EntityCfg:
  """Return a fresh RP1 entity configuration."""
  return EntityCfg(
    init_state=RP1_INIT_STATE,
    collisions=(RP1_COLLISION,),
    spec_fn=get_spec,
    articulation=RP1_ARTICULATION,
    sort_actuators=True,
  )
