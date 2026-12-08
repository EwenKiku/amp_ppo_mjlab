"""Locomotion rewards and regularizers for AMP."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactSensor
  from src.tasks.amp.mdp.sensor import FootContactSensor

_ROBOT = SceneEntityCfg("robot")


def contact_history(env: ManagerBasedRlEnv, sensor_name: str, length: int | None = None):
  """[B, F] bool: contact force > 1 N in any of the last ``length`` substeps."""
  sensor: ContactSensor = env.scene[sensor_name]
  hist = sensor.data.force_history
  assert hist is not None, f"{sensor_name} needs history_length > 0"
  if length is not None:
    hist = hist[:, :, :length]
  return hist.norm(dim=-1).amax(dim=-1) > 1.0


def contact_index_for_bodies(
  env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg
) -> list[int]:
  """Sensor columns ordered like ``asset_cfg`` bodies.

  Contact patterns are resolved in model order. A body config with
  ``preserve_order=True`` follows its name list, so the two sequences can
  disagree. Pi Plus ankles are right then left in the XML and left then
  right in ``FEET``.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.body_ids
  if isinstance(ids, slice):
    body_names = asset.body_names[ids]
  else:
    body_names = tuple(asset.body_names[i] for i in ids)
  primary = list(sensor.primary_names)
  return [primary.index(name) for name in body_names]


def energy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.abs(tau * vel), dim=-1)


def joint_torques_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  tau = env.scene[asset_cfg.name].data.qfrc_actuator[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(tau), dim=1)


def joint_deviation_l1(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  angle = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  return torch.sum(torch.abs(angle), dim=1)


def feet_slide(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
  contact_history_length: int | None = 3,
) -> torch.Tensor:
  contacts = contact_history(env, sensor_name, contact_history_length)
  contacts = contacts[:, contact_index_for_bodies(env, sensor_name, asset_cfg)]
  asset: Entity = env.scene[asset_cfg.name]
  vel_xy = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
  return torch.sum(vel_xy.norm(dim=-1) * contacts, dim=1)


def undesired_self_contacts(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of bodies with > 1 N self-contact force in the recent history."""
  return contact_history(env, sensor_name).float().sum(dim=1)


def upright_factor(env: ManagerBasedRlEnv) -> torch.Tensor:
  """``clamp(-g_z, 0, 0.7) / 0.7``: fades task terms out while falling."""
  g_z = env.scene["robot"].data.projected_gravity_b[:, 2]
  return torch.clamp(-g_z, 0.0, 0.7) / 0.7


def command_norm(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd = env.command_manager.get_command(command_name)
  return torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])


def _twist_stationary(cmd: torch.Tensor, threshold: float) -> torch.Tensor:
  return (torch.linalg.norm(cmd[:, :2], dim=1) < threshold) & (torch.abs(cmd[:, 2]) < threshold)


def track_lin_vel_xy_yaw_frame_exp(
  env: ManagerBasedRlEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  vel_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )
  cmd = env.command_manager.get_command(command_name)
  error = torch.sum(torch.square(cmd[:, :2] - vel_yaw[:, :2]), dim=1)
  return torch.exp(-error / std**2) * upright_factor(env)


def track_ang_vel_z_world_exp(
  env: ManagerBasedRlEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  error = torch.square(cmd[:, 2] - asset.data.root_link_ang_vel_w[:, 2])
  return torch.exp(-error / std**2) * upright_factor(env)


def lin_vel_z_l2(
  env: ManagerBasedRlEnv, use_upright: bool = True, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  reward = torch.square(asset.data.root_link_lin_vel_b[:, 2])
  return reward * upright_factor(env) if use_upright else reward


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv, use_upright: bool = True, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  reward = torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)
  return reward * upright_factor(env) if use_upright else reward


class alternating_foot_touchdown:
  """Alternate single-foot steps while a velocity command is active.

  A moving command pays ``touchdown_reward`` (dt-normalized so each valid step
  delivers ``weight * touchdown_reward``) when the opposite foot lands after
  spending ``min_air_time`` to ``max_air_time`` in the air, gated smoothly by
  forward/yaw progress along the command so stepping in place cannot farm it.

  Double support up to ``double_support_window`` and running flight up to
  ``max_flight_time`` are legal and preserve swing/alternation timers. Exceeding
  either bound costs ``double_support_cost`` per substep. Stationary commands
  reset the timers and return zero.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    if not 0 < cfg.params["min_air_time"] <= cfg.params["max_air_time"]:
      raise ValueError("Expected 0 < min_air_time <= max_air_time")
    if cfg.params.get("double_support_cost", 1.0) < 0:
      raise ValueError("double_support_cost must be non-negative")
    if cfg.params.get("double_support_window", 0.20) < 0:
      raise ValueError("double_support_window must be non-negative")
    if cfg.params.get("max_flight_time", 0.20) < 0:
      raise ValueError("max_flight_time must be non-negative")
    if cfg.params.get("contact_force_threshold", 10.0) <= 0:
      raise ValueError("contact_force_threshold must be positive")
    if cfg.params.get("touchdown_reward", 0.25) < 0:
      raise ValueError("touchdown_reward must be non-negative")
    self.last_foot = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    # -1 excludes partial swings after a reset or invalid flight; 0 denotes ground contact.
    self.swing_steps = self.last_foot.new_full((env.num_envs, 2), -1)
    self.double_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.flight_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.last_foot[ids] = -1
    self.swing_steps[ids] = -1
    self.double_steps[ids] = 0
    self.flight_steps[ids] = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str,
    min_air_time: float,
    max_air_time: float,
    command_threshold: float = 0.05,
    double_support_cost: float = 1.0,
    double_support_window: float = 0.20,
    max_flight_time: float = 0.20,
    contact_force_threshold: float = 10.0,
    touchdown_reward: float = 0.25,
    min_progress_ratio: float = 0.25,
  ) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    history = sensor.data.force_history
    n = env.cfg.decimation
    if history is None or history.shape[1] != 2 or history.shape[2] < n:
      raise ValueError("Alternating touchdowns require two feet and a full control step of force history")
    contacts = history[:, :, :n].square().sum(dim=-1) > (contact_force_threshold ** 2)
    cmd = env.command_manager.get_command(command_name)
    if cmd is None:
      moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
      progress_gate = torch.zeros(env.num_envs, device=env.device)
    else:
      moving = ~_twist_stationary(cmd, command_threshold)
      vel_yaw = _yaw_frame_lin_vel_xy(env)
      cmd_speed = torch.linalg.norm(cmd[:, :2], dim=1)
      lin_dir = cmd[:, :2] / cmd_speed.clamp_min(1e-6).unsqueeze(-1)
      lin_req = (cmd_speed * max(min_progress_ratio, 1e-6)).clamp_min(command_threshold)
      lin_gate = torch.where(
        cmd_speed >= command_threshold,
        ((vel_yaw * lin_dir).sum(dim=-1) / lin_req).clamp(0.0, 1.0),
        torch.zeros_like(cmd_speed),
      )
      wz = env.scene["robot"].data.root_link_ang_vel_w[:, 2]
      cmd_yaw = cmd[:, 2].abs()
      yaw_req = (cmd_yaw * max(min_progress_ratio, 1e-6)).clamp_min(command_threshold)
      yaw_gate = torch.where(
        cmd_yaw >= command_threshold,
        ((wz * cmd[:, 2].sign()) / yaw_req).clamp(0.0, 1.0),
        torch.zeros_like(cmd_yaw),
      )
      progress_gate = torch.maximum(lin_gate, yaw_gate)

    dt_p = env.physics_dt
    max_double_steps = int(round(double_support_window / dt_p))
    double_cap = max(max_double_steps * 2, 1)
    max_flight_steps = int(round(max_flight_time / dt_p))
    touchdown_count = torch.zeros(env.num_envs, device=env.device)
    illegal_steps = torch.zeros(env.num_envs, device=env.device)
    # Process oldest first so a support exchange inside a policy step is timed correctly.
    for contact in reversed(contacts.unbind(dim=-1)):
      air_time = self.swing_steps * dt_p
      landed = contact & (self.swing_steps > 0)
      in_window = (air_time >= min_air_time - 1e-6) & (air_time <= max_air_time + 1e-6)
      foot = landed[:, 1].long()
      valid = moving & (landed[:, 0] ^ landed[:, 1]) & (landed & in_window).any(dim=1)
      touchdown_count += (valid & (self.last_foot >= 0) & (foot != self.last_foot)).float()
      self.last_foot = torch.where(valid, foot, self.last_foot)

      both_down = contact[:, 0] & contact[:, 1]
      in_flight = ~contact[:, 0] & ~contact[:, 1]
      single_support = contact[:, 0] ^ contact[:, 1]

      next_double = torch.where(
        both_down,
        (self.double_steps + 1).clamp_max(double_cap),
        (self.double_steps - 1).clamp_min(0),
      )
      self.double_steps = torch.where(moving, next_double, torch.zeros_like(self.double_steps))

      next_flight = torch.where(in_flight, self.flight_steps + 1, torch.zeros_like(self.flight_steps))
      self.flight_steps = torch.where(moving, next_flight, torch.zeros_like(self.flight_steps))

      in_grace = both_down & (self.double_steps <= max_double_steps)
      valid_flight = in_flight & (self.flight_steps <= max_flight_steps)
      swinging_foot = ~contact & (self.swing_steps >= 0) & (air_time <= max_air_time)
      in_swing = single_support & swinging_foot.any(dim=1)
      illegal_steps += (moving & ~in_grace & ~in_swing & ~valid_flight).float()

      keep_state = moving & (contact.any(dim=1) | valid_flight)
      self.last_foot.masked_fill_(~keep_state | (landed.any(dim=1) & ~valid), -1)
      swinging = keep_state[:, None] & (self.swing_steps >= 0)
      self.swing_steps = torch.where(contact, 0, torch.where(swinging, self.swing_steps + 1, -1))

    pos = (touchdown_reward / env.step_dt) * touchdown_count * progress_gate
    neg = double_support_cost * (illegal_steps / n)
    return (pos - neg) * upright_factor(env)


def feet_stumble(env: ManagerBasedRlEnv, sensor_name: str, ratio: float = 5.0) -> torch.Tensor:
  """1 when any foot's horizontal force exceeds ``ratio`` times its vertical force."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  horizontal = torch.norm(force[..., :2], dim=-1)
  vertical = torch.abs(force[..., 2])
  return torch.any(horizontal > ratio * vertical, dim=-1).float()


class landing_velocity:
  """Squared sole speed at touchdown, summed over the control step.

  The foot sensor records contact-point velocity on every physics substep.
  A landing is the substep where vertical force crosses ``contact_force_threshold``.
  Feet start as already in contact, so the spawn pose is not a landing.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.in_contact: torch.Tensor | None = None

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if self.in_contact is None:
      return
    self.in_contact[slice(None) if env_ids is None else env_ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    normal_weight: float = 10.0,
    tangential_weight: float = 2.0,
    contact_force_threshold: float = 50.0,
  ) -> torch.Tensor:
    sensor: FootContactSensor = env.scene[sensor_name]
    forces = sensor.data.force_history
    n = env.cfg.decimation
    if forces is None or forces.shape[2] <= n:
      raise ValueError("Landing velocity needs one force sample before the control step.")
    contact = forces[:, :, :n, 2].abs() > contact_force_threshold
    if self.in_contact is None:
      self.in_contact = torch.ones(
        env.num_envs, contact.shape[1], dtype=torch.bool, device=env.device
      )
    previous = torch.cat((contact[:, :, 1:], self.in_contact.unsqueeze(-1)), dim=-1)
    landing = (contact & ~previous).float()
    normal_sq = (sensor.down_speed[:, :, :n].square() * landing).sum(dim=(1, 2))
    tangential_sq = (sensor.planar_speed[:, :, :n].square() * landing).sum(dim=(1, 2))
    self.in_contact = contact[:, :, 0]
    return normal_weight * normal_sq + tangential_weight * tangential_sq


def _yaw_frame_lin_vel_xy(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  heading = yaw_quat(asset.data.root_link_quat_w)
  return quat_apply_inverse(heading, asset.data.root_link_lin_vel_w)[:, :2]


def twist_tracking_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Squared twist error. The penalty and its slope both grow with the gap.

  ``std`` only puts planar speed (m/s), yaw rate (rad/s), and the
  stationary RMS joint deviation (rad) on one scale. An isolated error of
  one std contributes 1; the derivative with respect to that error is
  ``2 * error / std**2`` and keeps growing as the gap gets larger.
  """
  if std <= 0:
    raise ValueError("std must be positive")
  cmd = env.command_manager.get_command(command_name)
  if cmd is None:
    return torch.zeros(env.num_envs, device=env.device)
  asset: Entity = env.scene[asset_cfg.name]
  linear_error = _yaw_frame_lin_vel_xy(env, asset_cfg) - cmd[:, :2]
  yaw_error = asset.data.root_link_ang_vel_w[:, 2] - cmd[:, 2]
  error_sq = linear_error.square().sum(dim=1) + yaw_error.square()

  ids = asset_cfg.joint_ids
  pose_error = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  stationary = _twist_stationary(cmd, command_threshold)
  # This is the standing target. AMP reads the flag and skips these steps.
  env.extras["amp_skip_style"] = stationary
  error_sq = error_sq + torch.where(stationary, pose_error.square().mean(dim=1), 0.0)
  return error_sq / std**2


def commanded_still_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  still_speed: float = 0.05,
  still_yaw_rate: float = 0.1,
  linear_command_threshold: float = 0.05,
  yaw_command_threshold: float = 0.1,
  min_progress_ratio: float = 0.5,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Penalize making less than ``min_progress_ratio`` of a real move command."""
  command = env.command_manager.get_command(command_name)
  if command is None:
    return torch.zeros(env.num_envs, device=env.device)
  asset: Entity = env.scene[asset_cfg.name]
  vel_yaw = _yaw_frame_lin_vel_xy(env, asset_cfg)
  command_speed = torch.linalg.norm(command[:, :2], dim=1)
  direction = command[:, :2] / command_speed.clamp_min(1e-6).unsqueeze(-1)
  progress = (vel_yaw * direction).sum(dim=-1)
  required_speed = torch.minimum(
    command_speed, (command_speed * min_progress_ratio).clamp_min(still_speed)
  ).clamp_min(1e-6)
  linear_cost = (1.0 - progress / required_speed).clamp(0.0, 1.0)
  linear_cost = linear_cost * (command_speed >= linear_command_threshold).float()
  wz = asset.data.root_link_ang_vel_w[:, 2]
  command_yaw = command[:, 2].abs()
  yaw_progress = wz * command[:, 2].sign()
  required_yaw = torch.minimum(
    command_yaw, (command_yaw * min_progress_ratio).clamp_min(still_yaw_rate)
  ).clamp_min(1e-6)
  yaw_cost = (1.0 - yaw_progress / required_yaw).clamp(0.0, 1.0)
  yaw_cost = yaw_cost * (command_yaw >= yaw_command_threshold).float()
  moving = ~env.command_manager.get_term(command_name).is_standing_env
  return torch.maximum(linear_cost, yaw_cost) * moving.float() * upright_factor(env)


class stand_still_posture:
  """Ramp a default-pose penalty after the sampler marks the env as standing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.elapsed = torch.zeros(env.num_envs, device=env.device)
    self.command_name = cfg.params["command_name"]
    self.asset_cfg = cfg.params["asset_cfg"]
    self.arm_cfg = cfg.params["arm_asset_cfg"]
    self.hip_cfg = cfg.params["hip_roll_asset_cfg"]
    self.arm_scale = float(cfg.params.get("arm_scale", 0.5))
    self.hip_roll_scale = float(cfg.params.get("hip_roll_scale", 3.0))
    self.transition_s = float(cfg.params.get("transition_s", 0.4))

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.elapsed[slice(None) if env_ids is None else env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    arm_asset_cfg: SceneEntityCfg,
    hip_roll_asset_cfg: SceneEntityCfg,
    arm_scale: float = 0.5,
    hip_roll_scale: float = 3.0,
    transition_s: float = 0.4,
  ) -> torch.Tensor:
    del command_name, asset_cfg, arm_asset_cfg, hip_roll_asset_cfg, arm_scale, hip_roll_scale, transition_s
    asset: Entity = env.scene[self.asset_cfg.name]
    standing = env.command_manager.get_term(self.command_name).is_standing_env
    scale = (self.elapsed / max(self.transition_s, 1e-6)).clamp(0.0, 1.0)
    scale = torch.where(standing, scale, torch.zeros_like(scale))
    deviation = (asset.data.joint_pos - asset.data.default_joint_pos).abs()
    total = deviation[:, self.asset_cfg.joint_ids].sum(dim=1)
    total = total - (1.0 - self.arm_scale) * deviation[:, self.arm_cfg.joint_ids].sum(dim=1)
    total = total + (self.hip_roll_scale - 1.0) * deviation[:, self.hip_cfg.joint_ids].sum(dim=1)
    self.elapsed = torch.where(standing, self.elapsed + env.step_dt, torch.zeros_like(self.elapsed))
    self._mark_amp_skip_style(env)
    return total * scale * upright_factor(env)

  def _mark_amp_skip_style(self, env: ManagerBasedRlEnv) -> None:
    """Standing commands are a pose target, so they are not style samples."""
    cmd = env.command_manager.get_command(self.command_name)
    if cmd is None:
      env.extras["amp_skip_style"] = torch.zeros(
        env.num_envs, dtype=torch.bool, device=env.device
      )
      return
    limit = float(env.command_manager.get_term(self.command_name).cfg.standing_threshold)
    env.extras["amp_skip_style"] = (torch.linalg.norm(cmd[:, :2], dim=1) < limit) & (
      cmd[:, 2].abs() < limit
    )


class alternating_footstep:
  """Pay only when the other foot lands after a long enough swing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor: ContactSensor = env.scene[cfg.params.get("sensor_name", "feet_contact")]
    self.order = torch.tensor(
      [list(sensor.primary_names).index(name) for name in ("l_ankle_roll_link", "r_ankle_roll_link")],
      device=env.device,
    )
    self.air_time = torch.zeros(env.num_envs, 2, device=env.device)
    self.flight_time = torch.zeros(env.num_envs, device=env.device)
    self.previous_contact = torch.ones(env.num_envs, 2, dtype=torch.bool, device=env.device)
    self.seen_contact = torch.zeros_like(self.previous_contact)
    self.valid_swing = torch.zeros_like(self.previous_contact)
    self.last_foot = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.flight_time[ids] = 0.0
    self.air_time[ids] = 0.0
    self.previous_contact[ids] = True
    self.seen_contact[ids] = False
    self.valid_swing[ids] = False
    self.last_foot[ids] = -1

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str = "feet_contact",
    min_air_time: float = 0.12,
    max_air_time: float = 1.2,
    reward_air_time_cap: float = 0.6,
    run_command_speed: float = 0.4,
    max_flight_time: float = 0.12,
    linear_command_threshold: float = 0.05,
    yaw_command_threshold: float = 0.1,
  ) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    contact = sensor.data.found[:, self.order] > 0
    command = env.command_manager.get_command(command_name)
    active = (~env.command_manager.get_term(command_name).is_standing_env) & (
      (torch.linalg.norm(command[:, :2], dim=-1) >= linear_command_threshold)
      | (command[:, 2].abs() >= yaw_command_threshold)
    )
    upright = upright_factor(env)
    active = active & (upright > 0.0)
    self.last_foot = torch.where(active, self.last_foot, torch.full_like(self.last_foot, -1))
    takeoff = ~contact & self.previous_contact
    self.valid_swing = torch.where(takeoff, self.seen_contact & active[:, None], self.valid_swing)
    self.flight_time = torch.where(
      contact.any(dim=1), torch.zeros_like(self.flight_time), self.flight_time + env.step_dt
    )
    allow_flight = (command[:, 0] > run_command_speed) & (self.flight_time <= max_flight_time + 1e-6)
    self.valid_swing = self.valid_swing & active[:, None] & (contact.flip(-1) | allow_flight[:, None])
    landed = contact & ~self.previous_contact
    duration = self.air_time
    valid = landed & self.valid_swing & (duration >= min_air_time - 1e-6) & (duration <= max_air_time + 1e-6)
    single_landing = valid.sum(dim=-1) == 1
    foot = valid.long().argmax(dim=-1)
    alternating = single_landing & (self.last_foot >= 0) & (foot != self.last_foot)
    credit = (duration.clamp(max=reward_air_time_cap) * valid.float()).sum(dim=-1)
    reward = credit / env.step_dt * alternating.float() * upright
    self.last_foot = torch.where(single_landing, foot, self.last_foot)
    self.air_time = torch.where(
      ~contact & active[:, None], self.air_time + env.step_dt, torch.zeros_like(self.air_time)
    )
    self.valid_swing = self.valid_swing & ~contact
    self.seen_contact = self.seen_contact | contact
    self.previous_contact = contact.clone()
    return reward


def undesired_contacts(
  env: ManagerBasedRlEnv, sensor_name: str, threshold: float = 1.0
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  return (sensor.data.force.norm(dim=-1) > threshold).float().sum(dim=-1)
