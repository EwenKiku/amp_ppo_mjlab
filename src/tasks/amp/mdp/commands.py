"""Velocity command with locally velocity-matched reference windows.

The policy command is the body-frame twist from ``UniformVelocityCommand``.
The live discriminator sees the last ``history_length`` control steps, ending
at the current robot state. The reference window has that same length and
ends on the current reference frame, so the two trajectories cover the same
interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

from .motion_data import MotionDataset

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

COMPONENTS = (
  "root_pos_w",
  "root_quat",
  "root_vel_w",
  "root_vel_b",
  "root_ang_vel_w",
  "root_ang_vel_b",
  "dof_pos",
  "dof_vel",
  "key_body_pos_b",
)


class VelocityMotionCommand(UniformVelocityCommand):
  """One command term: sampled twist plus the reference clip conditioned on it."""

  cfg: VelocityMotionCommandCfg

  def __init__(self, cfg: VelocityMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    robot: Entity = env.scene[cfg.entity_name]
    self.motion = MotionDataset(
      motion_dir=cfg.motion_dir,
      motion_weights=cfg.motion_weights,
      robot=robot,
      mj_model=env.sim.mj_model,
      key_body_names=cfg.key_body_names,
      device=self.device,
      target_fps=cfg.target_fps,
      default_quaternion_order=cfg.quaternion_order,
    )
    self.step_dt = env.step_dt
    # Same window length as the simulated discriminator trajectory.
    self.num_steps = int(env.cfg.observations["disc"].history_length or 1)
    self.min_time = (self.num_steps - 1) * self.step_dt
    if cfg.velocity_matching and cfg.velocity_window_s < self.min_time:
      raise ValueError("velocity_window_s must cover the discriminator history.")
    self.step_offsets = (
      torch.arange(self.num_steps, device=self.device) - (self.num_steps - 1)
    ) * self.step_dt
    self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    # Time of the newest reference frame. It lines up with the current sim step.
    self.motion_times = torch.zeros(self.num_envs, device=self.device)
    self.window_start = torch.zeros_like(self.motion_times)
    self.window_end = torch.zeros_like(self.motion_times)
    self.buffers: dict[str, torch.Tensor] = {}
    self._just_resampled: torch.Tensor | None = None
    # Samples in the current episode. The logged metric is their mean.
    self._metric_count = torch.zeros(self.num_envs, device=self.device)
    # Zeros match standing until the first real command is resolved.
    self._match_window(torch.arange(self.num_envs, device=self.device))

  def _update_metrics(self) -> None:
    """Episode mean of the per-step body-frame tracking error."""
    active = self._env.episode_length_buf > 0
    if not bool(active.any()):
      return
    xy_error = torch.norm(
      self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1
    )
    yaw_error = torch.abs(
      self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]
    )
    count = self._metric_count + active.float()
    denom = count.clamp_min(1.0)
    self.metrics["error_vel_xy"] = torch.where(
      active,
      self.metrics["error_vel_xy"] + (xy_error - self.metrics["error_vel_xy"]) / denom,
      self.metrics["error_vel_xy"],
    )
    self.metrics["error_vel_yaw"] = torch.where(
      active,
      self.metrics["error_vel_yaw"] + (yaw_error - self.metrics["error_vel_yaw"]) / denom,
      self.metrics["error_vel_yaw"],
    )
    self._metric_count = count

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    self._metric_count[env_ids] = 0.0
    return extras

  def get(self, component: str) -> torch.Tensor:
    """Reference ``component`` with shape (num_envs, num_steps, ...)."""
    return self.buffers[component]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if self._just_resampled is None:
      self._just_resampled = env_ids
    else:
      self._just_resampled = torch.unique(torch.cat((self._just_resampled, env_ids)))

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # Heading and standing are applied here, so the reference must be matched after.
    super()._update_command(env_ids)
    try:
      if env_ids is not None:
        self._match_window(env_ids)
        self._just_resampled = None
        return
      all_ids = torch.arange(self.num_envs, device=self.device)
      if self.cfg.random_fetch:
        self._match_window(all_ids)
        self._just_resampled = None
        return
      resampled = self._just_resampled
      self._just_resampled = None
      if resampled is None or resampled.numel() == 0:
        self._advance_times(all_ids)
        self._fetch(all_ids)
        return
      self._match_window(resampled)
      keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
      keep[resampled] = False
      keep_ids = keep.nonzero(as_tuple=False).flatten()
      self._advance_times(keep_ids)
      self._fetch(keep_ids)
    finally:
      self._mark_standing_disc()

  def _advance_times(self, env_ids: torch.Tensor) -> None:
    """Loop within the matched interval until the next command resample."""
    if env_ids.numel() == 0:
      return
    times = self.motion_times[env_ids] + self.step_dt
    self.motion_times[env_ids] = torch.where(
      times > self.window_end[env_ids], self.window_start[env_ids], times
    )

  def _mark_standing_disc(self) -> None:
    """Reference windows for a standing command are not discriminator samples."""
    cmd = self.vel_command_b
    limit = self.cfg.standing_threshold
    self._env.extras["amp_skip_disc"] = (torch.linalg.norm(cmd[:, :2], dim=1) < limit) & (
      cmd[:, 2].abs() < limit
    )

  def _match_window(self, env_ids: torch.Tensor) -> None:
    if env_ids.numel() == 0:
      return
    motion_ids, current, start, end = self.motion.match_velocity(
      self.vel_command_b[env_ids],
      truncate_time_end=0.0,
      min_time=self.min_time,
      velocity_scales=self.cfg.velocity_scales,
      velocity_temperature=self.cfg.velocity_temperature,
      max_distance=self.cfg.velocity_max_distance,
      standing_threshold=self.cfg.standing_threshold,
      match=self.cfg.velocity_matching,
      window_s=self.cfg.velocity_window_s,
      stride_s=self.cfg.velocity_stride_s,
    )
    self.motion_ids[env_ids] = motion_ids
    self.window_start[env_ids] = start
    self.window_end[env_ids] = end
    self.motion_times[env_ids] = current
    self._fetch(env_ids)

  def _fetch(self, env_ids: torch.Tensor) -> None:
    n = env_ids.numel()
    if n == 0:
      return
    times = self.motion_times[env_ids, None] + self.step_offsets
    state = self.motion.get_motion_state(
      self.motion_ids[env_ids].repeat_interleave(self.num_steps),
      times.reshape(-1),
    )
    for name in COMPONENTS:
      data = state[name].view(n, self.num_steps, *state[name].shape[1:])
      if name not in self.buffers:
        self.buffers[name] = torch.zeros(
          (self.num_envs, *data.shape[1:]), device=self.device, dtype=data.dtype
        )
      self.buffers[name][env_ids] = data


@dataclass(kw_only=True)
class VelocityMotionCommandCfg(UniformVelocityCommandCfg):
  """Velocity command plus the motion clip used as the AMP demonstration."""

  motion_dir: str
  motion_weights: dict[str, float]
  key_body_names: tuple[str, ...]
  random_fetch: bool = False
  """Draw a new velocity-matched frame every step. Leave this off so playback
  advances with the simulation and rematches only when the twist is resampled."""
  standing_threshold: float = 0.05
  """Commands below this speed are standing. Their reference is not an AMP sample."""
  target_fps: float | None = 120.0
  quaternion_order: str = "wxyz"
  velocity_matching: bool = True
  """Match local mean velocity to the command. When false, sample whole clips."""
  velocity_window_s: float = 1.0
  """Duration of each local velocity average, in seconds."""
  velocity_stride_s: float = 0.25
  """Spacing between candidate windows, in seconds."""
  velocity_scales: tuple[float, float, float] = (0.2, 0.2, 0.4)
  """Normalization scales ``(vx, vy, wz)`` for 3D joint velocity distance."""
  velocity_temperature: float = 0.5
  """Gaussian softmax temperature in normalized velocity distance units."""
  velocity_max_distance: float | None = None
  """Optional normalized-distance cutoff; farther commands fall back to clip priors."""

  def build(self, env: ManagerBasedRlEnv) -> VelocityMotionCommand:
    return VelocityMotionCommand(self, env)
