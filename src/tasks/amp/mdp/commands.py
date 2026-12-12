"""Velocity command with on-demand velocity-matched AMP demonstration sampling.

The policy command is the body-frame twist from ``UniformVelocityCommand``.
During discriminator updates, ``sample_amp_demo`` draws i.i.d. reference
trajectories matching the policy mini-batch commands via a hybrid strategy:
``(1 - velocity_uniform_ratio)`` Gaussian-kernel + Gumbel-Max soft matching over
sliding-window mean velocities, and ``velocity_uniform_ratio`` clip-weighted
uniform sampling for full dataset coverage.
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


class VelocityMotionCommand(UniformVelocityCommand):
  """Sampled body-frame twist plus on-demand AMP reference trajectory sampler."""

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
    raw_history = int(env.cfg.observations["disc"].history_length or 1)
    stride = int(cfg.disc_obs_stride)
    if stride < 1:
      raise ValueError(f"disc_obs_stride must be >= 1, got {stride}.")
    self.disc_obs_stride = stride
    # Strided subsampling ending at the newest frame, matching AMPDiscriminator.get_disc_obs.
    self.num_steps = (raw_history - 1) // stride + 1
    self.min_time = (self.num_steps - 1) * stride * self.step_dt
    if cfg.velocity_window_s < self.min_time:
      raise ValueError("velocity_window_s must cover the discriminator history.")
    self.step_offsets = (
      (torch.arange(self.num_steps, device=self.device) - (self.num_steps - 1))
      * stride
      * self.step_dt
    )
    # Samples in the current episode. The logged metric is their mean.
    self._metric_count = torch.zeros(self.num_envs, device=self.device)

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

  def sample_amp_demo(self, commands: torch.Tensor) -> torch.Tensor:
    """Sample AMP demonstration trajectories ``(B, num_steps, disc_obs_dim)`` for ``commands``."""
    motion_ids, times = self.motion.sample_velocity_matched(
      commands,
      min_time=self.min_time,
      truncate_time_end=0.0,
      velocity_scales=self.cfg.velocity_scales,
      velocity_temperature=self.cfg.velocity_temperature,
      uniform_ratio=self.cfg.velocity_uniform_ratio,
      standing_threshold=self.cfg.standing_threshold,
      window_s=self.cfg.velocity_window_s,
      stride_s=self.cfg.velocity_stride_s,
    )
    return self.motion.sample_disc_trajectories(motion_ids, times, self.step_offsets)


@dataclass(kw_only=True)
class VelocityMotionCommandCfg(UniformVelocityCommandCfg):
  """Velocity command plus AMP reference dataset and batch sampling parameters."""

  motion_dir: str
  motion_weights: dict[str, float]
  key_body_names: tuple[str, ...]
  standing_threshold: float = 0.05
  """Commands and reference windows below this speed are treated as standing."""
  target_fps: float | None = 120.0
  quaternion_order: str = "wxyz"
  velocity_window_s: float = 1.0
  """Duration of each sliding window used to compute local mean velocity, in seconds."""
  velocity_stride_s: float = 0.25
  """Spacing between candidate sliding windows, in seconds."""
  velocity_scales: tuple[float, float, float] = (0.25, 0.25, 0.5)
  """Normalization scales ``(vx, vy, wz)`` for 3D velocity distance."""
  velocity_temperature: float = 0.5
  """Gaussian kernel temperature in normalized velocity distance units."""
  velocity_uniform_ratio: float = 0.3
  """Fraction of each discriminator batch sampled uniformly across clips for coverage."""
  disc_obs_stride: int = 3
  """Temporal subsampling stride (in control steps) for discriminator history windows."""

  def build(self, env: ManagerBasedRlEnv) -> VelocityMotionCommand:
    return VelocityMotionCommand(self, env)
