"""AMP motion dataset (port of ``managers/motion_data_manager.py``).

Clips are ``.pkl`` dicts with ``fps``, ``root_pos``, ``root_rot``, ``dof_pos``,
and optionally ``joint_names`` / ``quaternion_order``.  Velocities are
forward differences; key-body positions are recomputed with MuJoCo FK on the
robot model, so changing the key bodies does not require reconverting the data.
Quaternions are stored ``wxyz`` (mjlab convention).
"""

from __future__ import annotations

import math
import os
import pickle
from typing import TYPE_CHECKING, Sequence

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity


def _to_wxyz(q: np.ndarray, order: str) -> np.ndarray:
  if order == "wxyz":
    return q
  if order == "xyzw":
    return q[..., [3, 0, 1, 2]]
  raise ValueError(f"Unsupported quaternion order {order!r}.")


def _resample(data: dict, target_fps: float) -> dict:
  """Uniformly resample a clip to ``target_fps`` (lerp, slerp for ``root_rot``)."""
  src_fps = float(np.asarray(data["fps"]).reshape(-1)[0])
  n_src = len(data["root_pos"])
  duration = (n_src - 1) / src_fps
  n_dst = int(np.floor(duration * target_fps + 1e-6)) + 1
  if n_dst < 2:
    raise ValueError(f"Resampling to {target_fps:g} Hz produced {n_dst} frames.")
  t_src = np.arange(n_src) / src_fps
  t_dst = np.minimum(np.arange(n_dst) / target_fps, t_src[-1])
  i0 = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, n_src - 2)
  i1 = i0 + 1
  alpha = ((t_dst - t_src[i0]) * src_fps).astype(np.float32)

  def lerp(x):
    x = np.asarray(x, dtype=np.float32)
    a = alpha.reshape((-1,) + (1,) * (x.ndim - 1))
    return (1.0 - a) * x[i0] + a * x[i1]

  def slerp(q):
    q = np.asarray(q, dtype=np.float32)
    q0, q1 = q[i0], q[i1]
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.abs(dot).clip(-1.0, 1.0)
    a = alpha.reshape((-1,) + (1,) * (q.ndim - 1))
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    w0 = np.where(small, 1.0 - a, np.sin((1.0 - a) * theta) / np.where(small, 1.0, sin_t))
    w1 = np.where(small, a, np.sin(a * theta) / np.where(small, 1.0, sin_t))
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True).clip(1e-8, None)

  out = dict(data)
  for key, value in data.items():
    arr = np.asarray(value)
    if arr.ndim == 0 or arr.shape[0] != n_src or arr.dtype.kind not in "fc":
      continue
    out[key] = slerp(arr) if key == "root_rot" else lerp(arr)
  out["fps"] = float(target_fps)
  return out


def _vel_forward_diff(x: torch.Tensor, dt: float) -> torch.Tensor:
  vel = torch.zeros_like(x)
  vel[:-1] = (x[1:] - x[:-1]) / dt
  vel[-1] = vel[-2]
  return vel


def _ang_vel_world(quat: torch.Tensor, dt: float) -> torch.Tensor:
  """World-frame angular velocity from consecutive ``wxyz`` quaternions."""
  q0, q1 = quat[:-1], quat[1:]
  dq = quat_mul(quat_conjugate(q0), q1)
  omega_b = axis_angle_from_quat(dq) / dt
  ang = torch.zeros_like(quat[:, :3])
  ang[:-1] = quat_apply(q0, omega_b)
  ang[-1] = ang[-2]
  return ang


def _soft_velocity_weights(
  segment_vel: torch.Tensor,
  velocity: torch.Tensor,
  prior: torch.Tensor,
  usable: torch.Tensor,
  *,
  scales: tuple[float, float, float],
  temperature: float,
  standing_threshold: float,
  max_distance: float | None = None,
) -> torch.Tensor:
  """Softmax sampling weights from 3D normalized velocity distance.

  Each usable window is weighted by ``prior * exp(-d^2 / (2 * temperature^2))``,
  where ``d`` is the Euclidean distance in ``(vx, vy, wz)`` divided by ``scales``.
  Standing commands (and commands whose nearest usable window exceeds
  ``max_distance``, if set) fall back to ``prior``.
  """
  scale = velocity.new_tensor(scales)
  diff = (velocity[:, None, :] - segment_vel[None, :, :]) / scale
  dist_sq = diff.square().sum(dim=-1)

  valid = usable & (prior > 0)
  log_prior = torch.log(prior.clamp_min(1e-12))
  logits = -0.5 * dist_sq / (temperature * temperature) + log_prior[None, :]
  logits = logits.masked_fill(~valid[None, :], float("-inf"))
  weights = torch.softmax(logits, dim=-1)

  cmd_planar = velocity[:, :2].norm(dim=-1)
  cmd_yaw = velocity[:, 2].abs()
  fallback_mask = (cmd_planar < standing_threshold) & (cmd_yaw < standing_threshold)
  if max_distance is not None:
    nearest_sq = dist_sq.masked_fill(~valid[None, :], float("inf")).min(dim=-1).values
    fallback_mask = fallback_mask | (nearest_sq > max_distance * max_distance)

  if fallback_mask.any():
    fallback = prior / prior.sum().clamp_min(1e-12)
    weights = torch.where(fallback_mask[:, None], fallback[None, :], weights)
  return weights


def _slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
  """Batched slerp; ``t`` has shape (N,)."""
  dot = (q0 * q1).sum(-1)
  q1 = torch.where((dot < 0)[:, None], -q1, q1)
  dot = dot.abs().clamp(max=1.0)
  theta = torch.acos(dot)
  sin_t = torch.sin(theta)
  small = sin_t < 1e-6
  safe = torch.where(small, torch.ones_like(sin_t), sin_t)
  w0 = torch.where(small, 1.0 - t, torch.sin((1.0 - t) * theta) / safe)
  w1 = torch.where(small, t, torch.sin(t * theta) / safe)
  out = w0[:, None] * q0 + w1[:, None] * q1
  return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class MotionDataset:
  """All clips concatenated along time, sampled by weighted motion id."""

  def __init__(
    self,
    motion_dir: str,
    motion_weights: dict[str, float],
    robot: Entity,
    mj_model: mujoco.MjModel,
    key_body_names: Sequence[str],
    device: str,
    target_fps: float | None = 120.0,
    default_quaternion_order: str = "wxyz",
  ):
    if not os.path.isdir(motion_dir):
      raise FileNotFoundError(f"Motion data directory {motion_dir} does not exist.")
    self.device = device
    self.key_body_names = list(key_body_names)
    joint_names = list(robot.joint_names)
    local_ids, _ = robot.find_bodies(self.key_body_names, preserve_order=True)
    key_body_gids = robot.indexing.body_ids[local_ids].cpu().numpy()
    free_q = robot.indexing.free_joint_q_adr.cpu().numpy()
    joint_q = robot.indexing.joint_q_adr.cpu().numpy()
    if free_q.size != 7:
      raise RuntimeError("AMP motion FK requires a floating-base robot.")
    mj_data = mujoco.MjData(mj_model)

    available = {f[:-4] for f in os.listdir(motion_dir) if f.endswith(".pkl")}
    durations, dts, num_frames, weights = [], [], [], []
    root_pos, root_quat, root_vel, root_ang_vel = [], [], [], []
    dof_pos, dof_vel, key_body_pos = [], [], []

    for name, weight in motion_weights.items():
      if name not in available:
        raise ValueError(f"Motion {name!r} not found in {motion_dir}.")
      with open(os.path.join(motion_dir, f"{name}.pkl"), "rb") as f:
        raw = pickle.load(f)
      src_fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
      if target_fps is not None and abs(src_fps - target_fps) > 1e-6:
        raw = _resample(raw, float(target_fps))
      fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
      dt = 1.0 / fps
      n = len(raw["root_pos"])
      if n < 2:
        raise ValueError(f"Motion {name!r} has only {n} frames.")

      order = str(np.asarray(raw.get("quaternion_order", default_quaternion_order)).item())
      rp = np.asarray(raw["root_pos"], dtype=np.float32)
      rq = _to_wxyz(np.asarray(raw["root_rot"], dtype=np.float32), order)
      rq = rq / np.linalg.norm(rq, axis=-1, keepdims=True)
      q = np.asarray(raw["dof_pos"], dtype=np.float32)
      src_names = raw.get("joint_names", raw.get("joint_order"))
      if src_names is not None:
        src_names = list(src_names)
        missing = set(joint_names) - set(src_names)
        if missing:
          raise ValueError(f"Motion {name!r} is missing joints: {sorted(missing)}")
        q = q[:, [src_names.index(j) for j in joint_names]]
      elif q.shape[1] != len(joint_names):
        raise ValueError(f"Motion {name!r}: dof_pos width does not match the robot.")

      kb = np.empty((n, len(key_body_gids), 3), dtype=np.float32)
      for i in range(n):
        mj_data.qpos[free_q[:3]] = rp[i]
        mj_data.qpos[free_q[3:]] = rq[i]
        mj_data.qpos[joint_q] = q[i]
        mujoco.mj_kinematics(mj_model, mj_data)
        kb[i] = mj_data.xpos[key_body_gids]

      rp_t = torch.from_numpy(rp).to(device)
      rq_t = torch.from_numpy(rq).to(device)
      q_t = torch.from_numpy(q).to(device)
      root_pos.append(rp_t)
      root_quat.append(rq_t)
      root_vel.append(_vel_forward_diff(rp_t, dt))
      root_ang_vel.append(_ang_vel_world(rq_t, dt))
      dof_pos.append(q_t)
      dof_vel.append(_vel_forward_diff(q_t, dt))
      key_body_pos.append(torch.from_numpy(kb).to(device))

      durations.append(dt * (n - 1))
      dts.append(dt)
      num_frames.append(n)
      weights.append(float(weight))
      print(f"[AMP] Loaded {name}: {n} frames @ {fps:g} Hz, weight {weight}")

    def t(x, dtype=torch.float32):
      return torch.tensor(x, dtype=dtype, device=device)

    self.motion_names = list(motion_weights)
    self.motion_durations = t(durations)
    self.motion_dt = t(dts)
    self.motion_num_frames = t(num_frames, torch.long)
    self.motion_weights = t(weights) / sum(weights)
    starts = self.motion_num_frames.roll(1)
    starts[0] = 0
    self.motion_start_indices = torch.cumsum(starts, dim=0)

    self.root_pos_w = torch.cat(root_pos)
    self.root_quat = torch.cat(root_quat)
    self.root_vel_w = torch.cat(root_vel)
    self.root_ang_vel_w = torch.cat(root_ang_vel)
    self.dof_pos = torch.cat(dof_pos)
    self.dof_vel = torch.cat(dof_vel)
    self.key_body_pos_w = torch.cat(key_body_pos)
    self.num_dofs = self.dof_pos.shape[1]
    self.num_key_bodies = self.key_body_pos_w.shape[1]

    # Same velocity the tracking reward compares against the command:
    # yaw-frame planar velocity and world-frame yaw rate.
    vel_yaw = quat_apply_inverse(yaw_quat(self.root_quat), self.root_vel_w)
    self.frame_vel = torch.cat((vel_yaw[:, :2], self.root_ang_vel_w[:, 2:3]), dim=-1).contiguous()
    frame_ids = torch.repeat_interleave(
      torch.arange(self.num_motions, device=device), self.motion_num_frames
    )
    local = torch.arange(self.frame_vel.shape[0], device=device) - self.motion_start_indices[frame_ids]
    self.frame_motion_ids = frame_ids
    self.frame_times = local.float() * self.motion_dt[frame_ids]

  @property
  def num_motions(self) -> int:
    return int(self.motion_num_frames.numel())

  def sample_motions(self, n: int) -> torch.Tensor:
    return torch.multinomial(self.motion_weights, num_samples=n, replacement=True)

  def sample_times(
    self, motion_ids: torch.Tensor, truncate_time_end: float = 0.0
  ) -> torch.Tensor:
    duration = self.motion_durations[motion_ids]
    valid = (duration - truncate_time_end).clamp_min(1e-6)
    return torch.rand(motion_ids.shape, device=self.device) * valid

  def _clip_segments(self, window_s: float, stride_s: float) -> None:
    """Cache sliding windows on each clip's native frame grid, including its tail."""
    if not (0 < stride_s <= window_s < math.inf):
      raise ValueError("Expected 0 < velocity stride <= window duration < infinity.")
    if getattr(self, "_segment_spec", None) == (window_s, stride_s):
      return
    ids, starts, ends, means = [], [], [], []
    for motion in range(self.num_motions):
      if float(self.motion_weights[motion]) <= 0:
        continue
      begin = int(self.motion_start_indices[motion])
      intervals = int(self.motion_num_frames[motion]) - 1
      dt = float(self.motion_dt[motion])
      width = min(intervals, max(1, round(window_s / dt)))
      stride = max(1, round(stride_s / dt))
      last = intervals - width
      offsets = list(range(0, last + 1, stride))
      if offsets[-1] != last:
        offsets.append(last)
      first = torch.tensor(offsets, device=self.device, dtype=torch.long)
      end = first + width
      # Forward differences label intervals [i, i+1). Exclude the duplicated last velocity.
      vel = self.frame_vel[begin : begin + intervals]
      prefix = torch.cat((vel.new_zeros((1, 3)), vel.cumsum(dim=0)))
      means.append((prefix[end] - prefix[first]) / width)
      ids.append(torch.full_like(first, motion))
      starts.append(first * self.motion_dt[motion])
      ends.append(end * self.motion_dt[motion])
    if not ids:
      raise ValueError("Velocity matching requires a positive-weight motion.")
    self.segment_motion_ids = torch.cat(ids)
    self.segment_t0 = torch.cat(starts)
    self.segment_t1 = torch.cat(ends)
    self.segment_vel = torch.cat(means)
    self._segment_spec = (window_s, stride_s)
    self._sampling_spec = None

  def match_velocity(
    self,
    velocity: torch.Tensor,
    truncate_time_end: float,
    min_time: float = 0.0,
    *,
    velocity_scales: tuple[float, float, float] = (0.2, 0.2, 0.4),
    velocity_temperature: float = 0.5,
    max_distance: float | None = None,
    standing_threshold: float = 0.05,
    match: bool = True,
    window_s: float = 1.0,
    stride_s: float = 0.25,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return clip ids, sampled times and legal playback bounds for the newest frame.

    Reserve min_time of history and truncate_time_end of future inside each window.
    Windows are sampled via a Gaussian softmax over 3D normalized velocity distance
    weighted by clip priors and legal window spans.
    """
    if not match:
      ids, times = self._sample_anywhere(velocity.shape[0], truncate_time_end, min_time)
      lo = self.motion_durations[ids].clamp_max(min_time)
      return ids, times, lo, (self.motion_durations[ids] - truncate_time_end).maximum(lo)
    if len(velocity_scales) != 3 or any(s <= 0.0 for s in velocity_scales):
      raise ValueError(f"velocity_scales must be 3 positive numbers, got {velocity_scales}.")
    if velocity_temperature <= 0.0:
      raise ValueError(f"velocity_temperature must be positive, got {velocity_temperature}.")
    if max_distance is not None and max_distance <= 0.0:
      raise ValueError(f"max_distance must be positive when set, got {max_distance}.")
    self._clip_segments(window_s, stride_s)
    ids = self.segment_motion_ids
    if self._sampling_spec != (min_time, truncate_time_end):
      lo = self.segment_t0 + min_time
      hi = self.segment_t1.minimum(self.motion_durations[ids]) - truncate_time_end
      usable = hi >= lo - 1e-6
      if not usable.any():
        raise ValueError("No velocity window covers the required history and future.")
      # Distribute each clip's weight across its usable windows in proportion to
      # their legal sampling span so clip weights remain independent of clip length.
      span = (hi - lo).clamp_min(1e-6)
      usable_span = usable.float() * span
      clip_span = torch.zeros_like(self.motion_weights).scatter_add_(0, ids, usable_span)
      prior = usable_span * self.motion_weights[ids] / clip_span[ids].clamp_min(1e-8)
      self._sampling_bounds = (lo, hi, usable, prior)
      self._sampling_spec = (min_time, truncate_time_end)
    lo, hi, usable, prior = self._sampling_bounds
    weights = _soft_velocity_weights(
      self.segment_vel,
      velocity,
      prior,
      usable,
      scales=velocity_scales,
      temperature=velocity_temperature,
      standing_threshold=standing_threshold,
      max_distance=max_distance,
    )
    choice = torch.multinomial(weights, num_samples=1).squeeze(1)
    start = lo[choice]
    end = hi[choice].maximum(start)
    time = start + torch.rand_like(start) * (end - start)
    return ids[choice], time, start, end

  def _sample_anywhere(
    self, count: int, truncate_time_end: float, min_time: float
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform clip, then a uniform legal time inside it."""
    motion_ids = self.sample_motions(count)
    duration = self.motion_durations[motion_ids]
    earliest = duration.clamp_max(min_time)
    latest = (duration - truncate_time_end).clamp_min(earliest)
    span = (latest - earliest).clamp_min(1e-6)
    return motion_ids, earliest + torch.rand(count, device=self.device) * span

  def _frame_blend(self, motion_ids: torch.Tensor, times: torch.Tensor):
    duration = self.motion_durations[motion_ids]
    phase = (times / duration).clamp(0.0, 1.0)
    n = self.motion_num_frames[motion_ids]
    pos = phase * (n - 1).float()
    idx0 = pos.long()
    idx1 = torch.minimum(idx0 + 1, n - 1)
    blend = pos - idx0.float()
    start = self.motion_start_indices[motion_ids]
    return idx0 + start, idx1 + start, blend

  def get_motion_state(
    self, motion_ids: torch.Tensor, times: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    i0, i1, blend = self._frame_blend(motion_ids, times)
    b = blend[:, None]
    root_quat = _slerp(self.root_quat[i0], self.root_quat[i1], blend)
    root_pos_w = torch.lerp(self.root_pos_w[i0], self.root_pos_w[i1], b)
    root_vel_w = torch.lerp(self.root_vel_w[i0], self.root_vel_w[i1], b)
    root_ang_vel_w = torch.lerp(self.root_ang_vel_w[i0], self.root_ang_vel_w[i1], b)
    key_body_pos_w = torch.lerp(self.key_body_pos_w[i0], self.key_body_pos_w[i1], b[:, None])
    k = self.num_key_bodies
    return {
      "root_pos_w": root_pos_w,
      "root_quat": root_quat,
      "root_vel_w": root_vel_w,
      "root_vel_b": quat_apply_inverse(root_quat, root_vel_w),
      "root_ang_vel_w": root_ang_vel_w,
      "root_ang_vel_b": quat_apply_inverse(root_quat, root_ang_vel_w),
      "dof_pos": torch.lerp(self.dof_pos[i0], self.dof_pos[i1], b),
      "dof_vel": torch.lerp(self.dof_vel[i0], self.dof_vel[i1], b),
      "key_body_pos_b": quat_apply_inverse(
        root_quat[:, None].expand(-1, k, -1), key_body_pos_w - root_pos_w[:, None]
      ),
    }
