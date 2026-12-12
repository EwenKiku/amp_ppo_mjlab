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


def _gumbel_max_choice(logits: torch.Tensor) -> torch.Tensor:
  """Sample categorical indices via the Gumbel-Max trick: ``argmax(logits + Gumbel(0, 1))``."""
  u = torch.empty_like(logits).uniform_(1e-6, 1.0 - 1e-6)
  gumbel = -torch.log(-torch.log(u))
  return (logits + gumbel).argmax(dim=-1)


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

    root_pos_w = torch.cat(root_pos)
    root_quat = torch.cat(root_quat)
    root_vel_w = torch.cat(root_vel)
    root_ang_vel_w = torch.cat(root_ang_vel)
    dof_pos_all = torch.cat(dof_pos)
    dof_vel_all = torch.cat(dof_vel)
    key_body_pos_w = torch.cat(key_body_pos)
    self.num_dofs = dof_pos_all.shape[1]
    self.num_key_bodies = key_body_pos_w.shape[1]

    # Precompute body-frame discriminator features matching the ``disc`` obs group:
    # (root_vel_b, root_ang_vel_b, projected_gravity_b, dof_pos, dof_vel, key_body_pos_b).
    root_vel_b = quat_apply_inverse(root_quat, root_vel_w)
    root_ang_vel_b = quat_apply_inverse(root_quat, root_ang_vel_w)
    gravity_w = root_quat.new_tensor((0.0, 0.0, -1.0)).expand(root_quat.shape[0], 3)
    projected_gravity_b = quat_apply_inverse(root_quat, gravity_w)
    key_body_pos_b = quat_apply_inverse(
      root_quat[:, None].expand(-1, self.num_key_bodies, -1),
      key_body_pos_w - root_pos_w[:, None],
    ).reshape(root_pos_w.shape[0], -1)
    self.disc_features = torch.cat(
      (
        root_vel_b,
        root_ang_vel_b,
        projected_gravity_b,
        dof_pos_all,
        dof_vel_all,
        key_body_pos_b,
      ),
      dim=-1,
    ).contiguous()
    self.disc_obs_dim = int(self.disc_features.shape[-1])

    # Same velocity the tracking reward compares against the command:
    # yaw-frame planar velocity and world-frame yaw rate.
    vel_yaw = quat_apply_inverse(yaw_quat(root_quat), root_vel_w)
    self.frame_vel = torch.cat((vel_yaw[:, :2], root_ang_vel_w[:, 2:3]), dim=-1).contiguous()

  @property
  def num_motions(self) -> int:
    return int(self.motion_num_frames.numel())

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

  def sample_velocity_matched(
    self,
    velocity: torch.Tensor,
    min_time: float = 0.0,
    truncate_time_end: float = 0.0,
    *,
    velocity_scales: tuple[float, float, float] = (0.25, 0.25, 0.5),
    velocity_temperature: float = 0.5,
    uniform_ratio: float = 0.3,
    standing_threshold: float = 0.05,
    window_s: float = 1.0,
    stride_s: float = 0.25,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``(motion_ids, times)`` for a batch of policy commands ``(vx, vy, wz)``.

    Uses a hybrid strategy over sliding windows (local mean velocity):
    - ``(1 - uniform_ratio)`` of the batch is soft-matched to ``velocity`` in
      3D normalized velocity space via a Gaussian kernel + Gumbel-Max trick.
    - ``uniform_ratio`` of the batch is sampled uniformly across clips (weighted
      by ``motion_weights``, span-normalized) to guarantee full dataset coverage.
    Purely stationary windows (below ``standing_threshold``) are excluded when
    moving windows exist so standing frames do not pollute locomotion demos.
    """
    if len(velocity_scales) != 3 or any(s <= 0.0 for s in velocity_scales):
      raise ValueError(f"velocity_scales must be 3 positive numbers, got {velocity_scales}.")
    if velocity_temperature <= 0.0:
      raise ValueError(f"velocity_temperature must be positive, got {velocity_temperature}.")
    if not (0.0 <= uniform_ratio <= 1.0):
      raise ValueError(f"uniform_ratio must be in [0, 1], got {uniform_ratio}.")

    self._clip_segments(window_s, stride_s)
    ids = self.segment_motion_ids
    spec = (min_time, truncate_time_end, standing_threshold)
    if self._sampling_spec != spec:
      lo = self.segment_t0 + min_time
      hi = self.segment_t1.minimum(self.motion_durations[ids]) - truncate_time_end
      usable = hi >= lo - 1e-6
      if not usable.any():
        raise ValueError("No velocity window covers the required history and future.")
      moving = (self.segment_vel[:, :2].norm(dim=-1) >= standing_threshold) | (
        self.segment_vel[:, 2].abs() >= standing_threshold
      )
      if (usable & moving).any():
        usable = usable & moving
      # Distribute each clip's weight across its usable windows in proportion to
      # their legal sampling span so clip weights remain independent of clip length.
      span = (hi - lo).clamp_min(1e-6)
      usable_span = usable.float() * span
      clip_span = torch.zeros_like(self.motion_weights).scatter_add_(0, ids, usable_span)
      prior = usable_span * self.motion_weights[ids] / clip_span[ids].clamp_min(1e-8)
      prior = prior / prior.sum().clamp_min(1e-12)
      valid = usable & (prior > 0)
      log_prior = torch.log(prior.clamp_min(1e-12))
      self._sampling_bounds = (lo, hi, valid, prior, log_prior)
      self._sampling_spec = spec

    lo, hi, valid, prior, log_prior = self._sampling_bounds
    batch_size = velocity.shape[0]
    choice = torch.empty(batch_size, dtype=torch.long, device=self.device)

    if uniform_ratio >= 1.0:
      use_uniform = torch.ones(batch_size, dtype=torch.bool, device=self.device)
    elif uniform_ratio <= 0.0:
      use_uniform = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
    else:
      use_uniform = torch.rand(batch_size, device=self.device) < uniform_ratio

    # Standing commands (if any slipped through) fall back to uniform clip prior.
    is_standing = (velocity[:, :2].norm(dim=-1) < standing_threshold) & (
      velocity[:, 2].abs() < standing_threshold
    )
    use_uniform = use_uniform | is_standing

    match_mask = ~use_uniform
    if match_mask.any():
      scale = velocity.new_tensor(velocity_scales)
      diff = (velocity[match_mask, None, :] - self.segment_vel[None, :, :]) / scale
      dist_sq = diff.square().sum(dim=-1)
      logits = -0.5 * dist_sq / (velocity_temperature * velocity_temperature) + log_prior[None, :]
      logits = logits.masked_fill(~valid[None, :], float("-inf"))
      choice[match_mask] = _gumbel_max_choice(logits)

    if use_uniform.any():
      n_uni = int(use_uniform.sum().item())
      choice[use_uniform] = torch.multinomial(prior, num_samples=n_uni, replacement=True)

    start = lo[choice]
    end = hi[choice].maximum(start)
    times = start + torch.rand_like(start) * (end - start)
    return ids[choice], times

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

  def sample_disc_trajectories(
    self,
    motion_ids: torch.Tensor,
    times: torch.Tensor,
    step_offsets: torch.Tensor,
  ) -> torch.Tensor:
    """Fetch interpolated discriminator feature windows of shape ``(B, S, disc_obs_dim)``."""
    b = motion_ids.shape[0]
    s = step_offsets.shape[0]
    frame_times = times[:, None] + step_offsets[None, :]
    i0, i1, blend = self._frame_blend(
      motion_ids.repeat_interleave(s),
      frame_times.reshape(-1),
    )
    feat = torch.lerp(self.disc_features[i0], self.disc_features[i1], blend[:, None])
    return feat.view(b, s, self.disc_obs_dim)
