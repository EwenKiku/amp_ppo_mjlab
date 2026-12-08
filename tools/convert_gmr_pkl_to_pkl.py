"""Convert GMR retargeter ``.pkl`` clips to AMP motion pickles for Pi+.

Source clips (GMR / ``robot_retargeter``) provide ``fps``, ``root_pos``,
``root_rot``, ``dof_pos``, and ``joints_name``. This tool emits the dict
``MotionDataset`` expects: ``wxyz`` root quaternions, ``dof_vel``,
``loop_mode``, and ``joint_names``. Key-body positions are recomputed at
load time in sim, so they are not written.

GMR root rotation is typically ``xyzw``; pass ``--quaternion-order`` if
yours differs.

Example:
  python tools/convert_gmr_pkl_to_pkl.py
  python tools/convert_gmr_pkl_to_pkl.py \\
    --src /path/to/gmr_motion/hightorque_mini_pi_plus \\
    --dst src/assets/motions/amp/pi_plus_from_gmr \\
    --target-fps 120
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import tyro

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
  sys.path.insert(0, str(_TOOLS))

from convert_blender_csv_to_pkl import (
  _apply_pose,
  _forward_diff,
  _hinge_joints,
  _resolve,
  _sole_min,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOOP_WRAP = 1

_DEFAULT_SRC = (
  "/home/kiku/DATA/RL/RETARGETER/robot_retargeter/output_data/"
  "gmr_motion/hightorque_mini_pi_plus"
)


def _resample_motion(data: dict, target_fps: float) -> dict:
  """Uniformly resample a clip to ``target_fps`` (matches ``motion_data._resample``)."""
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

  def lerp(x: np.ndarray) -> np.ndarray:
    a = alpha.reshape((-1,) + (1,) * (x.ndim - 1))
    return (1.0 - a) * x[i0] + a * x[i1]

  def slerp(q: np.ndarray) -> np.ndarray:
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
  dt = 1.0 / target_fps
  if "dof_pos" in out:
    out["dof_vel"] = _forward_diff(np.asarray(out["dof_pos"], dtype=np.float32), dt)
  return out


def _to_wxyz(q: np.ndarray, order: str) -> np.ndarray:
  if order == "wxyz":
    out = q
  elif order == "xyzw":
    out = q[..., [3, 0, 1, 2]]
  else:
    raise ValueError(f"Unsupported quaternion order {order!r}.")
  out = out.astype(np.float32, copy=False)
  norms = np.linalg.norm(out, axis=-1, keepdims=True).clip(1e-8, None)
  return np.ascontiguousarray(out / norms)


@dataclass
class ConvertConfig:
  src: str = _DEFAULT_SRC
  """Directory of GMR ``.pkl`` files."""
  dst: str = "src/assets/motions/amp/pi_plus_from_gmr"
  """Output directory for AMP-ready ``.pkl`` files."""
  xml: str = "src/assets/robots/pi_plus/xmls/pi_plus.xml"
  """Pi+ MJCF for root height fix and joint order check."""
  quaternion_order: str = "xyzw"
  """Root rotation layout in source files (``wxyz`` or ``xyzw``)."""
  target_fps: float | None = 120.0
  """Resample clips to this rate (AMP training default). ``None`` keeps source fps."""
  loop_mode: int = _LOOP_WRAP
  """``LOOP_WRAP`` (1) or ``LOOP_CLAMP`` (0)."""
  fix_root_height: bool = True
  """Lift root so ankle collision geoms are not below z=0 at frame 0."""


def _load_gmr(path: Path) -> dict:
  with path.open("rb") as handle:
    raw = pickle.load(handle)
  if not isinstance(raw, dict):
    raise TypeError(f"{path.name}: expected a dict, got {type(raw).__name__}.")
  for key in ("fps", "root_pos", "root_rot", "dof_pos"):
    if key not in raw:
      raise KeyError(f"{path.name}: missing {key!r}.")
  return raw


def convert_gmr(
  raw: dict,
  *,
  model: mujoco.MjModel,
  joints: list[tuple[str, int]],
  quaternion_order: str,
  loop_mode: int,
  fix_root_height: bool,
  target_fps: float | None,
) -> dict:
  joint_names = list(raw.get("joint_names", raw.get("joints_name", [])))
  if not joint_names:
    joint_names = [name for name, _ in joints]
  elif joint_names != [name for name, _ in joints]:
    index = {name: i for i, name in enumerate(joint_names)}
    missing = [name for name, _ in joints if name not in index]
    if missing:
      raise ValueError(f"GMR clip missing joints: {missing}")
    reorder = [index[name] for name, _ in joints]
    dof_src = np.asarray(raw["dof_pos"], dtype=np.float32)
    dof_pos = dof_src[:, reorder]
    joint_names = [name for name, _ in joints]
  else:
    dof_pos = np.asarray(raw["dof_pos"], dtype=np.float32)

  root_pos = np.asarray(raw["root_pos"], dtype=np.float32)
  root_rot = _to_wxyz(np.asarray(raw["root_rot"]), quaternion_order)
  fps = float(np.asarray(raw["fps"]).reshape(-1)[0])

  if fix_root_height:
    data = mujoco.MjData(model)
    _apply_pose(model, data, joints, root_pos, root_rot, dof_pos, 0)
    if _sole_min(model, data) < -0.02:
      root_pos = root_pos.copy()
      root_pos[:, 2] += np.float32(model.qpos0[2])

  dt = 1.0 / fps
  motion = {
    "fps": fps,
    "root_pos": np.ascontiguousarray(root_pos),
    "root_rot": np.ascontiguousarray(root_rot),
    "dof_pos": np.ascontiguousarray(dof_pos),
    "dof_vel": np.ascontiguousarray(_forward_diff(dof_pos, dt)),
    "loop_mode": int(loop_mode),
    "joint_names": joint_names,
    "quaternion_order": "wxyz",
  }
  if target_fps is not None and abs(target_fps - fps) > 1e-6:
    motion = _resample_motion(motion, float(target_fps))
  return motion


def main(cfg: ConvertConfig) -> None:
  src = Path(cfg.src).expanduser().resolve()
  dst = _resolve(cfg.dst)
  xml = _resolve(cfg.xml)
  if not src.is_dir():
    raise FileNotFoundError(src)
  dst.mkdir(parents=True, exist_ok=True)
  model = mujoco.MjModel.from_xml_path(str(xml))
  joints = _hinge_joints(model)

  paths = sorted(src.glob("*.pkl"))
  if not paths:
    raise FileNotFoundError(f"No .pkl files in {src}.")

  for path in paths:
    raw = _load_gmr(path)
    motion = convert_gmr(
      raw,
      model=model,
      joints=joints,
      quaternion_order=cfg.quaternion_order,
      loop_mode=cfg.loop_mode,
      fix_root_height=cfg.fix_root_height,
      target_fps=cfg.target_fps,
    )
    out = dst / path.name
    with out.open("wb") as handle:
      pickle.dump(motion, handle)
    frames = motion["root_pos"].shape[0]
    travel = motion["root_pos"][-1] - motion["root_pos"][0]
    print(
      f"{out.name}: {frames} frames @ {motion['fps']:g} Hz, "
      f"loop {motion['loop_mode']}, "
      f"travel ({travel[0]:+.3f}, {travel[1]:+.3f}, {travel[2]:+.3f}) m"
    )


if __name__ == "__main__":
  main(tyro.cli(ConvertConfig))
