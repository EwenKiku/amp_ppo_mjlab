"""Sagittal reflection in RP1's native observation and action column orders."""

from functools import lru_cache

import torch

from .symmetry import make_augmentation, mirror_vector
from .symmetry import mirror_group as mirror_history_group


@lru_cache(maxsize=None)
def joint_mirror_spec(joint_names: tuple[str, ...]) -> tuple[tuple[int, ...], tuple[float, ...]]:
  index = {name: i for i, name in enumerate(joint_names)}
  if len(joint_names) != 24 or len(index) != 24:
    raise ValueError("RP1 symmetry requires 24 unique joint names.")
  indices, signs = [], []
  for name in joint_names:
    if name.startswith("left_"):
      other = "right_" + name.removeprefix("left_")
    elif name.startswith("right_"):
      other = "left_" + name.removeprefix("right_")
    elif name in ("waist_roll_joint", "waist_yaw_joint"):
      other = name
    else:
      raise ValueError(f"Unsupported RP1 joint: {name!r}.")
    indices.append(index[other])
    # RP1's ankle-pitch axes share a sign; the remaining axes reverse.
    signs.append(1.0 if name.endswith("ankle_pitch_joint") else -1.0)
  return tuple(indices), tuple(signs)


def mirror_joints(values: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
  indices, signs = joint_mirror_spec(joint_names)
  return values[..., list(indices)] * values.new_tensor(signs)


def _mirror_actions(env, values):
  names = env.action_manager.get_term("joint_pos").target_names
  return mirror_joints(values, tuple(names))


def _mirror_term(name, env, cfg, values):
  if name == "actions":
    return _mirror_actions(env, values)
  if name in ("joint_pos", "joint_vel"):
    return mirror_joints(values, tuple(env.scene["robot"].joint_names))
  return mirror_vector(name, values)


def mirror_group(env, group: str, values: torch.Tensor) -> torch.Tensor:
  return mirror_history_group(env, group, values, _mirror_term)


data_augmentation_func = make_augmentation(("actor", "critic"), mirror_group, _mirror_actions)
