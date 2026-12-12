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


@lru_cache(maxsize=None)
def key_body_mirror_indices(body_names: tuple[str, ...]) -> tuple[int, ...]:
  index = {name: i for i, name in enumerate(body_names)}
  perm = []
  for name in body_names:
    if name.startswith("left_"):
      other = "right_" + name.removeprefix("left_")
    elif name.startswith("right_"):
      other = "left_" + name.removeprefix("right_")
    else:
      other = name
    if other not in index:
      raise ValueError(f"Key body {name!r} has no mirror partner {other!r} in {body_names}.")
    perm.append(index[other])
  return tuple(perm)


def mirror_key_bodies(values: torch.Tensor, body_names: tuple[str, ...]) -> torch.Tensor:
  m = len(body_names)
  pos = values.reshape(*values.shape[:-1], m, 3)
  perm = list(key_body_mirror_indices(body_names))
  signs = values.new_tensor((1.0, -1.0, 1.0))
  return (pos[..., perm, :] * signs).reshape(values.shape)


def _mirror_term(name, env, cfg, values):
  if name == "actions":
    return _mirror_actions(env, values)
  if name in ("joint_pos", "joint_vel"):
    return mirror_joints(values, tuple(env.scene["robot"].joint_names))
  if name == "key_body_pos_b":
    asset_cfg = cfg.params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    body_names = tuple(asset.body_names[ids] if isinstance(ids, slice) else (asset.body_names[i] for i in ids))
    return mirror_key_bodies(values, body_names)
  return mirror_vector(name, values)


def mirror_group(env, group: str, values: torch.Tensor) -> torch.Tensor:
  return mirror_history_group(env, group, values, _mirror_term)


@torch.no_grad()
def mirror_disc_obs(env, disc_obs: torch.Tensor) -> torch.Tensor:
  """Sagittal reflection for AMP discriminator trajectories of shape ``(B, S, D)``."""
  base = getattr(env, "unwrapped", env)
  om = base.observation_manager
  parts, offset = [], 0
  for name, dim, cfg in zip(
    om.active_terms["disc"],
    om.group_obs_term_dim["disc"],
    om._group_obs_term_cfgs["disc"],
    strict=True,
  ):
    feat = int(dim[-1])
    parts.append(_mirror_term(name, base, cfg, disc_obs[..., offset : offset + feat]))
    offset += feat
  if offset != disc_obs.shape[-1]:
    raise ValueError(f"Discriminator mirror covered {offset} of {disc_obs.shape[-1]} features.")
  return torch.cat(parts, dim=-1)


data_augmentation_func = make_augmentation(("actor", "critic"), mirror_group, _mirror_actions)
