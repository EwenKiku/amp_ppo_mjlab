"""Mirror proprioception and actions in the observation manager's history layout."""

from __future__ import annotations

from math import prod

import torch

_SIGNS = {
  "base_lin_vel": (1.0, -1.0, 1.0),
  "base_ang_vel": (-1.0, 1.0, -1.0),
  "projected_gravity": (1.0, -1.0, 1.0),
  "command": (1.0, -1.0, -1.0),
}


def mirror_vector(name, values):
  return values * values.new_tensor(_SIGNS[name])


def _term_specs(env, group: str):
  """Per-term ``(name, cfg, history, feat)`` for one observation group."""
  om = env.observation_manager
  specs = []
  for name, dim, cfg in zip(
    om.active_terms[group],
    om.group_obs_term_dim[group],
    om._group_obs_term_cfgs[group],
    strict=True,
  ):
    width = prod(dim)
    history = max(int(cfg.history_length), 1)
    if width % history != 0:
      raise ValueError(
        f"Group {group!r} term {name!r}: width {width} is not divisible by history {history}."
      )
    specs.append((name, cfg, history, width // history))
  histories = {history for _, _, history, _ in specs}
  if len(histories) != 1:
    raise ValueError(f"Group {group!r} terms do not share one history length: {histories}.")
  return specs


def mirror_group(env, group: str, values: torch.Tensor, mirror_term) -> torch.Tensor:
  """Mirror a concatenated observation group.

  ``history_ordering="term"`` stores each term's history contiguously.
  ``history_ordering="time"`` stores one frame of every term, then the next frame.
  """
  env = getattr(env, "unwrapped", env)
  specs = _term_specs(env, group)
  history = specs[0][2]
  ordering = env.observation_manager.cfg[group].history_ordering
  if ordering == "time":
    frame = sum(feat for _, _, _, feat in specs)
    if values.shape[-1] != history * frame:
      raise ValueError(
        f"Group {group!r}: expected {history * frame} time-major columns, got {values.shape[-1]}."
      )
    frames = values.reshape(*values.shape[:-1], history, frame)
    parts, offset = [], 0
    for name, cfg, _, feat in specs:
      parts.append(mirror_term(name, env, cfg, frames[..., offset : offset + feat]))
      offset += feat
    return torch.cat(parts, dim=-1).reshape(values.shape)
  if ordering != "term":
    raise ValueError(f"Group {group!r}: unknown history_ordering {ordering!r}.")
  out, offset = [], 0
  for name, cfg, _, feat in specs:
    width = history * feat
    chunk = values[..., offset : offset + width]
    frames = chunk.reshape(*chunk.shape[:-1], history, feat)
    out.append(mirror_term(name, env, cfg, frames).reshape(chunk.shape))
    offset += width
  if offset != values.shape[-1]:
    raise ValueError(f"Group {group!r}: mirrored {offset} of {values.shape[-1]} columns.")
  return torch.cat(out, dim=-1)


def make_augmentation(groups, mirror_observations, mirror_actions):
  @torch.no_grad()
  def data_augmentation_func(env, obs, actions):
    obs_aug = None
    if obs is not None:
      mirrored = obs.clone()
      for group in groups:
        if group in obs.keys():
          mirrored[group] = mirror_observations(env, group, obs[group])
      obs_aug = torch.cat((obs, mirrored), dim=0)
    actions_aug = None
    if actions is not None:
      base = getattr(env, "unwrapped", env)
      actions_aug = torch.cat((actions, mirror_actions(base, actions)), dim=0)
    return obs_aug, actions_aug

  return data_augmentation_func
