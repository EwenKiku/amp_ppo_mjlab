"""AMP policy observations and terminal-step snapshot hook."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def joint_pos(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  return env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]


def joint_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  return env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]


def key_body_pos_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Key-body positions in the root frame, flattened to (N, 3 * M)."""
  asset: Entity = env.scene[asset_cfg.name]
  pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  m = pos_w.shape[1]
  root_quat = asset.data.root_link_quat_w[:, None].expand(-1, m, -1)
  rel = pos_w - asset.data.root_link_pos_w[:, None]
  return quat_apply_inverse(root_quat, rel).reshape(env.num_envs, -1)


def compute_final_obs(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  groups: tuple[str, ...] = ("disc",),
  command_name: str = "twist",
) -> None:
  """Step event: snapshot pre-reset policy command and terminal discriminator obs.

  Runs after termination/reward and before auto-reset/command resampling so
  ``extras["amp_cmd"]`` and ``extras["amp_skip_disc"]`` always align with the
  step's ``disc`` trajectory (for both surviving and terminated envs).  For envs
  about to reset, history buffers are cloned so the live timelines are untouched
  and ``extras["final_obs"]`` carries their true terminal observations.
  """
  del env_ids
  cmd = env.command_manager.get_command(command_name)
  env.extras["amp_cmd"] = cmd.clone()
  limit = float(env.command_manager.get_term(command_name).cfg.standing_threshold)
  env.extras["amp_skip_disc"] = (torch.linalg.norm(cmd[:, :2], dim=1) < limit) & (
    cmd[:, 2].abs() < limit
  )

  if not bool(env.reset_buf.any()):
    env.extras.pop("final_obs", None)
    return
  env.sim.forward()
  om = env.observation_manager
  final_obs: dict[str, torch.Tensor] = {}
  for group in groups:
    live = om._group_obs_term_history_buffer.get(group, {})
    preview = {}
    for name, buf in live.items():
      tmp = copy.copy(buf)
      tmp._num_pushes = buf._num_pushes.clone()
      if buf._buffer is not None:
        tmp._buffer = buf._buffer.clone()
      preview[name] = tmp
    om._group_obs_term_history_buffer[group] = preview
    try:
      obs = om.compute_group(group, update_history=True)
    finally:
      om._group_obs_term_history_buffer[group] = live
    assert isinstance(obs, torch.Tensor)
    final_obs[group] = obs
  env.extras["final_obs"] = final_obs
