"""AMP policy and reference motion observations."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .commands import VelocityMotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.entity import Entity

_ROBOT = SceneEntityCfg("robot")


def _select_dofs(env, values: torch.Tensor, joint_names: tuple[str, ...] | None) -> torch.Tensor:
  if joint_names is None:
    return values
  names = env.scene["robot"].joint_names
  ids = [names.index(name) for name in joint_names]
  return values[..., ids]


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


def _motion(env: ManagerBasedRlEnv, command_name: str) -> VelocityMotionCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, VelocityMotionCommand)
  return term


def ref_root_vel_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _motion(env, command_name).get("root_vel_b")


def ref_root_ang_vel_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return _motion(env, command_name).get("root_ang_vel_b")


def ref_joint_pos(env, command_name: str, joint_names: tuple[str, ...] | None = None) -> torch.Tensor:
  return _select_dofs(env, _motion(env, command_name).get("dof_pos"), joint_names)


def ref_joint_vel(env, command_name: str, joint_names: tuple[str, ...] | None = None) -> torch.Tensor:
  return _select_dofs(env, _motion(env, command_name).get("dof_vel"), joint_names)


def ref_key_body_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  kb = _motion(env, command_name).get("key_body_pos_b")  # (N, S, M, 3)
  return kb.reshape(*kb.shape[:2], -1)


def compute_final_obs(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  groups: tuple[str, ...] = ("disc", "disc_demo"),
) -> None:
  """Step event: preview the terminal observation of envs about to reset.

  Runs after termination and before auto-reset.  History buffers are cloned so the
  live observation timelines are not advanced.  The result is consumed by
  ``PPOAMP.process_env_step`` via ``extras["final_obs"]`` (masked by ``dones``).
  """
  del env_ids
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
