"""Foot-ground measurements aligned with MuJoCo's contact solve."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.entity.data import compute_velocity_from_cvel
from mjlab.sensor import ContactSensor, ContactSensorCfg


@dataclass
class FootContactSensorCfg(ContactSensorCfg):
  def build(self) -> FootContactSensor:
    return FootContactSensor(self)


class FootContactSensor(ContactSensor):
  def initialize(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
  ) -> None:
    super().initialize(mj_model, model, data, device)
    ids = [mj_model.body(f"{self.cfg.primary.entity}/{name}").id for name in self.primary_names]
    self._body_ids = torch.tensor(ids, device=device)
    self._root_ids = torch.as_tensor(mj_model.body_rootid[ids], dtype=torch.long, device=device)
    shape = (data.time.shape[0], len(ids), self.cfg.history_length)
    self.down_speed = torch.zeros(shape, device=device)
    self.planar_speed = torch.zeros(shape, device=device)
    # -1: no airborne sample since reset; 0: unloaded; positive: substeps since touchdown.
    self.contact_steps = torch.full(shape, -1, dtype=torch.int32, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self.contact_steps[ids] = -1
    self.down_speed[ids] = 0
    self.planar_speed[ids] = 0

  def update(self, dt: float) -> None:
    super().update(dt)
    contact = self.data
    assert self._data is not None and contact.pos is not None and contact.force is not None
    # cvel is the velocity-stage state used in this substep's solve. The net-force
    # sensor reports the force-weighted contact position, including heel/toe strikes.
    velocity = compute_velocity_from_cvel(
      contact.pos, self._data.subtree_com[:, self._root_ids], self._data.cvel[:, self._body_ids]
    )
    loaded = contact.force[..., 2].abs() > 1.0
    previous = self.contact_steps[:, :, 0]
    age = torch.where(loaded, torch.where(previous >= 0, previous + 1, -1), 0)
    self.contact_steps = self.contact_steps.roll(1, dims=2)
    self.contact_steps[:, :, 0] = age
    self.down_speed = self.down_speed.roll(1, dims=2)
    self.down_speed[:, :, 0] = (-velocity[..., 2]).clamp_min(0)
    self.planar_speed = self.planar_speed.roll(1, dims=2)
    self.planar_speed[:, :, 0] = torch.linalg.norm(velocity[..., :2], dim=-1)
