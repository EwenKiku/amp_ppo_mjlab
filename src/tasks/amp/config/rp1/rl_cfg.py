"""PPO + AMP runner config"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg


@dataclass
class AmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """``rsl_rl.algorithms.ppo_amp.PPOAMP`` (keys are validated by ``resolve_amp_config``)."""
  class_name: str = "rsl_rl.algorithms.ppo_amp:PPOAMP"
  symmetry_cfg: dict[str, Any] | None = None
  amp_cfg: dict[str, Any] = field(default_factory=dict)


def mlp(obs_normalization: bool = True, actor: bool = False) -> RslRlModelCfg:
  return RslRlModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=obs_normalization,
    distribution_cfg=(
      {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
        "std_range": (0.05, 1.2),
      }
      if actor
      else None
    ),
  )


def rp1_amp_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=mlp(actor=True),
    critic=mlp(),
    algorithm=AmpAlgorithmCfg(
      symmetry_cfg={
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.2,
        "data_augmentation_func": "src.tasks.amp.mdp.symmetry_rp1:data_augmentation_func",
      },
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      amp_cfg={
        "command_name": "twist",
        "disc_symmetry_func": "src.tasks.amp.mdp.symmetry_rp1:mirror_disc_obs",
        "disc_obs_buffer_size": 100,
        "grad_penalty_scale": 10.0,
        "disc_trunk_weight_decay": 1.0e-3,
        "disc_linear_weight_decay": 1.0e-1,
        "disc_learning_rate": 1.0e-4,
        "disc_max_grad_norm": 1.0,
        "amp_discriminator": {
          "hidden_dims": [1024, 512, 256],
          "activation": "relu",
          "style_reward_scale": 15.0,
          "task_style_lerp": 0.7,
        },
        "loss_type": "LSGAN",
        "entropy_coef_schedule": {
          "schedule_type": "cosine",
          "init": 0.01,
          "final": 0.001,
          "warmup_iters": 500,
          "decay_iters": 2500,
        },
      },
    ),
    obs_groups={
      "actor": ("actor",),
      "critic": ("critic",),
      "discriminator": ("disc",),
    },
    experiment_name="rp1_amp",
    wandb_project="rp1_amp",
    num_steps_per_env=24,
    max_iterations=50000,
    save_interval=200,
    clip_actions=100.0,
    logger="tensorboard"
  )
