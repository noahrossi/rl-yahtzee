"""
Custom MaskableActorCriticPolicy with separate action heads for dice and category.

This policy has two action heads:
- Dice head (32 outputs): one categorical over all 2^5 keep/reroll patterns
- Category head (13 outputs): 13 scoring categories

Only one head is active per step based on game phase, controlled by action masking.
sb3-contrib's MaskableCategorical already zeroes the log_prob and entropy
contribution of fully-masked rows, so the inactive head contributes nothing to
the loss and receives no gradient without any further intervention.
"""

from functools import partial
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
from torch import nn


class DualHeadActionNet(nn.Module):
    """
    Wrapper module that combines dice and category heads into a single action network.

    This allows the policy to maintain compatibility with the standard MaskablePPO
    interface while using separate heads internally.
    """

    def __init__(self, dice_net: nn.Module, category_net: nn.Module):
        super().__init__()
        self.dice_net = dice_net
        self.category_net = category_net

    def forward(self, latent_pi: th.Tensor) -> th.Tensor:
        """Concatenate outputs from both heads."""
        dice_logits = self.dice_net(latent_pi)  # (batch, 32)
        category_logits = self.category_net(latent_pi)  # (batch, 13)
        return th.cat([dice_logits, category_logits], dim=1)  # (batch, 45)


class DualHeadMaskablePolicy(MaskableActorCriticPolicy):
    """
    MaskableActorCriticPolicy with separate dice and category action heads.

    Architecture:
    - Shared feature extractor and MLP backbone
    - Dice head: Linear(latent_dim, 32) — one categorical over all 2^5 keep patterns
    - Category head: Linear(latent_dim, 13) for 13 categories
    - Value head: Linear(latent_dim, 1)

    The action distribution is sb3-contrib's stock MaskableMultiCategoricalDistribution,
    installed by the parent class. On Roll 3 every keep pattern is masked, and a
    fully-masked row contributes exactly zero to both log_prob and entropy, so the
    dice head is inert on those samples (and vice versa on Rolls 1-2).
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        features_extractor_class: type[BaseFeaturesExtractor] | None = None,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
    ):
        # Store action dims before calling super().__init__
        # Expected action space: MultiDiscrete([32, 13])
        assert isinstance(action_space, spaces.MultiDiscrete), (
            f"DualHeadMaskablePolicy requires MultiDiscrete action space, got {type(action_space)}"
        )
        self.action_dims = list(action_space.nvec)

        # Import default features extractor if not provided
        if features_extractor_class is None:
            from stable_baselines3.common.torch_layers import FlattenExtractor

            features_extractor_class = FlattenExtractor

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        """
        Create the networks and the optimizer.

        Overrides parent to create separate dice and category heads.
        """
        self._build_mlp_extractor()

        # Action space: MultiDiscrete([32, 13])
        dice_dim, category_dim = self.action_dims

        # Create separate action heads
        self.dice_net = nn.Linear(self.mlp_extractor.latent_dim_pi, dice_dim)
        self.category_net = nn.Linear(self.mlp_extractor.latent_dim_pi, category_dim)

        # Combined action_net for compatibility with parent class
        self.action_net = DualHeadActionNet(self.dice_net, self.category_net)

        # Value network (unchanged)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)

        # self.action_dist is the stock MaskableMultiCategoricalDistribution the
        # parent installed in __init__; only the action net is replaced here.

        # Apply orthogonal initialization
        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.dice_net: 0.01,
                self.category_net: 0.01,
                self.value_net: 1,
            }
            if not self.share_features_extractor:
                del module_gains[self.features_extractor]
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)

            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))

        # Setup optimizer
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):
        """
        Retrieve action distribution given the latent codes.

        Uses combined output from both heads.
        """
        # Get combined logits from both heads
        action_logits = self.action_net(latent_pi)  # (batch, 45)
        return self.action_dist.proba_distribution(action_logits=action_logits)
