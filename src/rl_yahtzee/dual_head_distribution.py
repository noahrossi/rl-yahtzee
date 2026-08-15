"""
Custom distribution for dual-head action spaces that excludes fully-masked dimensions
from log_prob and entropy calculations.

This solves the gradient leakage problem where masked action dimensions still
contribute to the policy gradient even when they have no effect on the environment.
"""

from typing import Optional

import torch as th
from sb3_contrib.common.maskable.distributions import (
    MaskableCategorical,
    MaskableMultiCategoricalDistribution,
)


class DualHeadMultiCategoricalDistribution(MaskableMultiCategoricalDistribution):
    """
    MultiCategorical distribution that only includes active dimensions in log_prob/entropy.

    When a dimension has ALL options masked (e.g., every keep-mask pattern masked on
    Roll 3), that dimension is excluded from loss computation entirely. This prevents
    gradient flow through irrelevant action dimensions.

    Use case: Yahtzee with separate keep-mask head (Rolls 1-2) and category head
    (Roll 3). On Roll 3, the keep-mask dimension is fully masked and should not
    affect the loss.
    """

    def __init__(self, action_dims: list[int]):
        super().__init__(action_dims)
        # Track which dimensions have at least one valid action
        self.active_dims: list[int] = list(range(len(action_dims)))

    def apply_masking(self, masks) -> None:
        """
        Apply masking and track which dimensions are active.

        A dimension is active if it has at least one valid (True) action.
        Fully-masked dimensions are excluded from log_prob/entropy.
        """
        assert len(self.distributions) > 0, "Must set distribution parameters"

        if masks is None:
            # No masking - all dimensions active
            self.active_dims = list(range(len(self.distributions)))
            for dist in self.distributions:
                dist.apply_masking(None)
            return

        masks_tensor = th.as_tensor(masks)
        masks_tensor = masks_tensor.view(-1, sum(self.action_dims))
        split_masks = th.split(masks_tensor, list(self.action_dims), dim=1)

        self.active_dims = []
        for i, (distribution, mask) in enumerate(zip(self.distributions, split_masks)):
            # Check if any action is valid in this dimension
            # mask shape: (batch, dim_size) - check if any True values exist
            if mask.any():
                self.active_dims.append(i)
                distribution.apply_masking(mask)
            else:
                # Fully masked - don't apply masking (leave as uniform)
                # This dimension will be excluded from log_prob/entropy
                # Keep original logits to avoid NaN from softmax([-inf, -inf])
                distribution.apply_masking(None)

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        """
        Compute log probability only for active dimensions.

        Fully-masked dimensions are excluded, preventing gradient flow
        through irrelevant action choices.
        """
        assert len(self.distributions) > 0, "Must set distribution parameters"

        if not self.active_dims:
            # Edge case: all dimensions masked (shouldn't happen in practice)
            # Return zeros with correct shape
            batch_size = actions.shape[0] if actions.dim() > 1 else 1
            return th.zeros(batch_size, device=actions.device)

        actions = actions.view(-1, len(self.action_dims))

        # Only compute log_prob for active dimensions
        log_probs = []
        for i in self.active_dims:
            log_probs.append(self.distributions[i].log_prob(actions[:, i]))

        return th.stack(log_probs, dim=1).sum(dim=1)

    def entropy(self) -> th.Tensor:
        """
        Compute entropy only for active dimensions.

        Fully-masked dimensions are excluded since they have no meaningful
        uncertainty (the agent has no choice).
        """
        assert len(self.distributions) > 0, "Must set distribution parameters"

        if not self.active_dims:
            # Edge case: all dimensions masked
            # Get batch size from first distribution
            batch_size = self.distributions[0].probs.shape[0]
            return th.zeros(batch_size, device=self.distributions[0].probs.device)

        # Only compute entropy for active dimensions
        entropies = []
        for i in self.active_dims:
            entropies.append(self.distributions[i].entropy())

        return th.stack(entropies, dim=1).sum(dim=1)

    def sample(self) -> th.Tensor:
        """
        Sample actions from all dimensions.

        For fully-masked dimensions, sample from uniform distribution
        (the value won't matter since it's ignored by the environment).
        """
        assert len(self.distributions) > 0, "Must set distribution parameters"
        return th.stack([dist.sample() for dist in self.distributions], dim=1)

    def mode(self) -> th.Tensor:
        """
        Get mode (most likely action) for all dimensions.

        For fully-masked dimensions, return argmax of uniform distribution
        (the value won't matter since it's ignored by the environment).
        """
        assert len(self.distributions) > 0, "Must set distribution parameters"
        return th.stack(
            [th.argmax(dist.probs, dim=1) for dist in self.distributions], dim=1
        )
