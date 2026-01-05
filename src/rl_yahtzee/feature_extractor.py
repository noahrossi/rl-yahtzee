"""
Custom feature extractor for Yahtzee RL environment.
"""

import torch as th
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class YahtzeeFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for Yahtzee.

    Simple single-layer network that transforms the observation space
    into a feature vector for the policy and value networks.
    """

    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        n_input = observation_space.shape[0]

        self.shared_net = th.nn.Sequential(
            th.nn.Linear(n_input, features_dim),
            th.nn.ReLU(),
        )

    def forward(self, observations):
        return self.shared_net(observations)
