"""Test Stable Baselines3 integration with the Yahtzee environment."""

import pytest
from stable_baselines3.common.env_checker import check_env

from rl_yahtzee.yahtzee_env import YahtzeeEnv


class TestSB3Integration:
    """Tests for SB3 compatibility."""

    def test_env_checker(self):
        """Verify environment is compatible with Stable Baselines3."""
        env = YahtzeeEnv()
        # This will raise an error if the environment doesn't follow the Gym interface
        check_env(env, warn=True)

    def test_env_with_invalid_move_penalty(self):
        """Test environment with custom invalid_move_penalty."""
        env = YahtzeeEnv(invalid_move_penalty=-100.0)
        check_env(env, warn=True)

    def test_env_with_yahtzee_boost(self):
        """Test environment with yahtzee_boost_prob."""
        env = YahtzeeEnv(yahtzee_boost_prob=0.1)
        check_env(env, warn=True)
