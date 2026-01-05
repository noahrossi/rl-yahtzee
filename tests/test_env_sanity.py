"""Sanity checks for the Yahtzee environment."""

import numpy as np
import pytest

from rl_yahtzee.yahtzee_env import YahtzeeEnv


class TestEnvSanity:
    """Basic sanity checks for the environment."""

    def test_reset_returns_valid_observation(self):
        """Test that reset returns a valid observation."""
        env = YahtzeeEnv()
        obs, info = env.reset(seed=42)

        assert obs.shape == (48,), f"Expected shape (48,), got {obs.shape}"
        assert env.observation_space.contains(obs), "Observation not in observation space"
        assert "dice" in info
        assert "scorecard" in info
        assert "roll_counter" in info

    def test_complete_game_with_random_actions(self):
        """Test a complete game with random actions using action masks."""
        env = YahtzeeEnv()
        obs, info = env.reset(seed=42)

        episode_reward = 0
        steps = 0
        max_steps = 100  # Safety limit

        while steps < max_steps:
            # Get valid actions from mask
            mask = env.action_masks()

            # Sample a valid action
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Verify observation is valid
            assert env.observation_space.contains(obs), "Observation not in observation space"

            if terminated or truncated:
                break

        # Game should complete within max_steps
        assert steps < max_steps, f"Game did not complete within {max_steps} steps"

    def test_action_space_shape(self):
        """Test that action space has correct shape."""
        env = YahtzeeEnv()

        # MultiDiscrete([2, 2, 2, 2, 2, 13])
        assert len(env.action_space.nvec) == 6
        assert list(env.action_space.nvec) == [2, 2, 2, 2, 2, 13]

    def test_observation_space_shape(self):
        """Test that observation space has correct shape."""
        env = YahtzeeEnv()

        assert env.observation_space.shape == (48,)
        assert env.observation_space.low.min() >= -1.0
        assert env.observation_space.high.max() <= 1.0

    def test_action_masks_shape(self):
        """Test that action masks have correct shape."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        mask = env.action_masks()
        # 5 dice * 2 options + 13 categories = 23
        assert mask.shape == (23,), f"Expected shape (23,), got {mask.shape}"
        assert mask.dtype == np.bool_

    def test_dice_are_sorted_in_observation(self):
        """Test that dice are sorted in the observation."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Force specific dice values
        env.dice = np.array([6, 1, 3, 2, 5], dtype=np.int32)
        obs = env._get_observation()

        # Extract dice from observation (first 30 dims, 5 dice * 6 one-hot)
        dice_obs = obs[:30].reshape(5, 6)

        # Find which value each die has
        decoded_dice = []
        for i in range(5):
            die_value = np.argmax(dice_obs[i]) + 1
            decoded_dice.append(die_value)

        # Should be sorted: [1, 2, 3, 5, 6]
        assert decoded_dice == [1, 2, 3, 5, 6], f"Dice not sorted: {decoded_dice}"

    def test_full_game_completes_13_turns(self):
        """Test that using valid masked actions completes all 13 turns."""
        env = YahtzeeEnv()
        env.reset(seed=123)

        turns_at_start = env.turns_completed
        assert turns_at_start == 0

        # Play through with valid actions only
        for _ in range(200):  # More than enough steps
            mask = env.action_masks()

            # Build a valid action
            action = np.zeros(6, dtype=np.int64)

            if env.roll_counter < 2:
                # Dice phase: pick random valid dice decisions
                for i in range(5):
                    action[i] = np.random.randint(0, 2)
                action[5] = 0  # Doesn't matter, masked
            else:
                # Category phase: pick first valid category
                for i in range(13):
                    if mask[10 + i]:
                        action[5] = i
                        break

            obs, reward, terminated, truncated, info = env.step(action)

            if terminated:
                break

        assert info["turns_completed"] == 13, f"Expected 13 turns, got {info['turns_completed']}"
