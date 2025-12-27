"""
Unit tests for yahtzee_env.py
"""

import pytest
import numpy as np
from src.yahtzee_env import YahtzeeEnv


class TestYahtzeeEnvBasics:
    """Test basic environment functionality."""

    def test_env_creation(self):
        env = YahtzeeEnv()
        assert env.action_space.n == 45
        assert env.observation_space.shape == (24,)

    def test_reset(self):
        env = YahtzeeEnv()
        obs, info = env.reset(seed=42)

        # Check observation shape
        assert obs.shape == (24,)

        # Check dice counts (first 6 dims should sum to 1.0 after normalization)
        dice_section = obs[:6]
        assert np.isclose(np.sum(dice_section), 1.0)  # 5 dice * 0.2 = 1.0

        # Check scorecard is empty (all -1)
        scorecard_section = obs[6:19]
        assert np.all(scorecard_section == -1.0)

        # Check roll counter (should be on Roll 1)
        roll_section = obs[19:22]
        assert roll_section[0] == 1.0
        assert roll_section[1] == 0.0
        assert roll_section[2] == 0.0

        # Check info
        assert "dice" in info
        assert len(info["dice"]) == 5
        assert all(1 <= d <= 6 for d in info["dice"])
        assert info["roll_counter"] == 1
        assert info["turns_completed"] == 0

    def test_deterministic_reset(self):
        env1 = YahtzeeEnv()
        env2 = YahtzeeEnv()

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)

        np.testing.assert_array_equal(obs1, obs2)


class TestRerollActions:
    """Test re-roll actions (0-31)."""

    def test_valid_reroll_roll1(self):
        env = YahtzeeEnv()
        obs, _ = env.reset(seed=42)

        # Get initial dice
        initial_dice = env.dice.copy()

        # Re-roll all dice (action 0)
        obs, reward, terminated, truncated, info = env.step(0)

        # Should not terminate
        assert not terminated
        assert not truncated

        # Reward should be 0 for re-roll
        assert reward == 0.0

        # Roll counter should increment
        assert info["roll_counter"] == 2

        # Dice should have changed (with high probability)
        # We can't guarantee they changed, but we can check the roll counter

    def test_valid_reroll_roll2(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Do first re-roll
        env.step(0)
        assert env.roll_counter == 1

        # Do second re-roll
        obs, reward, terminated, truncated, info = env.step(0)

        assert not terminated
        assert reward == 0.0
        assert info["roll_counter"] == 3
        assert env.roll_counter == 2

    def test_invalid_reroll_after_roll3(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Do two re-rolls to get to Roll 3
        env.step(0)
        env.step(0)
        assert env.roll_counter == 2

        # Try to re-roll again (invalid)
        obs, reward, terminated, truncated, info = env.step(0)

        assert terminated
        assert reward == 0.0  # No penalty with action masking
        assert "invalid_action" in info
        assert info["invalid_action"] == "reroll_after_roll_3"

    def test_partial_reroll(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        initial_dice = env.dice.copy()

        # Action 31 = keep all dice (0b11111)
        obs, reward, terminated, truncated, info = env.step(31)

        # Dice should not change
        np.testing.assert_array_equal(env.dice, initial_dice)
        assert info["roll_counter"] == 2


class TestScoringActions:
    """Test scoring actions (32-44)."""

    def test_valid_scoring(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Manually set dice to a known state
        env.dice = np.array([1, 1, 1, 2, 3])

        # Score in Aces (action 32)
        obs, reward, terminated, truncated, info = env.step(32)

        # Should get 3 points (three 1s)
        assert reward == 3.0
        assert info["scorecard"][32] == 3
        assert info["turns_completed"] == 1

        # Should not terminate (still have categories left)
        assert not terminated

        # Should be on a new turn (Roll 1)
        assert info["roll_counter"] == 1

    def test_invalid_scoring_already_filled(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Score in a category
        env.dice = np.array([1, 1, 1, 2, 3])
        env.step(32)  # Score Aces

        # Try to score in the same category again
        env.dice = np.array([1, 1, 1, 1, 1])
        obs, reward, terminated, truncated, info = env.step(32)

        assert terminated
        assert reward == 0.0  # No penalty with action masking
        assert "invalid_action" in info
        assert info["invalid_action"] == "category_already_filled"

    def test_game_completion(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill all 13 categories
        for action in range(32, 45):
            env.dice = np.array([1, 2, 3, 4, 5])
            obs, reward, terminated, truncated, info = env.step(action)

            if action == 44:  # Last category
                assert terminated
                assert info["turns_completed"] == 13
            else:
                assert not terminated

    def test_upper_section_bonus(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill upper section to get bonus
        # Need sum >= 63
        upper_scores = {
            32: [1, 1, 1, 1, 2],  # Aces: 4
            33: [2, 2, 2, 2, 3],  # Twos: 8
            34: [3, 3, 3, 3, 4],  # Threes: 12
            35: [4, 4, 4, 4, 5],  # Fours: 16
            36: [5, 5, 5, 5, 6],  # Fives: 20
            37: [6, 6, 6, 6, 1],  # Sixes: 24 (total = 84)
        }

        bonus_received = False
        for action in range(32, 38):
            env.dice = np.array(upper_scores[action])
            obs, reward, terminated, truncated, info = env.step(action)

            # Bonus should be added when we cross the threshold
            if not bonus_received and reward > 30:  # Reward includes bonus
                bonus_received = True
                # The last score (Sixes: 24) + bonus (35) = 59
                assert reward == 59.0
                assert info["upper_bonus_earned"]

        assert bonus_received


class TestObservationSpace:
    """Test observation space encoding."""

    def test_dice_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set known dice values
        env.dice = np.array([1, 2, 3, 4, 5])

        obs = env._get_observation()

        # Check normalized count-based encoding: one of each face value 1-5
        # Each count is normalized by /5, so 1 die = 0.2
        assert obs[0] == 0.2  # count of 1s (1/5)
        assert obs[1] == 0.2  # count of 2s (1/5)
        assert obs[2] == 0.2  # count of 3s (1/5)
        assert obs[3] == 0.2  # count of 4s (1/5)
        assert obs[4] == 0.2  # count of 5s (1/5)
        assert obs[5] == 0.0  # count of 6s
        assert np.isclose(np.sum(obs[0:6]), 1.0)  # total 5 dice * 0.2 = 1.0

    def test_dice_encoding_duplicates(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set dice with duplicates (three 1s, two 6s)
        env.dice = np.array([1, 1, 1, 6, 6])

        obs = env._get_observation()

        # Normalized: each die adds 0.2 to its face value position
        assert obs[0] == 0.6  # count of 1s (3/5)
        assert obs[1] == 0.0  # count of 2s
        assert obs[2] == 0.0  # count of 3s
        assert obs[3] == 0.0  # count of 4s
        assert obs[4] == 0.0  # count of 5s
        assert obs[5] == 0.4  # count of 6s (2/5)
        assert np.isclose(np.sum(obs[0:6]), 1.0)

    def test_scorecard_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill some categories
        env.scorecard[32] = 5
        env.scorecard[33] = 10
        # Rest are -1

        obs = env._get_observation()

        # Scorecard is at indices 6-18, normalized by /50
        assert obs[6] == 0.1   # 5/50 = 0.1
        assert obs[7] == 0.2   # 10/50 = 0.2
        assert obs[8] == -1.0  # Empty category

    def test_roll_counter_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Roll 1
        obs = env._get_observation()
        assert obs[19] == 1.0
        assert obs[20] == 0.0
        assert obs[21] == 0.0

        # Roll 2
        env.roll_counter = 1
        obs = env._get_observation()
        assert obs[19] == 0.0
        assert obs[20] == 1.0
        assert obs[21] == 0.0

        # Roll 3
        env.roll_counter = 2
        obs = env._get_observation()
        assert obs[19] == 0.0
        assert obs[20] == 0.0
        assert obs[21] == 1.0

    def test_bonus_progress_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Initially no upper section scores, bonus progress = (63-0)/63 = 1.0
        obs = env._get_observation()
        assert obs[22] == 1.0

        # Add some upper section scores
        env.scorecard[32] = 3   # Aces: 3
        env.scorecard[33] = 6   # Twos: 6
        # Upper sum = 9, bonus progress = (63-9)/63 ≈ 0.857
        obs = env._get_observation()
        assert np.isclose(obs[22], (63 - 9) / 63)

        # Fill upper section to exactly 63
        env.scorecard[34] = 9   # Threes: 9
        env.scorecard[35] = 12  # Fours: 12
        env.scorecard[36] = 15  # Fives: 15
        env.scorecard[37] = 18  # Sixes: 18
        # Upper sum = 3+6+9+12+15+18 = 63, bonus progress = 0.0
        obs = env._get_observation()
        assert np.isclose(obs[22], 0.0)

        # Exceed threshold (upper sum = 84)
        env.scorecard[37] = 24  # Sixes: 24 (4 sixes)
        # Upper sum = 3+6+9+12+15+24 = 69, bonus progress = (63-69)/63 ≈ -0.095
        obs = env._get_observation()
        assert np.isclose(obs[22], (63 - 69) / 63)

    def test_turn_progress_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # At start, no turns completed
        obs = env._get_observation()
        assert obs[23] == 0.0

        # After 1 turn
        env.turns_completed = 1
        obs = env._get_observation()
        assert np.isclose(obs[23], 1.0 / 13.0)

        # After 6 turns (mid-game)
        env.turns_completed = 6
        obs = env._get_observation()
        assert np.isclose(obs[23], 6.0 / 13.0)

        # After 13 turns (game complete)
        env.turns_completed = 13
        obs = env._get_observation()
        assert np.isclose(obs[23], 1.0)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_action_number(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Action out of range
        obs, reward, terminated, truncated, info = env.step(100)

        assert terminated
        assert reward == 0.0  # No penalty with action masking

    def test_info_dict_completeness(self):
        env = YahtzeeEnv()
        obs, info = env.reset(seed=42)

        required_keys = [
            "dice",
            "scorecard",
            "roll_counter",
            "turns_completed",
            "total_score",
            "upper_bonus_earned",
        ]

        for key in required_keys:
            assert key in info
