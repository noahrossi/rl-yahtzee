"""
Unit tests for yahtzee_env.py
"""

import pytest
import numpy as np
from gymnasium import spaces
from src.yahtzee_env import YahtzeeEnv


class TestYahtzeeEnvBasics:
    """Test basic environment functionality."""

    def test_env_creation(self):
        env = YahtzeeEnv()
        assert isinstance(env.action_space, spaces.MultiDiscrete)
        assert env.action_space.nvec.tolist() == [2, 2, 2, 2, 2, 14]
        assert env.observation_space.shape == (48,)

    def test_reset(self):
        env = YahtzeeEnv()
        obs, info = env.reset(seed=42)

        # Check observation shape
        assert obs.shape == (48,)

        # Check dice section: 5 dice x 6 one-hot = 30 dims
        # Each die should have exactly one 1.0 in its 6-dim block
        dice_section = obs[:30]
        for i in range(5):
            die_onehot = dice_section[i * 6 : (i + 1) * 6]
            assert np.sum(die_onehot) == 1.0  # Exactly one hot
            assert np.max(die_onehot) == 1.0
            assert np.count_nonzero(die_onehot) == 1

        # Check scorecard is all available (all 1.0)
        scorecard_section = obs[30:43]
        assert np.all(scorecard_section == 1.0)

        # Check roll counter (should be on Roll 1)
        roll_section = obs[43:46]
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
    """Test re-roll actions via MultiDiscrete space."""

    def test_valid_reroll_roll1(self):
        env = YahtzeeEnv()
        obs, _ = env.reset(seed=42)

        # Get initial dice
        initial_dice = env.dice.copy()

        # Re-roll all dice: [0,0,0,0,0] for dice decisions, 13 for continue
        action = np.array([0, 0, 0, 0, 0, 13])
        obs, reward, terminated, truncated, info = env.step(action)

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

        # Do first re-roll (use 13 for continue)
        action = np.array([0, 0, 0, 0, 0, 13])
        env.step(action)
        assert env.roll_counter == 1

        # Do second re-roll
        obs, reward, terminated, truncated, info = env.step(action)

        assert not terminated
        assert reward == 0.0
        assert info["roll_counter"] == 3
        assert env.roll_counter == 2

    def test_keep_all_dice(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        initial_dice = env.dice.copy()

        # Keep all dice: [1,1,1,1,1] for dice decisions, 13 for continue
        action = np.array([1, 1, 1, 1, 1, 13])
        obs, reward, terminated, truncated, info = env.step(action)

        # Dice should not change
        np.testing.assert_array_equal(env.dice, initial_dice)
        assert info["roll_counter"] == 2


class TestScoringActions:
    """Test scoring actions via MultiDiscrete space."""

    def test_valid_scoring(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Manually set dice to a known state
        env.dice = np.array([1, 1, 1, 2, 3])
        # Must be on Roll 3 to score
        env.roll_counter = 2

        # Score in Aces (category 0 = action 32)
        action = np.array([0, 0, 0, 0, 0, 0])  # Dice decisions ignored, category 0
        obs, reward, terminated, truncated, info = env.step(action)

        # Should get 3 points (three 1s), reward normalized by /50
        assert reward == 3.0 / 50.0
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
        env.roll_counter = 2  # Must be on Roll 3
        action = np.array([0, 0, 0, 0, 0, 0])  # Category 0 = Aces
        env.step(action)

        # Try to score in the same category again
        env.dice = np.array([1, 1, 1, 1, 1])
        env.roll_counter = 2  # Back to Roll 3
        obs, reward, terminated, truncated, info = env.step(action)

        assert terminated
        assert reward == 0.0  # No penalty with action masking
        assert "invalid_action" in info
        assert info["invalid_action"] == "category_already_filled"

    def test_game_completion(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill all 13 categories
        for category_idx in range(13):
            env.dice = np.array([1, 2, 3, 4, 5])
            env.roll_counter = 2  # Must be on Roll 3 to score
            action = np.array([0, 0, 0, 0, 0, category_idx])
            obs, reward, terminated, truncated, info = env.step(action)

            if category_idx == 12:  # Last category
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
            0: [1, 1, 1, 1, 2],  # Aces: 4
            1: [2, 2, 2, 2, 3],  # Twos: 8
            2: [3, 3, 3, 3, 4],  # Threes: 12
            3: [4, 4, 4, 4, 5],  # Fours: 16
            4: [5, 5, 5, 5, 6],  # Fives: 20
            5: [6, 6, 6, 6, 1],  # Sixes: 24 (total = 84)
        }

        bonus_received = False
        for category_idx in range(6):  # Upper section categories 0-5
            env.dice = np.array(upper_scores[category_idx])
            env.roll_counter = 2  # Must be on Roll 3 to score
            action = np.array([0, 0, 0, 0, 0, category_idx])
            obs, reward, terminated, truncated, info = env.step(action)

            # Bonus should be added when we cross the threshold
            if not bonus_received and reward > 30 / 50.0:  # Reward includes bonus (normalized)
                bonus_received = True
                # The last score (Sixes: 24) + bonus (35) = 59, normalized by /50
                assert reward == 59.0 / 50.0
                assert info["upper_bonus_earned"]

        assert bonus_received


class TestObservationSpace:
    """Test observation space encoding."""

    def test_dice_encoding_sorted_onehot(self):
        """Test that dice are encoded as sorted one-hot vectors."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set known dice values (unsorted)
        env.dice = np.array([5, 2, 4, 1, 3])

        obs = env._get_observation()

        # Sorted dice should be [1, 2, 3, 4, 5]
        # Die 0 (value 1): one-hot at index 0
        assert obs[0] == 1.0  # value 1 in position 0
        assert obs[1:6].sum() == 0.0

        # Die 1 (value 2): one-hot at index 6+1 = 7
        assert obs[7] == 1.0  # value 2 in position 1

        # Die 2 (value 3): one-hot at index 12+2 = 14
        assert obs[14] == 1.0  # value 3 in position 2

        # Die 3 (value 4): one-hot at index 18+3 = 21
        assert obs[21] == 1.0  # value 4 in position 3

        # Die 4 (value 5): one-hot at index 24+4 = 28
        assert obs[28] == 1.0  # value 5 in position 4

    def test_dice_encoding_duplicates(self):
        """Test one-hot encoding with duplicate dice values."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set dice with duplicates (three 1s, two 6s)
        env.dice = np.array([6, 1, 1, 6, 1])

        obs = env._get_observation()

        # Sorted dice should be [1, 1, 1, 6, 6]
        # Die 0 (value 1): one-hot at index 0
        assert obs[0] == 1.0
        # Die 1 (value 1): one-hot at index 6
        assert obs[6] == 1.0
        # Die 2 (value 1): one-hot at index 12
        assert obs[12] == 1.0
        # Die 3 (value 6): one-hot at index 18+5 = 23
        assert obs[23] == 1.0
        # Die 4 (value 6): one-hot at index 24+5 = 29
        assert obs[29] == 1.0

    def test_dice_encoding_all_same(self):
        """Test one-hot encoding when all dice are the same (Yahtzee)."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        env.dice = np.array([3, 3, 3, 3, 3])
        obs = env._get_observation()

        # All 5 dice should have value 3, which is index 2 in each one-hot
        for i in range(5):
            assert obs[i * 6 + 2] == 1.0  # value 3 at index 2
            assert obs[i * 6 : (i + 1) * 6].sum() == 1.0

    def test_scorecard_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill some categories
        env.scorecard[32] = 5
        env.scorecard[33] = 10
        # Rest are -1

        obs = env._get_observation()

        # Scorecard is at indices 30-42, binary availability mask
        assert obs[30] == 0.0  # Filled
        assert obs[31] == 0.0  # Filled
        assert obs[32] == 1.0  # Available (empty)

    def test_roll_counter_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Roll 1
        obs = env._get_observation()
        assert obs[43] == 1.0
        assert obs[44] == 0.0
        assert obs[45] == 0.0

        # Roll 2
        env.roll_counter = 1
        obs = env._get_observation()
        assert obs[43] == 0.0
        assert obs[44] == 1.0
        assert obs[45] == 0.0

        # Roll 3
        env.roll_counter = 2
        obs = env._get_observation()
        assert obs[43] == 0.0
        assert obs[44] == 0.0
        assert obs[45] == 1.0

    def test_bonus_progress_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Initially no upper section scores, bonus progress = 0/63 = 0.0
        obs = env._get_observation()
        assert obs[46] == 0.0

        # Add some upper section scores
        env.scorecard[32] = 3  # Aces: 3
        env.scorecard[33] = 6  # Twos: 6
        # Upper sum = 9, bonus progress = 9/63 ≈ 0.143
        obs = env._get_observation()
        assert np.isclose(obs[46], 9 / 63)

        # Fill upper section to exactly 63
        env.scorecard[34] = 9  # Threes: 9
        env.scorecard[35] = 12  # Fours: 12
        env.scorecard[36] = 15  # Fives: 15
        env.scorecard[37] = 18  # Sixes: 18
        # Upper sum = 3+6+9+12+15+18 = 63, bonus progress = 1.0
        obs = env._get_observation()
        assert np.isclose(obs[46], 1.0)

        # Exceed threshold (upper sum = 69)
        env.scorecard[37] = 24  # Sixes: 24 (4 sixes)
        # Upper sum = 3+6+9+12+15+24 = 69, bonus progress = 69/63 ≈ 1.095
        obs = env._get_observation()
        assert np.isclose(obs[46], 69 / 63)

    def test_turn_progress_encoding(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # At start, no turns completed
        obs = env._get_observation()
        assert obs[47] == 0.0

        # After 1 turn
        env.turns_completed = 1
        obs = env._get_observation()
        assert np.isclose(obs[47], 1.0 / 13.0)

        # After 6 turns (mid-game)
        env.turns_completed = 6
        obs = env._get_observation()
        assert np.isclose(obs[47], 6.0 / 13.0)

        # After 13 turns (game complete)
        env.turns_completed = 13
        obs = env._get_observation()
        assert np.isclose(obs[47], 1.0)


class TestActionMasking:
    """Test action masking for MultiDiscrete space."""

    def test_action_masks_roll1(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Roll 1: should allow dice decisions, all categories, and continue
        masks = env.action_masks()
        assert masks.shape == (24,)
        assert all(masks[0:10])  # Dice decisions enabled
        assert all(masks[10:23])  # All scoring categories enabled (none filled yet)
        assert masks[23]  # Continue action enabled

    def test_action_masks_roll2(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Take one reroll to get to Roll 2
        action = np.array([0, 0, 0, 0, 0, 13])  # 13 = continue
        env.step(action)

        # Roll 2: should allow dice decisions, all categories, and continue
        masks = env.action_masks()
        assert masks.shape == (24,)
        assert all(masks[0:10])  # Dice decisions enabled
        assert all(masks[10:23])  # All scoring categories enabled
        assert masks[23]  # Continue action enabled

    def test_action_masks_roll3(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Take two rerolls to get to Roll 3
        action = np.array([0, 0, 0, 0, 0, 13])  # 13 = continue
        env.step(action)
        env.step(action)

        # Roll 3: should allow only scoring categories, no dice or continue
        masks = env.action_masks()
        assert masks.shape == (24,)
        assert not any(masks[0:10])  # Dice decisions disabled
        assert all(masks[10:23])  # All scoring categories enabled (none filled yet)
        assert not masks[23]  # Continue action disabled (must score)

    def test_action_masks_filled_categories(self):
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill some categories
        env.scorecard[32] = 5  # Aces filled
        env.scorecard[33] = 10  # Twos filled
        env.roll_counter = 2  # Roll 3

        masks = env.action_masks()

        # Dice decisions should be disabled
        assert not any(masks[0:10])

        # Aces (index 10) and Twos (index 11) should be disabled
        assert not masks[10]
        assert not masks[11]

        # Other categories should be enabled
        assert all(masks[12:23])

        # Continue should be disabled on Roll 3
        assert not masks[23]

    def test_action_masks_filled_categories_roll1(self):
        """Test that filled categories are masked even on Roll 1."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill some categories
        env.scorecard[32] = 5  # Aces filled
        env.scorecard[33] = 10  # Twos filled
        # Stay on Roll 1 (roll_counter = 0)

        masks = env.action_masks()

        # Dice decisions should be enabled
        assert all(masks[0:10])

        # Aces (index 10) and Twos (index 11) should be disabled
        assert not masks[10]
        assert not masks[11]

        # Other categories should be enabled for early scoring
        assert all(masks[12:23])

        # Continue should be enabled
        assert masks[23]


class TestEarlyScoring:
    """Test early scoring functionality (scoring before Roll 3)."""

    def test_early_scoring_roll1(self):
        """Test that scoring on Roll 1 works correctly."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set known dice
        env.dice = np.array([1, 1, 1, 2, 3])
        assert env.roll_counter == 0  # Roll 1

        # Score in Aces (category 0) on Roll 1, keeping all dice
        action = np.array([1, 1, 1, 1, 1, 0])  # Keep all dice + category 0
        obs, reward, terminated, truncated, info = env.step(action)

        # Should get 3 points (three 1s), reward normalized by /50
        assert reward == 3.0 / 50.0
        assert info["scorecard"][32] == 3
        assert info["scoring_roll"] == 1  # Scored on roll 1
        assert info["turns_completed"] == 1

        # Should not terminate (still have categories left)
        assert not terminated

        # Should be on a new turn (Roll 1)
        assert info["roll_counter"] == 1
        assert env.roll_counter == 0

    def test_early_scoring_roll2(self):
        """Test that scoring on Roll 2 works correctly."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Advance to Roll 2 with continue action
        action_continue = np.array([0, 0, 0, 0, 0, 13])
        env.step(action_continue)
        assert env.roll_counter == 1  # Now on Roll 2

        # Set known dice
        env.dice = np.array([2, 2, 2, 2, 5])

        # Score in Twos (category 1) on Roll 2, keeping all dice
        action = np.array([1, 1, 1, 1, 1, 1])  # Keep all dice + category 1
        obs, reward, terminated, truncated, info = env.step(action)

        # Should get 8 points (four 2s), reward normalized by /50
        assert reward == 8.0 / 50.0
        assert info["scorecard"][33] == 8
        assert info["scoring_roll"] == 2  # Scored on roll 2
        assert info["turns_completed"] == 1

        # Should be on a new turn
        assert info["roll_counter"] == 1
        assert env.roll_counter == 0

    def test_continue_action_roll1(self):
        """Test that continue action (13) on Roll 1 advances to Roll 2."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        initial_dice = env.dice.copy()

        # Use continue action with reroll all
        action = np.array([0, 0, 0, 0, 0, 13])
        obs, reward, terminated, truncated, info = env.step(action)

        assert reward == 0.0
        assert not terminated
        assert info["roll_counter"] == 2  # Now on Roll 2
        assert env.roll_counter == 1

    def test_continue_action_roll2(self):
        """Test that continue action (13) on Roll 2 advances to Roll 3."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Advance to Roll 2
        action = np.array([0, 0, 0, 0, 0, 13])
        env.step(action)
        assert env.roll_counter == 1

        # Continue to Roll 3
        obs, reward, terminated, truncated, info = env.step(action)

        assert reward == 0.0
        assert not terminated
        assert info["roll_counter"] == 3  # Now on Roll 3
        assert env.roll_counter == 2

    def test_early_scoring_applies_dice_decisions(self):
        """Test that dice reroll decisions are applied before early scoring."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set known dice - we'll reroll some before scoring
        env.dice = np.array([1, 2, 3, 4, 5])
        # Sorted: [1, 2, 3, 4, 5]

        # Keep dice positions 0,1 (values 1,2), reroll positions 2,3,4
        # Then score in Chance (category 12)
        # Note: We can't predict what the rerolled dice will be, so we test Chance
        action = np.array([1, 1, 0, 0, 0, 12])  # Keep smallest 2, reroll rest, score Chance

        obs, reward, terminated, truncated, info = env.step(action)

        # Should have scored something (dice were rerolled then scored), normalized by /50
        assert reward >= 3.0 / 50.0  # At minimum, kept 1+2 = 3
        assert info["scorecard"][44] is not None  # Chance is filled
        assert info["scoring_roll"] == 1

    def test_game_completion_with_early_scoring(self):
        """Test that game completes correctly when using early scoring."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill all 13 categories using early scoring on Roll 1
        for category_idx in range(13):
            env.dice = np.array([1, 2, 3, 4, 5])
            env.roll_counter = 0  # Ensure on Roll 1
            action = np.array([0, 0, 0, 0, 0, category_idx])
            obs, reward, terminated, truncated, info = env.step(action)

            if category_idx == 12:  # Last category
                assert terminated
                assert info["turns_completed"] == 13
            else:
                assert not terminated
                assert env.roll_counter == 0  # Should be on new turn's Roll 1


class TestEdgeCases:
    """Test edge cases and error handling."""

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
