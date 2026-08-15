"""
Unit tests for yahtzee_env.py
"""

import pytest
import numpy as np
from gymnasium import spaces
from rl_yahtzee.yahtzee_env import YahtzeeEnv


class TestYahtzeeEnvBasics:
    """Test basic environment functionality."""

    def test_env_creation(self):
        env = YahtzeeEnv()
        assert isinstance(env.action_space, spaces.MultiDiscrete)
        assert env.action_space.nvec.tolist() == [32, 13]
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
    """Test re-roll actions via MultiDiscrete space (dual-head mode)."""

    def test_valid_reroll_roll1(self):
        """Test that dice decisions work on Roll 1 and auto-advance to Roll 2."""
        env = YahtzeeEnv()
        obs, _ = env.reset(seed=42)

        # Get initial dice
        initial_dice = env.dice.copy()

        # Re-roll all dice: keep-pattern 0 (keep nothing), category ignored on Rolls 1-2
        action = np.array([0, 0])  # Category value ignored
        obs, reward, terminated, truncated, info = env.step(action)

        # Should not terminate
        assert not terminated
        assert not truncated

        # Reward should be 0 for re-roll phase
        assert reward == 0.0

        # Roll counter should auto-increment
        assert info["roll_counter"] == 2
        assert env.roll_counter == 1

    def test_valid_reroll_roll2(self):
        """Test that dice decisions work on Roll 2 and auto-advance to Roll 3."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Do first re-roll (keep-pattern 0 = reroll all)
        action = np.array([0, 0])
        env.step(action)
        assert env.roll_counter == 1  # Now on Roll 2

        # Do second re-roll
        obs, reward, terminated, truncated, info = env.step(action)

        assert not terminated
        assert reward == 0.0
        assert info["roll_counter"] == 3  # Now on Roll 3
        assert env.roll_counter == 2

    def test_keep_all_dice(self):
        """Test keeping all dice on Roll 1."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        initial_dice = env.dice.copy()

        # Keep all dice: keep-pattern 31 (all 5 bits set)
        action = np.array([31, 0])  # Category ignored
        obs, reward, terminated, truncated, info = env.step(action)

        # Dice should not change
        np.testing.assert_array_equal(env.dice, initial_dice)
        assert info["roll_counter"] == 2  # Auto-advanced to Roll 2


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
        action = np.array([0, 0])  # Keep-pattern ignored on Roll 3, category 0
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
        action = np.array([0, 0])  # Category 0 = Aces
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
            action = np.array([0, category_idx])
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
            action = np.array([0, category_idx])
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
    """Test action masking for MultiDiscrete space (dual-head mode)."""

    def test_action_masks_roll1(self):
        """Roll 1: dice enabled, categories masked."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        masks = env.action_masks()
        assert masks.shape == (45,)
        assert all(masks[0:32])  # All keep patterns enabled
        assert not any(masks[32:45])  # All categories masked on Roll 1

    def test_action_masks_roll2(self):
        """Roll 2: dice enabled, categories masked."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Take one reroll to get to Roll 2
        action = np.array([0, 0])
        env.step(action)

        masks = env.action_masks()
        assert masks.shape == (45,)
        assert all(masks[0:32])  # All keep patterns enabled
        assert not any(masks[32:45])  # All categories masked on Roll 2

    def test_action_masks_roll3(self):
        """Roll 3: dice masked, categories enabled."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Take two rerolls to get to Roll 3
        action = np.array([0, 0])
        env.step(action)
        env.step(action)

        masks = env.action_masks()
        assert masks.shape == (45,)
        assert not any(masks[0:32])  # Keep patterns masked
        assert all(masks[32:45])  # All scoring categories enabled (none filled yet)

    def test_action_masks_filled_categories_roll3(self):
        """Test that filled categories are masked on Roll 3."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Fill some categories
        env.scorecard[32] = 5  # Aces filled
        env.scorecard[33] = 10  # Twos filled
        env.roll_counter = 2  # Roll 3

        masks = env.action_masks()

        # Keep patterns should be masked
        assert not any(masks[0:32])

        # Aces (index 32) and Twos (index 33) should be disabled
        assert not masks[32]
        assert not masks[33]

        # Other categories should be enabled
        assert all(masks[34:45])


class TestDualHeadBehavior:
    """Test dual-head behavior (Roll 1-2 = dice only, Roll 3 = category only)."""

    def test_full_turn_flow(self):
        """Test a complete turn: Roll 1 -> Roll 2 -> Roll 3 -> Score."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Roll 1: keep-pattern 31 (keep all), auto-advance
        action = np.array([31, 0])  # Keep all, category ignored
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward == 0.0
        assert env.roll_counter == 1  # Now on Roll 2

        # Roll 2: keep-pattern 0 (reroll all), auto-advance
        action = np.array([0, 0])  # Reroll all, category ignored
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward == 0.0
        assert env.roll_counter == 2  # Now on Roll 3

        # Roll 3: category selection only
        env.dice = np.array([1, 1, 1, 2, 3])  # Set known dice for testing
        action = np.array([0, 0])  # Keep-pattern ignored, category 0 (Aces)
        obs, reward, terminated, truncated, info = env.step(action)

        # Should score 3 for Aces (three 1s)
        assert reward == 3.0 / 50.0
        assert info["scorecard"][32] == 3
        assert info["scoring_roll"] == 3
        assert env.roll_counter == 0  # Back to Roll 1 of new turn

    def test_dice_ignored_on_roll3(self):
        """Test that dice decisions are ignored on Roll 3."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Advance to Roll 3
        env.roll_counter = 2
        env.dice = np.array([1, 1, 1, 1, 1])  # Yahtzee

        initial_dice = env.dice.copy()

        # Try to reroll dice on Roll 3 (keep-pattern should be ignored)
        action = np.array([0, 11])  # Keep-pattern 0 (ignored) + Yahtzee category
        obs, reward, terminated, truncated, info = env.step(action)

        # Should have scored Yahtzee, dice unchanged before scoring
        assert reward == 50.0 / 50.0  # Yahtzee = 50 points
        assert info["scorecard"][43] == 50  # Category 11 = action 43

    def test_category_ignored_on_roll1(self):
        """Test that category selection is ignored on Rolls 1-2."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        env.dice = np.array([1, 1, 1, 1, 1])  # Yahtzee

        # Try to score on Roll 1 (category should be ignored, only keep-mask applied)
        action = np.array([31, 11])  # Keep all + Yahtzee category
        obs, reward, terminated, truncated, info = env.step(action)

        # Should NOT score - just advance roll
        assert reward == 0.0
        assert info["scorecard"][43] == -1  # Yahtzee not scored
        assert env.roll_counter == 1  # Advanced to Roll 2

    def test_always_scores_on_roll3(self):
        """Test that scoring always happens on Roll 3."""
        env = YahtzeeEnv()
        env.reset(seed=42)

        # Set to Roll 3 with specific dice
        env.roll_counter = 2
        env.dice = np.array([3, 3, 3, 4, 5])

        # Score in Threes (category 2)
        action = np.array([0, 2])
        obs, reward, terminated, truncated, info = env.step(action)

        assert reward == 9.0 / 50.0  # Three 3s = 9 points
        assert info["scorecard"][34] == 9
        assert info["scoring_roll"] == 3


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


class TestSetState:
    """Test set_state, the public hook tooling uses to build arbitrary positions."""

    def test_reproduces_an_equivalently_played_state(self):
        played = YahtzeeEnv()
        played.reset(seed=7)
        played.step(np.array([0b00011, 0]))  # Roll 1 -> keep two smallest
        played.step(np.array([0b11000, 0]))  # Roll 2 -> keep two largest
        played.step(np.array([0, 12]))       # Roll 3 -> score Chance

        rebuilt = YahtzeeEnv()
        rebuilt_obs = rebuilt.set_state(
            played.dice, played.scorecard, played.roll_counter, played.turns_completed
        )

        np.testing.assert_array_equal(rebuilt_obs, played._get_observation())
        np.testing.assert_array_equal(rebuilt.action_masks(), played.action_masks())

    def test_recomputes_upper_bonus(self):
        env = YahtzeeEnv()
        scorecard = {i: -1 for i in range(32, 45)}
        for action, score in zip(range(32, 38), [3, 6, 9, 12, 15, 18]):  # sums to 63
            scorecard[action] = score

        env.set_state([1, 2, 3, 4, 5], scorecard, 2, 6)

        assert env.upper_bonus_earned is True


class TestVisualizerEncodingParity:
    """
    Guard against the visualizer's manual mode drifting from the env encoding.

    Manual mode once reimplemented _get_observation and fell behind it, feeding
    the model a stale encoding for the scorecard and bonus-progress dimensions.
    """

    def test_manual_mode_matches_env_observation(self):
        from rl_yahtzee.visualizer import build_observation_and_masks

        scorecard = {i: -1 for i in range(32, 45)}
        scorecard[32] = 3   # Aces
        scorecard[36] = 20  # Fives

        obs, masks = build_observation_and_masks([3, 3, 3, 5, 6], scorecard, 1, 2)

        reference = YahtzeeEnv()
        expected_obs = reference.set_state([3, 3, 3, 5, 6], scorecard, 1, 2)

        np.testing.assert_array_equal(obs, expected_obs)
        np.testing.assert_array_equal(masks, reference.action_masks())

    def test_manual_mode_encoding_semantics(self):
        """Pin the semantics that drifted, independently of the env implementation."""
        from rl_yahtzee.visualizer import build_observation_and_masks

        scorecard = {i: -1 for i in range(32, 45)}
        scorecard[32] = 3   # Aces filled
        scorecard[36] = 20  # Fives filled

        obs, _ = build_observation_and_masks([3, 3, 3, 5, 6], scorecard, 1, 2)

        # Scorecard dims are an availability mask: 0.0 filled, 1.0 available
        assert obs[30] == 0.0  # Aces, filled
        assert obs[34] == 0.0  # Fives, filled
        assert obs[31] == 1.0  # Twos, available

        # Bonus progress counts up toward the threshold, not down from it
        assert obs[46] == pytest.approx(23 / 63)
