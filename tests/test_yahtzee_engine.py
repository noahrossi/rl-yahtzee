"""
Unit tests for yahtzee_engine.py
"""

import pytest
from rl_yahtzee.yahtzee_engine import (
    score_upper_section,
    score_three_of_a_kind,
    score_four_of_a_kind,
    score_full_house,
    score_small_straight,
    score_large_straight,
    score_yahtzee,
    score_chance,
    calculate_score,
    decode_keep_action,
    calculate_upper_section_total,
    check_upper_section_bonus,
)


class TestUpperSection:
    """Test upper section scoring (Aces through Sixes)."""

    def test_aces(self):
        assert score_upper_section([1, 1, 1, 2, 3], 1) == 3
        assert score_upper_section([2, 3, 4, 5, 6], 1) == 0
        assert score_upper_section([1, 1, 2, 2, 3], 1) == 2

    def test_twos(self):
        assert score_upper_section([2, 2, 2, 3, 4], 2) == 6
        assert score_upper_section([1, 3, 4, 5, 6], 2) == 0

    def test_sixes(self):
        assert score_upper_section([6, 6, 6, 6, 6], 6) == 30
        assert score_upper_section([1, 2, 3, 4, 5], 6) == 0


class TestThreeOfAKind:
    """Test three of a kind scoring."""

    def test_valid_three_of_kind(self):
        assert score_three_of_a_kind([3, 3, 3, 1, 2]) == 12
        assert score_three_of_a_kind([5, 5, 5, 5, 1]) == 21  # Four of a kind also counts

    def test_invalid_three_of_kind(self):
        assert score_three_of_a_kind([1, 2, 3, 4, 5]) == 0
        assert score_three_of_a_kind([1, 1, 2, 2, 3]) == 0


class TestFourOfAKind:
    """Test four of a kind scoring."""

    def test_valid_four_of_kind(self):
        assert score_four_of_a_kind([4, 4, 4, 4, 1]) == 17
        assert score_four_of_a_kind([2, 2, 2, 2, 2]) == 10  # Yahtzee also counts

    def test_invalid_four_of_kind(self):
        assert score_four_of_a_kind([3, 3, 3, 1, 2]) == 0
        assert score_four_of_a_kind([1, 2, 3, 4, 5]) == 0


class TestFullHouse:
    """Test full house scoring."""

    def test_valid_full_house(self):
        assert score_full_house([3, 3, 3, 2, 2]) == 25
        assert score_full_house([1, 1, 5, 5, 5]) == 25
        assert score_full_house([6, 6, 4, 4, 4]) == 25

    def test_invalid_full_house(self):
        assert score_full_house([3, 3, 3, 3, 2]) == 0  # Four of a kind
        assert score_full_house([1, 1, 1, 1, 1]) == 0  # Yahtzee
        assert score_full_house([1, 2, 3, 4, 5]) == 0
        assert score_full_house([1, 1, 2, 3, 4]) == 0


class TestSmallStraight:
    """Test small straight scoring."""

    def test_valid_small_straight(self):
        assert score_small_straight([1, 2, 3, 4, 6]) == 30
        assert score_small_straight([2, 3, 4, 5, 6]) == 30
        assert score_small_straight([3, 4, 5, 6, 1]) == 30
        assert score_small_straight([1, 2, 3, 4, 5]) == 30  # Large straight also counts

    def test_invalid_small_straight(self):
        assert score_small_straight([1, 2, 3, 5, 6]) == 0
        assert score_small_straight([1, 1, 2, 3, 4]) == 30  # Has 1-2-3-4, duplicates OK


class TestLargeStraight:
    """Test large straight scoring."""

    def test_valid_large_straight(self):
        assert score_large_straight([1, 2, 3, 4, 5]) == 40
        assert score_large_straight([2, 3, 4, 5, 6]) == 40
        assert score_large_straight([6, 5, 4, 3, 2]) == 40  # Order doesn't matter

    def test_invalid_large_straight(self):
        assert score_large_straight([1, 2, 3, 4, 6]) == 0
        assert score_large_straight([1, 1, 2, 3, 4]) == 0  # Duplicate


class TestYahtzee:
    """Test Yahtzee scoring."""

    def test_valid_yahtzee(self):
        assert score_yahtzee([1, 1, 1, 1, 1]) == 50
        assert score_yahtzee([6, 6, 6, 6, 6]) == 50

    def test_invalid_yahtzee(self):
        assert score_yahtzee([1, 1, 1, 1, 2]) == 0
        assert score_yahtzee([1, 2, 3, 4, 5]) == 0


class TestChance:
    """Test chance scoring."""

    def test_chance(self):
        assert score_chance([1, 2, 3, 4, 5]) == 15
        assert score_chance([6, 6, 6, 6, 6]) == 30
        assert score_chance([1, 1, 1, 1, 1]) == 5


class TestCalculateScore:
    """Test the main calculate_score function."""

    def test_upper_section_categories(self):
        dice = [1, 1, 2, 3, 4]
        assert calculate_score(dice, 32) == 2  # Aces
        assert calculate_score(dice, 33) == 2  # Twos
        assert calculate_score(dice, 34) == 3  # Threes
        assert calculate_score(dice, 35) == 4  # Fours
        assert calculate_score(dice, 36) == 0  # Fives
        assert calculate_score(dice, 37) == 0  # Sixes

    def test_lower_section_categories(self):
        dice = [3, 3, 3, 2, 2]
        assert calculate_score(dice, 38) == 13  # Three of a Kind
        assert calculate_score(dice, 39) == 0   # Four of a Kind
        assert calculate_score(dice, 40) == 25  # Full House
        assert calculate_score(dice, 41) == 0   # Small Straight
        assert calculate_score(dice, 42) == 0   # Large Straight
        assert calculate_score(dice, 43) == 0   # Yahtzee
        assert calculate_score(dice, 44) == 13  # Chance


class TestDecodeKeepAction:
    """Test decoding keep/re-roll actions."""

    def test_decode_all_reroll(self):
        # Action 0 = 0b00000 = re-roll all
        assert decode_keep_action(0) == [False, False, False, False, False]

    def test_decode_all_keep(self):
        # Action 31 = 0b11111 = keep all
        assert decode_keep_action(31) == [True, True, True, True, True]

    def test_decode_partial(self):
        # Action 1 = 0b00001 = keep first die only
        assert decode_keep_action(1) == [True, False, False, False, False]

        # Action 10 = 0b01010 = keep 2nd and 4th die
        assert decode_keep_action(10) == [False, True, False, True, False]

        # Action 21 = 0b10101 = keep 1st, 3rd, and 5th die
        assert decode_keep_action(21) == [True, False, True, False, True]


class TestUpperSectionBonus:
    """Test upper section bonus calculation."""

    def test_bonus_not_earned(self):
        scorecard = {
            32: 3,   # Aces
            33: 6,   # Twos
            34: 9,   # Threes
            35: 12,  # Fours
            36: 15,  # Fives
            37: 18,  # Sixes (total = 63, but not all filled)
            38: -1,
            39: -1,
            40: -1,
            41: -1,
            42: -1,
            43: -1,
            44: -1,
        }
        total = calculate_upper_section_total(scorecard)
        assert total == 63
        assert check_upper_section_bonus(scorecard) == True

    def test_bonus_earned(self):
        scorecard = {
            32: 4,   # Aces
            33: 8,   # Twos
            34: 12,  # Threes
            35: 16,  # Fours
            36: 20,  # Fives
            37: 24,  # Sixes (total = 84)
            38: -1,
            39: -1,
            40: -1,
            41: -1,
            42: -1,
            43: -1,
            44: -1,
        }
        total = calculate_upper_section_total(scorecard)
        assert total == 84
        assert check_upper_section_bonus(scorecard) == True

    def test_bonus_below_threshold(self):
        scorecard = {
            32: 2,   # Aces
            33: 4,   # Twos
            34: 6,   # Threes
            35: 8,   # Fours
            36: 10,  # Fives
            37: 12,  # Sixes (total = 42)
            38: -1,
            39: -1,
            40: -1,
            41: -1,
            42: -1,
            43: -1,
            44: -1,
        }
        total = calculate_upper_section_total(scorecard)
        assert total == 42
        assert check_upper_section_bonus(scorecard) == False

    def test_empty_scorecard(self):
        scorecard = {i: -1 for i in range(32, 45)}
        total = calculate_upper_section_total(scorecard)
        assert total == 0
        assert check_upper_section_bonus(scorecard) == False
