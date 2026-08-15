"""
Gymnasium environment for Yahtzee.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections.abc import Sequence
from typing import Any, Optional

from rl_yahtzee.constants import (
    NUM_DICE,
    DICE_FACES,
    NUM_CATEGORIES,
    NUM_TURNS,
    CATEGORY_ACTION_START,
    CATEGORY_ACTION_END,
    UPPER_SECTION_BONUS_THRESHOLD,
    ACTION_SPACE_NVEC,
    ACTION_MASK_SIZE,
    OBSERVATION_DIM,
    OBS_DICE_DIM,
    OBS_SCORECARD_START,
    OBS_ROLL_COUNTER_START,
    OBS_BONUS_PROGRESS_IDX,
    OBS_TURN_PROGRESS_IDX,
    MASK_DICE_END,
    MASK_CATEGORY_START,
    MAX_YAHTZEE_SCORE,
)
from rl_yahtzee.yahtzee_engine import (
    calculate_score,
    check_upper_section_bonus,
    calculate_upper_section_total,
    decode_keep_action_sorted,
    UPPER_SECTION_BONUS,
    CATEGORIES,
)


class YahtzeeEnv(gym.Env):
    """
    Gymnasium environment for Yahtzee with dual-head action space.

    Action Space: MultiDiscrete([32, 13])
        - Dimension 0: Keep-mask pattern (0-31). Bit i selects whether to keep the
          i-th sorted die (1=keep, 0=reroll); a single categorical over all 32 patterns.
        - Dimension 1: Category selection (0-12 = score in category)
        - On Rolls 1-2: Only the keep-mask is active (categories masked)
        - On Roll 3: Only category selection active (keep-mask masked)

    Observation Space: Box(48,) - all dimensions normalized to [-1, 1] or [0, 1]
        - 0-29: Dice (5 x 6 one-hot vectors, sorted smallest to largest)
        - 30-42: Scorecard availability mask (1 = available, 0 = filled)
        - 43-45: Roll counter (3-dimensional one-hot, range [0, 1])
        - 46: Bonus progress = upper_sum / 63 (range [0, 1+])
        - 47: Turn progress = turns_completed / 13 (range [0, 1])
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        invalid_move_penalty: float = 0.0,
        yahtzee_boost_prob: float = 0.0,
    ):
        super().__init__()

        # Action space: MultiDiscrete with a 32-way keep-mask head + 13 category choices
        # Rolls 1-2: Only the keep-mask used (categories masked)
        # Roll 3: Only category selection used (keep-mask masked)
        self.action_space = spaces.MultiDiscrete(ACTION_SPACE_NVEC)

        # Observation space: 48 dimensions, normalized to [-1, 1] or [0, 1]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBSERVATION_DIM,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.invalid_move_penalty = invalid_move_penalty
        self.yahtzee_boost_prob = yahtzee_boost_prob

        # Game state
        self.dice: np.ndarray = np.zeros(NUM_DICE, dtype=np.int32)
        self.scorecard: dict[int, int] = {}  # Maps category action (32-44) to score
        self.roll_counter: int = 0  # 0 = Roll 1, 1 = Roll 2, 2 = Roll 3
        self.upper_bonus_earned: bool = False
        self.total_score: int = 0

        # Episode tracking
        self.invalid_move_count: int = 0
        self.turns_completed: int = 0

        # RNG
        self.np_random = None
        self.seed()

    def seed(self, seed: Optional[int] = None):
        """Set random seed."""
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def _roll_all_dice(self) -> np.ndarray:
        """Roll all 5 dice, with optional yahtzee boost."""
        if self.yahtzee_boost_prob > 0 and self.np_random.random() < self.yahtzee_boost_prob:
            # Force a yahtzee: all dice same value
            value = self.np_random.integers(1, DICE_FACES + 1)
            return np.full(NUM_DICE, value, dtype=np.int32)
        else:
            return self.np_random.integers(1, DICE_FACES + 1, size=NUM_DICE, dtype=np.int32)

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to start a new game."""
        super().reset(seed=seed)

        if seed is not None:
            self.seed(seed)

        # Initialize scorecard with -1 for all categories (empty)
        self.scorecard = {i: -1 for i in range(CATEGORY_ACTION_START, CATEGORY_ACTION_END)}

        # Roll initial dice
        self.dice = self._roll_all_dice()
        self.roll_counter = 0  # We're on Roll 1

        # Reset tracking
        self.upper_bonus_earned = False
        self.total_score = 0
        self.invalid_move_count = 0
        self.turns_completed = 0

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def set_state(
        self,
        dice: Sequence[int],
        scorecard: dict[int, int],
        roll_counter: int,
        turns_completed: int,
    ) -> np.ndarray:
        """
        Overwrite the game state and return the resulting observation.

        Intended for tooling that needs to construct arbitrary positions — the
        visualizer's manual mode, tests — rather than for normal play. Routing
        such tools through here keeps them from reimplementing (and drifting
        from) the observation encoding in _get_observation.

        Args:
            dice: 5 dice values (1-6), in any order
            scorecard: Maps category action (32-44) to score, -1 for empty
            roll_counter: 0 = Roll 1, 1 = Roll 2, 2 = Roll 3
            turns_completed: Number of categories already scored (0-13)

        Returns:
            The observation for the resulting state
        """
        self.dice = np.asarray(dice, dtype=np.int32)
        self.scorecard = dict(scorecard)
        self.roll_counter = roll_counter
        self.turns_completed = turns_completed
        self.upper_bonus_earned = check_upper_section_bonus(self.scorecard)
        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """
        Construct the 48-dimensional normalized observation.

        Layout:
            - 0-29: Dice (5 x 6 one-hot vectors, sorted smallest to largest)
            - 30-42: Scorecard availability mask (1 = available, 0 = filled)
            - 43-45: Roll counter (3D one-hot, range [0, 1])
            - 46: Bonus progress = upper_sum / 63 (range [0, 1+])
            - 47: Turn progress = turns_completed / 13 (range [0, 1])
        """
        obs = np.zeros(OBSERVATION_DIM, dtype=np.float32)

        # Dice: sorted one-hot encoding (5 dice x 6 values = 30 dimensions)
        sorted_dice = np.sort(self.dice)
        for i, die_value in enumerate(sorted_dice):
            obs[i * DICE_FACES + (die_value - 1)] = 1.0

        # Scorecard: 13 values, binary availability mask
        # 1.0 for available (empty), 0.0 for filled
        for i, category_action in enumerate(range(CATEGORY_ACTION_START, CATEGORY_ACTION_END)):
            score = self.scorecard[category_action]
            obs[OBS_SCORECARD_START + i] = 1.0 if score == -1 else 0.0

        # Roll counter: one-hot
        obs[OBS_ROLL_COUNTER_START + self.roll_counter] = 1.0

        # Bonus progress: upper_sum / 63
        # 0.0 = no progress, 1.0 = reached bonus threshold
        upper_sum = calculate_upper_section_total(self.scorecard)
        obs[OBS_BONUS_PROGRESS_IDX] = upper_sum / float(UPPER_SECTION_BONUS_THRESHOLD)

        # Turn progress: turns_completed / 13
        # 0.0 = start of game, 1.0 = last turn (13/13)
        obs[OBS_TURN_PROGRESS_IDX] = self.turns_completed / float(NUM_TURNS)

        return obs

    def _get_info(self) -> dict:
        """Get additional info dict."""
        return {
            "dice": self.dice.copy(),
            "scorecard": self.scorecard.copy(),
            "roll_counter": self.roll_counter + 1,  # 1-indexed for humans
            "turns_completed": self.turns_completed,
            "total_score": self.total_score,
            "upper_bonus_earned": self.upper_bonus_earned,
        }

    def _is_game_over(self) -> bool:
        """Check if all categories have been filled."""
        return all(score != -1 for score in self.scorecard.values())

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the environment.

        Dual-head action space:
        - Rolls 1-2: Only the keep-mask (action[0]) is used, auto-advance roll
        - Roll 3: Only category choice (action[1]) is used, keep-mask ignored

        Args:
            action: np.array of shape (2,) for MultiDiscrete([32, 13])
                action[0]: keep-mask pattern (0-31) over sorted dice - used on Rolls 1-2
                action[1]: category choice (0-12) - used on Roll 3

        Returns:
            observation, reward, terminated, truncated, info
        """
        terminated = False
        truncated = False
        reward = 0.0
        info = {}

        if self.roll_counter < 2:
            # Rolls 1-2: Process the keep-mask pattern, then auto-advance roll
            keep_mask = decode_keep_action_sorted(int(action[0]), self.dice.tolist())

            # Reroll every die not kept by the chosen pattern
            for original_pos in range(NUM_DICE):
                if not keep_mask[original_pos]:
                    self.dice[original_pos] = self.np_random.integers(1, DICE_FACES + 1)

            # Auto-advance to next roll
            self.roll_counter += 1
            reward = 0.0

            info = self._get_info()
            observation = self._get_observation()
            return observation, reward, terminated, truncated, info

        else:
            # Roll 3: Process category selection (keep-mask ignored)
            category_choice = int(action[1])

            # Map category_choice to action index (0 → 32, 1 → 33, ..., 12 → 44)
            category_action = CATEGORY_ACTION_START + category_choice

            # Check if category is already filled (shouldn't happen with proper masking)
            if self.scorecard[category_action] != -1:
                reward = self.invalid_move_penalty / float(MAX_YAHTZEE_SCORE)
                terminated = True
                info = self._get_info()
                info["invalid_action"] = "category_already_filled"
                self.invalid_move_count += 1
                return self._get_observation(), reward, terminated, truncated, info

            # Score the category
            score = calculate_score(self.dice.tolist(), category_action)
            self.scorecard[category_action] = score
            reward = float(score)

            # Check for upper section bonus
            if not self.upper_bonus_earned:
                if check_upper_section_bonus(self.scorecard):
                    reward += UPPER_SECTION_BONUS
                    self.upper_bonus_earned = True

            # Update game state
            self.total_score += int(reward)
            self.turns_completed += 1

            # Check if game is over
            if self._is_game_over():
                terminated = True
            else:
                # Start new turn
                self.dice = self._roll_all_dice()
                self.roll_counter = 0

            info = self._get_info()
            info["scoring_roll"] = 3  # Always score on Roll 3
            observation = self._get_observation()

            # Normalize reward (max single score is 50 for yahtzee)
            reward = reward / float(MAX_YAHTZEE_SCORE)
            return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """
        Return flattened action mask for MultiDiscrete space.

        Shape: (45,) = sum([32, 13])
        Layout:
            - Indices 0-31: Keep-mask patterns (one per 2^5 keep/reroll combination)
            - Indices 32-44: Category selection (13 scoring categories)

        Dual-head masking strategy:
            - Rolls 1-2: Enable all keep patterns (0-31), mask ALL categories (32-44)
            - Roll 3: Mask ALL keep patterns (0-31), enable unfilled categories (32-44)

        Returns:
            np.ndarray of shape (ACTION_MASK_SIZE,) with True for valid actions, False for invalid
        """
        # Initialize all masks to False
        mask = np.zeros(ACTION_MASK_SIZE, dtype=np.bool_)

        if self.roll_counter < 2:  # Rolls 1-2: keep-mask only
            # Every keep pattern is always legal (indices 0-31)
            mask[0:MASK_DICE_END] = True
            # Categories are masked (indices 32-44 stay False)

        else:  # Roll 3: category selection only
            # Keep patterns are masked (indices 0-31 stay False)
            # Enable unfilled scoring categories (indices 10-22)
            for i, category_action in enumerate(range(CATEGORY_ACTION_START, CATEGORY_ACTION_END)):
                if self.scorecard[category_action] == -1:  # Empty
                    mask[MASK_CATEGORY_START + i] = True

        return mask

    def render(self):
        """Render the current state (optional)."""
        if self.render_mode == "human":
            from rl_yahtzee.yahtzee_engine import format_dice, format_scorecard

            print(f"\nRoll {self.roll_counter + 1}/3")
            print(f"Dice: {format_dice(self.dice.tolist())}")
            print(format_scorecard(self.scorecard))
