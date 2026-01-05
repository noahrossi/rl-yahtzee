"""
Gymnasium environment for Yahtzee.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, Any, List, Optional

from src.yahtzee_engine import (
    calculate_score,
    decode_keep_action,
    decode_keep_action_sorted,
    check_upper_section_bonus,
    calculate_upper_section_total,
    UPPER_SECTION_BONUS,
    CATEGORIES,
)


class YahtzeeEnv(gym.Env):
    """
    Gymnasium environment for Yahtzee.

    Action Space: MultiDiscrete([2, 2, 2, 2, 2, 14])
        - Dimensions 0-4: Binary keep/reroll for each sorted die (0=reroll, 1=keep)
        - Dimension 5: Category selection (0-12 = score in category, 13 = continue rolling)
        - On Rolls 1-2: Dice decisions + category/continue active. Agent can score early.
        - On Roll 3: Only category 0-12 active (must score, continue is masked)

    Observation Space: Box(48,) - all dimensions normalized to [-1, 1] or [0, 1]
        - 0-29: Dice (5 x 6 one-hot vectors, sorted smallest to largest)
        - 30-42: Scorecard normalized by /50 (-1 for empty, [0, 1] for filled)
        - 43-45: Roll counter (3-dimensional one-hot, range [0, 1])
        - 46: Bonus progress = (63 - upper_sum) / 63 (range [-0.33, 1])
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

        # Action space: MultiDiscrete with 5 binary dice decisions + 14 category choices
        # Categories 0-12 = score in that category, 13 = continue rolling
        self.action_space = spaces.MultiDiscrete([2, 2, 2, 2, 2, 14])

        # Observation space: 48 dimensions, normalized to [-1, 1] or [0, 1]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(48,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.invalid_move_penalty = invalid_move_penalty
        self.yahtzee_boost_prob = yahtzee_boost_prob

        # Game state
        self.dice: np.ndarray = np.zeros(5, dtype=np.int32)
        self.scorecard: Dict[int, int] = {}  # Maps category action (32-44) to score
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
            value = self.np_random.integers(1, 7)
            return np.full(5, value, dtype=np.int32)
        else:
            return self.np_random.integers(1, 7, size=5, dtype=np.int32)

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to start a new game."""
        super().reset(seed=seed)

        if seed is not None:
            self.seed(seed)

        # Initialize scorecard with -1 for all categories (empty)
        self.scorecard = {i: -1 for i in range(32, 45)}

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
        obs = np.zeros(48, dtype=np.float32)

        # Dice: sorted one-hot encoding (5 dice x 6 values = 30 dimensions)
        sorted_dice = np.sort(self.dice)
        for i, die_value in enumerate(sorted_dice):
            obs[i * 6 + (die_value - 1)] = 1.0

        # Scorecard: 13 values (indices 30-42), binary availability mask
        # 1.0 for available (empty), 0.0 for filled
        for i, category_action in enumerate(range(32, 45)):
            score = self.scorecard[category_action]
            obs[30 + i] = 1.0 if score == -1 else 0.0

        # Roll counter: one-hot (indices 43-45)
        obs[43 + self.roll_counter] = 1.0

        # Bonus progress: upper_sum / 63
        # 0.0 = no progress, 1.0 = reached bonus threshold
        upper_sum = calculate_upper_section_total(self.scorecard)
        obs[46] = upper_sum / 63.0

        # Turn progress: turns_completed / 13
        # 0.0 = start of game, 1.0 = last turn (13/13)
        obs[47] = self.turns_completed / 13.0

        return obs

    def _get_info(self) -> Dict:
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

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            action: np.array of shape (6,) for MultiDiscrete([2,2,2,2,2,14])
                action[0:5]: dice decisions (0=reroll, 1=keep)
                action[5]: category choice (0-12 = score in category, 13 = continue rolling)

        Returns:
            observation, reward, terminated, truncated, info
        """
        terminated = False
        truncated = False
        reward = 0.0
        info = {}

        # Decode the action
        dice_decisions = action[0:5]  # Binary array
        category_choice = int(action[5])  # Integer 0-13

        # Rolls 1-2: Process dice rerolls first
        if self.roll_counter < 2:
            # Sort dice to map decisions to correct positions
            sorted_indices = np.argsort(self.dice)

            # Apply reroll decisions
            for sorted_pos in range(5):
                if dice_decisions[sorted_pos] == 0:  # Reroll this die
                    original_pos = sorted_indices[sorted_pos]
                    self.dice[original_pos] = self.np_random.integers(1, 7)

        # Determine if we should score
        # Score if: Roll 3 (must score) OR Rolls 1-2 with category < 13 (early scoring)
        should_score = self.roll_counter == 2 or category_choice < 13

        if should_score:
            # Dice decisions are ignored on Roll 3 (already processed above for Rolls 1-2)

            # Map category_choice to action index (0 → 32, 1 → 33, ..., 12 → 44)
            category_action = 32 + category_choice

            # Check if category is already filled (shouldn't happen with proper masking)
            if self.scorecard[category_action] != -1:
                reward = self.invalid_move_penalty / 50.0  # Normalize penalty too
                terminated = True
                info = self._get_info()
                info["invalid_action"] = "category_already_filled"
                self.invalid_move_count += 1
                return self._get_observation(), reward, terminated, truncated, info

            # Capture roll number before reset (1-indexed for humans)
            scoring_roll = self.roll_counter + 1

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
            info["scoring_roll"] = scoring_roll
            observation = self._get_observation()

            # Normalize reward (max single score is 50 for yahtzee)
            reward = reward / 50.0
            return observation, reward, terminated, truncated, info

        else:
            # Continue rolling (category_choice == 13 on Rolls 1-2)
            self.roll_counter += 1
            reward = 0.0

        info = self._get_info()
        observation = self._get_observation()

        return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """
        Return flattened action mask for MultiDiscrete space.

        Shape: (24,) = sum([2,2,2,2,2,14])
        Layout:
            - Indices 0-9: Dice decisions (2 options per die × 5 dice)
            - Indices 10-22: Category selection (13 scoring categories)
            - Index 23: Continue rolling action

        Dynamic masking strategy:
            - Rolls 1-2: Enable dice decisions, unfilled categories, and continue
            - Roll 3: Mask dice decisions, enable unfilled categories, mask continue

        Returns:
            np.ndarray of shape (24,) with True for valid actions, False for invalid
        """
        # Initialize all masks to False
        mask = np.zeros(24, dtype=np.bool_)

        if self.roll_counter < 2:  # Rolls 1-2: can reroll or score early
            # Enable all dice decisions (indices 0-9)
            mask[0:10] = True

            # Enable unfilled scoring categories (indices 10-22)
            for i, category_action in enumerate(range(32, 45)):
                if self.scorecard[category_action] == -1:  # Empty
                    mask[10 + i] = True

            # Enable continue action (index 23)
            mask[23] = True

        else:  # Roll 3: must score
            # All dice decisions masked (indices 0-9)
            # Continue action masked (index 23)

            # Enable unfilled scoring categories (indices 10-22)
            for i, category_action in enumerate(range(32, 45)):
                if self.scorecard[category_action] == -1:  # Empty
                    mask[10 + i] = True

        return mask

    def render(self):
        """Render the current state (optional)."""
        if self.render_mode == "human":
            from src.yahtzee_engine import format_dice, format_scorecard

            print(f"\nRoll {self.roll_counter + 1}/3")
            print(f"Dice: {format_dice(self.dice.tolist())}")
            print(format_scorecard(self.scorecard))
