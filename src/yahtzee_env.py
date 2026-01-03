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

    Action Space: Discrete(45)
        - 0-31: Keep/re-roll actions (power set of 5 dice)
        - 32-44: Score in category (13 categories)

    Observation Space: Box(24,) - all dimensions normalized to [-1, 1] or [0, 1]
        - 0-5: Dice counts normalized by /5 (range [0, 1])
        - 6-18: Scorecard normalized by /50 (-1 for empty, [0, 1] for filled)
        - 19-21: Roll counter (3-dimensional one-hot, range [0, 1])
        - 22: Bonus progress = (63 - upper_sum) / 63 (range [-0.33, 1])
        - 23: Turn progress = turns_completed / 13 (range [0, 1])
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode: Optional[str] = None, invalid_move_penalty: float = 0.0):
        super().__init__()

        # Action space: 0-31 (keep/re-roll), 32-44 (score)
        self.action_space = spaces.Discrete(45)

        # Observation space: 24 dimensions, normalized to [-1, 1] or [0, 1]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(24,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.invalid_move_penalty = invalid_move_penalty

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
        self.dice = self.np_random.integers(1, 7, size=5, dtype=np.int32)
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
        Construct the 24-dimensional normalized observation.

        Layout:
            - 0-5: Dice counts normalized by /5 (range [0, 1])
            - 6-18: Scorecard normalized by /50 (-1 for empty, [0, 1] for filled)
            - 19-21: Roll counter (3D one-hot, range [0, 1])
            - 22: Bonus progress = (63 - upper_sum) / 63 (range [-0.33, 1])
            - 23: Turn progress = turns_completed / 13 (range [0, 1])
        """
        obs = np.zeros(24, dtype=np.float32)

        # Dice: count-based encoding, normalized to [0, 1]
        # Each index represents count of that face value (1-6), divided by 5
        for die_value in self.dice:
            obs[die_value - 1] += 0.2  # 1/5 = 0.2

        # Scorecard: 13 values (indices 6-18), normalized to [-1, 1]
        # -1 for empty, score/50 for filled categories
        for i, category_action in enumerate(range(32, 45)):
            score = self.scorecard[category_action]
            if score == -1:
                obs[6 + i] = -1.0  # Empty category
            else:
                obs[6 + i] = score / 50.0  # Normalize by max score (Yahtzee = 50)

        # Roll counter: one-hot (indices 19-21)
        obs[19 + self.roll_counter] = 1.0

        # Bonus progress: (63 - upper_sum) / 63
        # 1.0 = no progress, 0.0 = just reached bonus, negative = exceeded threshold
        upper_sum = calculate_upper_section_total(self.scorecard)
        obs[22] = (63.0 - upper_sum) / 63.0

        # Turn progress: turns_completed / 13
        # 0.0 = start of game, 1.0 = last turn (13/13)
        obs[23] = self.turns_completed / 13.0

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

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            action: Integer from 0-44

        Returns:
            observation, reward, terminated, truncated, info
        """
        terminated = False
        truncated = False
        reward = 0.0
        info = {}

        # Check for invalid actions
        if action < 0 or action >= 45:
            # Invalid action number
            reward = self.invalid_move_penalty
            terminated = True
            info = self._get_info()
            info["invalid_action"] = "action_out_of_range"
            return self._get_observation(), reward, terminated, truncated, info

        # Handle re-roll actions (0-31)
        if action <= 31:
            # Check if we can still re-roll
            if self.roll_counter >= 2:  # Already at Roll 3
                reward = self.invalid_move_penalty
                terminated = True
                info = self._get_info()
                info["invalid_action"] = "reroll_after_roll_3"
                self.invalid_move_count += 1
                return self._get_observation(), reward, terminated, truncated, info

            # Valid re-roll: decode based on sorted dice positions
            kept = decode_keep_action_sorted(action, self.dice.tolist())
            for i in range(5):
                if not kept[i]:  # Re-roll this die
                    self.dice[i] = self.np_random.integers(1, 7)

            # Increment roll counter
            self.roll_counter += 1

            # No reward for re-rolling
            reward = 0.0

        # Handle scoring actions (32-44)
        else:
            # Check if category is already filled
            if self.scorecard[action] != -1:
                reward = self.invalid_move_penalty
                terminated = True
                info = self._get_info()
                info["invalid_action"] = "category_already_filled"
                self.invalid_move_count += 1
                return self._get_observation(), reward, terminated, truncated, info

            # Valid scoring action
            # Capture roll number before reset (1-indexed for humans)
            scoring_roll = self.roll_counter + 1

            score = calculate_score(self.dice.tolist(), action)
            self.scorecard[action] = score
            reward = float(score)

            # Check for upper section bonus
            # Only add bonus once when threshold is reached
            if not self.upper_bonus_earned:
                if check_upper_section_bonus(self.scorecard):
                    reward += UPPER_SECTION_BONUS
                    self.upper_bonus_earned = True

            # Update total score
            self.total_score += int(reward)

            # Increment turns completed
            self.turns_completed += 1

            # Check if game is over
            if self._is_game_over():
                terminated = True
            else:
                # Start next turn: roll new dice, reset counter
                self.dice = self.np_random.integers(1, 7, size=5, dtype=np.int32)
                self.roll_counter = 0

            info = self._get_info()
            info["scoring_roll"] = scoring_roll
            observation = self._get_observation()

            return observation, reward, terminated, truncated, info

        info = self._get_info()
        observation = self._get_observation()

        return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """
        Return valid action mask for the current game state.

        Returns:
            np.ndarray of shape (45,) with True for valid actions, False for invalid
        """
        masks = np.ones(45, dtype=np.bool_)

        # Re-roll actions (0-31) are invalid if already on Roll 3
        if self.roll_counter >= 2:
            masks[0:32] = False

        # Scoring actions (32-44) are invalid if category already filled
        for action in range(32, 45):
            if self.scorecard[action] != -1:
                masks[action] = False

        return masks

    def render(self):
        """Render the current state (optional)."""
        if self.render_mode == "human":
            from src.yahtzee_engine import format_dice, format_scorecard

            print(f"\nRoll {self.roll_counter + 1}/3")
            print(f"Dice: {format_dice(self.dice.tolist())}")
            print(format_scorecard(self.scorecard))
