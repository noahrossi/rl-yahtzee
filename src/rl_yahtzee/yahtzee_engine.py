"""
Yahtzee game engine with pure Python logic for scoring and state management.
"""

from typing import List, Dict
from collections import Counter


# Category indices (for actions 32-44)
CATEGORIES = {
    32: "Aces",
    33: "Twos",
    34: "Threes",
    35: "Fours",
    36: "Fives",
    37: "Sixes",
    38: "Three of a Kind",
    39: "Four of a Kind",
    40: "Full House",
    41: "Small Straight",
    42: "Large Straight",
    43: "Yahtzee",
    44: "Chance",
}

UPPER_SECTION_INDICES = list(range(32, 38))  # 32-37
UPPER_SECTION_BONUS_THRESHOLD = 63
UPPER_SECTION_BONUS = 35


def score_upper_section(dice: List[int], number: int) -> int:
    """Score for upper section (Aces through Sixes)."""
    return sum(d for d in dice if d == number)


def score_three_of_a_kind(dice: List[int]) -> int:
    """Score three of a kind: sum of all dice if at least 3 match."""
    counts = Counter(dice)
    if any(count >= 3 for count in counts.values()):
        return sum(dice)
    return 0


def score_four_of_a_kind(dice: List[int]) -> int:
    """Score four of a kind: sum of all dice if at least 4 match."""
    counts = Counter(dice)
    if any(count >= 4 for count in counts.values()):
        return sum(dice)
    return 0


def score_full_house(dice: List[int]) -> int:
    """Score full house: 25 points if 3 of one number and 2 of another."""
    counts = Counter(dice)
    counts_sorted = sorted(counts.values())
    if counts_sorted == [2, 3]:
        return 25
    return 0


def score_small_straight(dice: List[int]) -> int:
    """Score small straight: 30 points if there's a sequence of 4."""
    unique_dice = set(dice)
    # Check for sequences: 1-2-3-4, 2-3-4-5, 3-4-5-6
    straights = [
        {1, 2, 3, 4},
        {2, 3, 4, 5},
        {3, 4, 5, 6},
    ]
    if any(straight.issubset(unique_dice) for straight in straights):
        return 30
    return 0


def score_large_straight(dice: List[int]) -> int:
    """Score large straight: 40 points if there's a sequence of 5."""
    unique_dice = set(dice)
    # Check for sequences: 1-2-3-4-5, 2-3-4-5-6
    straights = [
        {1, 2, 3, 4, 5},
        {2, 3, 4, 5, 6},
    ]
    if any(straight == unique_dice for straight in straights):
        return 40
    return 0


def score_yahtzee(dice: List[int]) -> int:
    """Score yahtzee: 50 points if all 5 dice match."""
    if len(set(dice)) == 1:
        return 50
    return 0


def score_chance(dice: List[int]) -> int:
    """Score chance: sum of all dice."""
    return sum(dice)


def calculate_score(dice: List[int], category_action: int) -> int:
    """
    Calculate the score for a given dice roll and category.

    Args:
        dice: List of 5 dice values (1-6)
        category_action: Action number (32-44) representing the category

    Returns:
        Score for that category
    """
    if category_action == 32:  # Aces
        return score_upper_section(dice, 1)
    elif category_action == 33:  # Twos
        return score_upper_section(dice, 2)
    elif category_action == 34:  # Threes
        return score_upper_section(dice, 3)
    elif category_action == 35:  # Fours
        return score_upper_section(dice, 4)
    elif category_action == 36:  # Fives
        return score_upper_section(dice, 5)
    elif category_action == 37:  # Sixes
        return score_upper_section(dice, 6)
    elif category_action == 38:  # Three of a Kind
        return score_three_of_a_kind(dice)
    elif category_action == 39:  # Four of a Kind
        return score_four_of_a_kind(dice)
    elif category_action == 40:  # Full House
        return score_full_house(dice)
    elif category_action == 41:  # Small Straight
        return score_small_straight(dice)
    elif category_action == 42:  # Large Straight
        return score_large_straight(dice)
    elif category_action == 43:  # Yahtzee
        return score_yahtzee(dice)
    elif category_action == 44:  # Chance
        return score_chance(dice)
    else:
        raise ValueError(f"Invalid category action: {category_action}")


def decode_keep_action(action: int) -> List[bool]:
    """
    Decode a keep/re-roll action (0-31) into a list of 5 booleans.

    DEPRECATED: This is the old position-based decoder.
    Use decode_keep_action_sorted() instead for sorted-dice based actions.

    Args:
        action: Integer from 0-31

    Returns:
        List of 5 booleans where True means keep, False means re-roll
    """
    return [(action >> i) & 1 == 1 for i in range(5)]


def decode_keep_action_sorted(action: int, dice: List[int]) -> List[bool]:
    """
    Decode a keep/re-roll action (0-31) based on SORTED dice positions.

    The action bits refer to positions in the sorted dice array, not the original positions.
    This solves the permutation problem where different orderings of the same dice
    would map to different actions.

    Example:
        dice = [3, 1, 5, 1, 6]
        sorted dice = [1, 1, 3, 5, 6]
        action = 12 (0b01100) means keep sorted indices 2,3 (values 3 and 5)
        This maps to keeping original positions [0, 2]

    Args:
        action: Integer from 0-31 (binary encoding of which sorted positions to keep)
        dice: List of 5 dice values

    Returns:
        List of 5 booleans where True means keep, False means re-roll (in original positions)
    """
    import numpy as np

    # Get indices that would sort the dice
    sorted_indices = np.argsort(dice)

    # Decode which sorted positions to keep
    sorted_keep_mask = [(action >> i) & 1 == 1 for i in range(5)]

    # Map back to original positions
    original_keep_mask = [False] * 5
    for sorted_pos, keep in enumerate(sorted_keep_mask):
        if keep:
            original_pos = sorted_indices[sorted_pos]
            original_keep_mask[original_pos] = True

    return original_keep_mask


def calculate_upper_section_total(scorecard: Dict[int, int]) -> int:
    """Calculate the total score for the upper section."""
    total = 0
    for idx in UPPER_SECTION_INDICES:
        if scorecard[idx] >= 0:  # -1 means empty
            total += scorecard[idx]
    return total


def check_upper_section_bonus(scorecard: Dict[int, int]) -> bool:
    """Check if the upper section bonus has been earned."""
    total = calculate_upper_section_total(scorecard)
    return total >= UPPER_SECTION_BONUS_THRESHOLD


def format_dice(dice: List[int]) -> str:
    """Format dice for display."""
    return str(dice)


def format_scorecard(scorecard: Dict[int, int]) -> str:
    """Format scorecard as a readable table."""
    lines = []
    lines.append("=" * 40)
    lines.append("SCORECARD")
    lines.append("=" * 40)

    # Upper section
    lines.append("UPPER SECTION:")
    for action in UPPER_SECTION_INDICES:
        name = CATEGORIES[action]
        score = scorecard[action]
        status = "---" if score == -1 else str(score)
        lines.append(f"  {name:20s} {status:>5s}")

    # Upper section total and bonus
    upper_total = calculate_upper_section_total(scorecard)
    lines.append(f"  {'Upper Total':20s} {upper_total:>5d}")
    bonus_earned = check_upper_section_bonus(scorecard)
    bonus_display = f"{UPPER_SECTION_BONUS}" if bonus_earned else "0"
    lines.append(f"  {'Bonus (≥63)':20s} {bonus_display:>5s}")
    lines.append("")

    # Lower section
    lines.append("LOWER SECTION:")
    for action in range(38, 45):
        name = CATEGORIES[action]
        score = scorecard[action]
        status = "---" if score == -1 else str(score)
        lines.append(f"  {name:20s} {status:>5s}")

    # Total score
    total_score = sum(s for s in scorecard.values() if s >= 0)
    if bonus_earned:
        total_score += UPPER_SECTION_BONUS
    lines.append("=" * 40)
    lines.append(f"  {'TOTAL SCORE':20s} {total_score:>5d}")
    lines.append("=" * 40)

    return "\n".join(lines)


def format_yahtzee_step(
    roll_num: int,
    dice: List[int],
    action: int,
    scorecard: Dict[int, int],
    kept_dice: List[bool] = None,
) -> str:
    """
    Format a single step for human-readable logging.

    DEPRECATED: This function is for the old Discrete(45) action space.
    Use format_multidiscrete_action() for the new MultiDiscrete action space.

    Args:
        roll_num: Current roll number (1, 2, or 3)
        dice: Current dice values
        action: Action taken
        scorecard: Current scorecard state
        kept_dice: Boolean list of which dice were kept (for re-roll actions)

    Returns:
        Formatted string describing the step
    """
    lines = []
    lines.append(f"\nRoll {roll_num}/3 | Dice: {format_dice(dice)}")

    if action >= 32:  # Scoring action
        category = CATEGORIES[action]
        score = calculate_score(dice, action)
        lines.append(f"Action: Score in '{category}' ({score} points)")
    else:  # Keep/re-roll action
        kept = decode_keep_action(action)
        kept_values = [dice[i] for i in range(5) if kept[i]]
        rerolled_indices = [i for i in range(5) if not kept[i]]
        rerolled_values = [dice[i] for i in rerolled_indices]
        lines.append(f"Action: Kept {kept_values}, Re-rolled {rerolled_values}")

    return "\n".join(lines)


def decode_multidiscrete_action(action, dice: List[int]):
    """
    Decode MultiDiscrete action into keep/reroll decisions and category choice.

    Args:
        action: Array-like of shape (6,) from MultiDiscrete([2,2,2,2,2,13])
        dice: Current dice values (5 integers)

    Returns:
        tuple: (keep_mask, category_action)
            - keep_mask: Boolean list for original die positions (True=keep, False=reroll)
            - category_action: Integer 32-44 for scoring category
    """
    import numpy as np

    dice_decisions = action[0:5]  # Binary: 0=reroll, 1=keep
    category_choice = int(action[5])  # 0-12 = categories

    # Map sorted dice decisions back to original positions
    sorted_indices = np.argsort(dice)
    keep_mask = [False] * 5
    for sorted_pos in range(5):
        if dice_decisions[sorted_pos] == 1:  # Keep this die
            original_pos = sorted_indices[sorted_pos]
            keep_mask[original_pos] = True

    # Map category choice to action index (0→32, 1→33, ..., 12→44)
    category_action = 32 + category_choice

    return keep_mask, category_action


def get_category_name(category_choice: int) -> str:
    """
    Get human-readable name for category choice.

    Args:
        category_choice: Integer 0-12 representing category

    Returns:
        Category name (e.g., "Aces", "Full House", "Chance")
    """
    category_action = 32 + category_choice
    return CATEGORIES[category_action]


def format_multidiscrete_action(action, dice: List[int], roll_counter: int) -> str:
    """
    Format a human-readable description of a MultiDiscrete action.

    Args:
        action: Array-like of shape (6,) from MultiDiscrete([2,2,2,2,2,14])
        dice: Current dice values
        roll_counter: Current roll number (0=Roll 1, 1=Roll 2, 2=Roll 3)

    Returns:
        Human-readable string describing the action
    """
    dice_decisions = action[0:5]
    category_choice = int(action[5])

    sorted_dice = sorted(dice)

    # Format dice decisions for rolls 1-2
    kept_values = [sorted_dice[i] for i in range(5) if dice_decisions[i] == 1]
    reroll_values = [sorted_dice[i] for i in range(5) if dice_decisions[i] == 0]

    if len(reroll_values) == 0:
        dice_str = "Kept all dice"
    elif len(kept_values) == 0:
        dice_str = "Re-rolled all dice"
    else:
        dice_str = f"Kept {kept_values}, Re-rolled {reroll_values}"

    if roll_counter < 2:  # Rolls 1-2: can continue or score early
        if category_choice == 13:
            # Continue rolling
            return dice_str
        else:
            # Early scoring
            category_name = get_category_name(category_choice)
            category_action = 32 + category_choice
            score = calculate_score(dice, category_action)
            return f"{dice_str}, then scored in '{category_name}': {score} points"
    else:  # Roll 3: must score
        category_name = get_category_name(category_choice)
        category_action = 32 + category_choice
        score = calculate_score(dice, category_action)
        return f"Scored in '{category_name}': {score} points"
