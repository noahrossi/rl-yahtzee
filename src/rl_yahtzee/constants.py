"""
Constants for the Yahtzee RL environment.

Centralizes magic numbers used throughout the codebase.
"""

# Game parameters
NUM_DICE = 5
DICE_FACES = 6
NUM_CATEGORIES = 13
NUM_TURNS = 13
MAX_ROLLS_PER_TURN = 3

# Category indexing
# Categories are indexed 32-44 in the engine (legacy from Discrete(45) action space)
CATEGORY_ACTION_START = 32
CATEGORY_ACTION_END = 45  # exclusive

# Upper section bonus
UPPER_SECTION_BONUS_THRESHOLD = 63
UPPER_SECTION_BONUS_POINTS = 35

# Action space: MultiDiscrete([32, 13])
# - 1 keep-mask head: a single categorical over all 2^5 keep/reroll patterns of the
#   sorted dice (lets the policy commit to a coherent keep pattern instead of 5
#   independent Bernoullis that can only express product distributions)
# - 13 category choices
NUM_KEEP_PATTERNS = 2**NUM_DICE  # 32
ACTION_SPACE_NVEC = [NUM_KEEP_PATTERNS, NUM_CATEGORIES]
DICE_ACTION_DIM = NUM_KEEP_PATTERNS  # 32 (single categorical keep-mask head)
ACTION_MASK_SIZE = sum(ACTION_SPACE_NVEC)  # 45

# Observation space dimensions
# Layout: 30 (dice one-hot) + 13 (scorecard) + 3 (roll counter) + 1 (bonus) + 1 (turn progress)
OBS_DICE_DIM = NUM_DICE * DICE_FACES  # 30
OBS_SCORECARD_DIM = NUM_CATEGORIES  # 13
OBS_ROLL_COUNTER_DIM = MAX_ROLLS_PER_TURN  # 3
OBS_BONUS_PROGRESS_DIM = 1
OBS_TURN_PROGRESS_DIM = 1
OBSERVATION_DIM = (
    OBS_DICE_DIM
    + OBS_SCORECARD_DIM
    + OBS_ROLL_COUNTER_DIM
    + OBS_BONUS_PROGRESS_DIM
    + OBS_TURN_PROGRESS_DIM
)  # 48

# Observation indices
OBS_DICE_START = 0
OBS_DICE_END = OBS_DICE_DIM  # 30
OBS_SCORECARD_START = OBS_DICE_END  # 30
OBS_SCORECARD_END = OBS_SCORECARD_START + OBS_SCORECARD_DIM  # 43
OBS_ROLL_COUNTER_START = OBS_SCORECARD_END  # 43
OBS_ROLL_COUNTER_END = OBS_ROLL_COUNTER_START + OBS_ROLL_COUNTER_DIM  # 46
OBS_BONUS_PROGRESS_IDX = OBS_ROLL_COUNTER_END  # 46
OBS_TURN_PROGRESS_IDX = OBS_BONUS_PROGRESS_IDX + 1  # 47

# Action mask indices
MASK_DICE_START = 0
MASK_DICE_END = DICE_ACTION_DIM  # 32
MASK_CATEGORY_START = MASK_DICE_END  # 32
MASK_CATEGORY_END = MASK_CATEGORY_START + NUM_CATEGORIES  # 45

# Scoring maximums (for normalization)
MAX_YAHTZEE_SCORE = 50
