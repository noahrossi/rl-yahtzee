# Yahtzee RL with PPO

A Reinforcement Learning agent trained to play Yahtzee using Proximal Policy Optimization (PPO) from Stable Baselines3.

## Overview

This project implements a Gymnasium environment for Yahtzee and trains an RL agent to maximize the total score. The agent uses MaskablePPO with action masking to learn valid moves efficiently.

### Key Features

- **Gymnasium Environment**: Custom `YahtzeeEnv` with MultiDiscrete action space (5 dice decisions + 14 category/continue options)
- **Early Scoring**: Agent can choose to score at any roll, not just Roll 3
- **MaskablePPO Training**: Uses SB3-Contrib with action masking and WandB integration for experiment tracking
- **Interactive Visualizer**: Streamlit web app to inspect model behavior, action probabilities, and value estimates
- **Comprehensive Testing**: Unit tests for game engine and environment
- **Rich Visualization**: Beautiful terminal output for game evaluation using Rich library

## Installation

This project uses `uv` for dependency management:

```bash
# Install dependencies
uv pip install -e .

# Or with pip
pip install -e .
```

## Project Structure

```
rl-yahtzee/
├── src/
│   ├── yahtzee_engine.py    # Game logic and scoring
│   └── yahtzee_env.py        # Gymnasium environment
├── tests/
│   ├── test_yahtzee_engine.py
│   └── test_yahtzee_env.py
├── train.py                  # Training script
├── eval.py                   # Evaluation script
├── visualizer.py             # Streamlit web app for model inspection
├── tune.py                   # Optuna hyperparameter tuning
└── pyproject.toml
```

## Usage

### Running Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_yahtzee_engine.py
```

### Training

Train a PPO agent on Yahtzee:

```bash
# Basic training (1M timesteps)
python train.py

# Custom training parameters
python train.py --timesteps 2000000 --lr 3e-4 --ent-coef 0.01 --n-envs 8

# All available options
python train.py --help
```

Training parameters:
- `--timesteps`: Total timesteps to train (default: 1,000,000)
- `--lr`: Learning rate (default: 3e-4)
- `--batch-size`: Batch size (default: 64)
- `--gamma`: Discount factor (default: 1.0)
- `--ent-coef`: Entropy coefficient for exploration (default: 0.01)
- `--n-steps`: Steps per update (default: 2048)
- `--n-envs`: Number of parallel environments (default: 4)
- `--seed`: Random seed (default: 42)
- `--project`: WandB project name (default: yahtzee-rl)
- `--save-path`: Model save directory (default: models/ppo_yahtzee)

### Evaluation

Evaluate a trained model:

```bash
# Play 10 games with detailed output
python eval.py models/ppo_yahtzee/final_model

# Play 100 games (summary only)
python eval.py models/ppo_yahtzee/final_model --n-games 100 --quiet

# All available options
python eval.py --help
```

### Interactive Visualizer

Launch the Streamlit web app to inspect model behavior in real-time:

```bash
streamlit run visualizer.py
```

The visualizer provides:

**Manual Mode** - Construct custom game states:
- Set dice values (5 dice, 1-6)
- Configure scorecard (13 categories, empty or scored)
- Select roll counter (Roll 1/2/3)
- Set turns completed (0-13)
- View the raw 48-dimensional observation vector

**Simulation Mode** - Watch the model play:
- Start new games and step through them
- See model's action choices in real-time
- View complete game history
- Track total score and completion

**Model Inspection**:
- **Action Probabilities**: Interactive bar chart showing top 10 actions with percentages
- **Value Estimates**: Expected state value from the value network
- **Recommended Actions**: Highlighted best action based on policy
- **Scorecard Visualization**: Beautiful table with upper/lower sections and bonus tracking
- **Dice Display**: Visual representation using dice emoji (⚀⚁⚂⚃⚄⚅)

The visualizer is perfect for:
- Understanding what the model has learned
- Debugging policy decisions
- Exploring edge cases and specific scenarios
- Analyzing value function predictions

## Environment Details

### Action Space: `MultiDiscrete([2, 2, 2, 2, 2, 14])`

The action space has 6 dimensions:

- **Dimensions 0-4**: Binary keep/reroll decision for each die (sorted by value)
  - 0 = reroll this die
  - 1 = keep this die
  - Example: `[1, 1, 0, 0, 0]` = keep the two smallest dice, reroll the rest

- **Dimension 5**: Category selection (14 options)
  - 0-5: Upper Section (Aces, Twos, Threes, Fours, Fives, Sixes)
  - 6: Three of a Kind
  - 7: Four of a Kind
  - 8: Full House
  - 9: Small Straight
  - 10: Large Straight
  - 11: Yahtzee
  - 12: Chance
  - 13: Continue Rolling (only valid on Rolls 1-2)

### Observation Space: `Box(48,)`

All values are normalized to [-1, 1] or [0, 1] ranges:

- **Indices 0-29**: Dice (5 x 6 one-hot vectors, sorted smallest to largest)
  - Each die gets a 6-dimensional one-hot encoding for values 1-6
  - Dice are sorted before encoding for permutation invariance
- **Indices 30-42**: Scorecard (13 categories, range [-1, 1])
  - -1 for empty categories, score/50 for filled categories
- **Indices 43-45**: Roll counter (3D one-hot, range [0, 1])
  - One-hot encoding for Roll 1/2/3
- **Index 46**: Bonus progress (range [-0.33, 1])
  - (63 - upper_sum) / 63
  - 1.0 = no progress, 0.0 = just reached, negative = exceeded
- **Index 47**: Turn progress (range [0, 1])
  - turns_completed / 13
  - 0.0 = start of game, 1.0 = last turn

### Rewards

- **Scoring**: Points earned for the category scored
- **Upper Section Bonus**: +35 when upper section sum ≥ 63
- **Normalization**: Rewards are normalized during training with `VecNormalize`

### Action Masking

The environment uses action masking to prevent invalid moves:

**Rolls 1-2:**
- Dice decisions (dimensions 0-4): All enabled
- Scoring categories (0-12): Unfilled categories enabled
- Continue action (13): Enabled

**Roll 3:**
- Dice decisions (dimensions 0-4): All masked (ignored)
- Scoring categories (0-12): Unfilled categories enabled
- Continue action (13): Masked (must score)

MaskablePPO uses these masks to only consider valid actions.

## Metrics Tracked

The training script tracks the following metrics in WandB:

### Standard RL Metrics
- `train/entropy_loss`
- `train/value_loss`
- `rollout/ep_rew_mean`

### Custom Yahtzee Metrics
- `game/final_score_mean`: Average Yahtzee score
- `game/final_score_max`: Best score achieved
- `game/turns_completed_mean`: Average turns before termination
- `game/upper_section_bonus_rate`: % of games earning the +35 bonus
- `game/invalid_move_rate`: % of games ending in invalid moves

## Implementation Notes

### Design Decisions

1. **Action Masking**: Uses MaskablePPO to efficiently learn by only considering valid actions
2. **Sorted Dice**: Dice are sorted and one-hot encoded for permutation invariance
3. **Gamma = 1.0**: Yahtzee is a finite-horizon game, so we use no discounting
4. **Reward Normalization**: VecNormalize is used to stabilize training
5. **High Entropy Coefficient**: Set to 0.01 to encourage exploration of the large action space
6. **Custom Feature Extractor**: YahtzeeFeatureExtractor processes the 48-dim observation

### Limitations

- **Yahtzee Bonuses**: The extra 100 points for subsequent Yahtzees after the first are not implemented
- **Joker Rules**: Not implemented in this version

## Example Game Output

```
Turn 1/13, Roll 1/3
Dice: [5, 3, 2, 5, 4]
Kept [5, 5], Re-rolled [3, 2, 4]

Turn 1/13, Roll 2/3
Dice: [5, 5, 5, 3, 1]
Kept all dice, then scored in 'Three of a Kind': 19 points  # Early scoring on Roll 2!

Turn 2/13, Roll 1/3
Dice: [6, 6, 6, 6, 6]
Kept all dice, then scored in 'Yahtzee': 50 points  # Yahtzee on Roll 1!

...

TOTAL SCORE: 275
```

## License

MIT

## Contributing

Contributions are welcome! Please ensure all tests pass before submitting a PR:

```bash
pytest -v
```
