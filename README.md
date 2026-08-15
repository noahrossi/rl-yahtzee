# Yahtzee RL with PPO

A Reinforcement Learning agent trained to play Yahtzee using Proximal Policy Optimization (PPO) from Stable Baselines3.

## Overview

This project implements a Gymnasium environment for Yahtzee and trains an RL agent to maximize the total score. The agent uses MaskablePPO with action masking to learn valid moves efficiently.

### Key Features

- **Gymnasium Environment**: Custom `YahtzeeEnv` with MultiDiscrete action space (32 keep-mask patterns + 13 category options)
- **Dual-Head Policy**: Separate action heads for dice decisions (Rolls 1-2) and category selection (Roll 3) for clean gradient flow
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
│   └── rl_yahtzee/               # Main package
│       ├── constants.py          # Centralized constants (dimensions, indices)
│       ├── yahtzee_engine.py     # Game logic and scoring
│       ├── yahtzee_env.py        # Gymnasium environment
│       ├── feature_extractor.py  # Custom feature extractor for policy network
│       ├── dual_head_policy.py   # Custom MaskableActorCriticPolicy with separate action heads
│       ├── callbacks.py          # Training callbacks (metrics, profiling, pruning)
│       ├── train.py              # Training script (train)
│       ├── eval.py               # Evaluation script (eval)
│       ├── tune.py               # Optuna hyperparameter tuning (tune)
│       └── visualizer.py         # Streamlit web app (viz)
├── tests/
│   ├── test_yahtzee_engine.py
│   ├── test_yahtzee_env.py
│   ├── test_sb3_integration.py   # SB3 compatibility tests
│   └── test_env_sanity.py        # Environment sanity checks
└── pyproject.toml
```

## Usage

### Running Tests

```bash
# Run all tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/test_yahtzee_engine.py
```

### Linting and Formatting

```bash
# Lint
uv run ruff check .

# Auto-fix what can be fixed
uv run ruff check --fix .

# Format
uv run ruff format .
```

CI runs the linter, the formatter check, and the test suite on Python 3.10 and
3.12 for every push to `main` and every pull request.

### Training

Train a PPO agent on Yahtzee:

```bash
# Basic training (1M timesteps)
uv run train

# Custom training parameters
uv run train --timesteps 2000000 --lr 3e-4 --ent-coef 0.01 --n-envs 8

# All available options
uv run train --help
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
uv run eval models/ppo_yahtzee/final_model

# Play 100 games (summary only)
uv run eval models/ppo_yahtzee/final_model --n-games 100 --quiet

# All available options
uv run eval --help
```

### Interactive Visualizer

Launch the Streamlit web app to inspect model behavior in real-time:

```bash
uv run viz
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
- **Dice Probabilities** (Rolls 1-2): Stacked bar chart showing keep/reroll probabilities for each die
- **Category Probabilities** (Roll 3): Bar chart showing scoring category selection probabilities
- **Value Estimates**: Expected state value from the value network
- **Recommended Actions**: Highlighted best action based on policy
- **Scorecard Visualization**: Table with upper/lower sections and bonus tracking
- **Dice Display**: Visual representation using dice emoji (⚀⚁⚂⚃⚄⚅)

The visualizer is perfect for:
- Understanding what the model has learned
- Debugging policy decisions
- Exploring edge cases and specific scenarios
- Analyzing value function predictions

### Hyperparameter Tuning

Run Optuna hyperparameter optimization:

```bash
# Run 50 trials
uv run tune

# Custom tuning parameters
uv run tune --n-trials 100 --timesteps-per-trial 500000

# All available options
uv run tune --help
```

## Environment Details

### Action Space: `MultiDiscrete([32, 13])`

The action space has 2 dimensions with **dual-head phase-based behavior**:

- **Dimension 0**: Keep-mask pattern (32 options = 2⁵ keep/reroll combinations)
  - A single categorical over all keep patterns of the sorted dice, rather than 5
    independent keep/reroll Bernoullis. This lets the policy commit to a coherent
    keep pattern (e.g. "keep the pair *or* the straight draw") instead of being
    forced into product distributions that smear probability over incoherent blends.
  - Bit `i` selects whether to keep the `i`-th sorted die (1 = keep, 0 = reroll)
  - Example: pattern `0b00011` = keep the two smallest dice, reroll the rest
  - **Only active on Rolls 1-2** (masked on Roll 3)

- **Dimension 1**: Category selection (13 options)
  - 0-5: Upper Section (Aces, Twos, Threes, Fours, Fives, Sixes)
  - 6: Three of a Kind
  - 7: Four of a Kind
  - 8: Full House
  - 9: Small Straight
  - 10: Large Straight
  - 11: Yahtzee
  - 12: Chance
  - **Only active on Roll 3** (masked on Rolls 1-2)

### Observation Space: `Box(48,)`

All values are normalized to [0, 1] ranges:

- **Indices 0-29**: Dice (5 x 6 one-hot vectors, sorted smallest to largest)
  - Each die gets a 6-dimensional one-hot encoding for values 1-6
  - Dice are sorted before encoding for permutation invariance
- **Indices 30-42**: Scorecard availability mask (13 categories)
  - 1.0 = category available (empty), 0.0 = category filled
- **Indices 43-45**: Roll counter (3D one-hot)
  - One-hot encoding for Roll 1/2/3
- **Index 46**: Bonus progress (range [0, 1+])
  - upper_sum / 63
  - 0.0 = no progress, 1.0 = reached bonus threshold
- **Index 47**: Turn progress (range [0, 1])
  - turns_completed / 13
  - 0.0 = start of game, 1.0 = game complete

### Rewards

- **Scoring**: Points earned for the category scored
- **Upper Section Bonus**: +35 when upper section sum ≥ 63
- **Normalization**: The environment divides each reward by 50 (the maximum single-category score) before returning it, keeping rewards in roughly [0, 1.7]. No `VecNormalize` wrapper is used.

### Action Masking

The environment uses **phase-based action masking** with the dual-head architecture:

**Rolls 1-2 (Dice Phase):**
- Keep patterns (indices 0-31): All enabled (every keep pattern is legal)
- Scoring categories (indices 32-44): **All masked**

**Roll 3 (Scoring Phase):**
- Keep patterns (indices 0-31): **All masked**
- Scoring categories (indices 32-44): Unfilled categories enabled

Because sb3-contrib's `MaskableCategorical` gives a fully-masked row zero log_prob and zero entropy, the inactive head contributes nothing to the loss and receives no gradient on that sample. The stock `MaskableMultiCategoricalDistribution` therefore already provides the clean gradient separation the dual-head design needs, and no custom distribution is required.

## Metrics Tracked

The training script tracks the following metrics in WandB:

### Standard RL Metrics
- `train/entropy_loss`
- `train/value_loss`
- `rollout/ep_rew_mean`

### Custom Yahtzee Metrics

Game outcomes, logged every 100 episodes by `YahtzeeMetricsCallback`:
- `game/final_score_mean` / `game/final_score_std` / `game/final_score_max`: Score over the last 100 episodes
- `game/upper_section_bonus_rate`: Fraction of games earning the +35 bonus
- `game/avg_roll_when_scoring`: Average roll number a category is scored on. Constant at 3 under the current action space, which only permits scoring on Roll 3; retained from when early scoring was possible.

Rollout composition, logged by `RolloutYahtzeeCounter`:
- `rollout/yahtzee_count` / `rollout/yahtzee_rate`: Yahtzee states seen per rollout buffer

Policy probes, logged by `ScenarioEvalCallback`:
- `scenario/yahtzee_dice_score_yahtzee_prob`: P(score Yahtzee | dice = [1,1,1,1,1], empty scorecard)

Throughput, logged by `ProfilingCallback`:
- `perf/rollout_time_ms` / `perf/train_time_ms` / `perf/overhead_time_ms` / `perf/total_time_ms`
- `perf/rollout_pct` / `perf/train_pct` / `perf/overhead_pct`
- `perf/steps_per_sec`

## Results

After hyperparameter tuning with Optuna and ~2M training steps, the agent achieves an average score of **~210 points** per game.

### Best Hyperparameters

| Parameter | Value |
|-----------|-------|
| n_steps | 512 |
| batch_size | 32 |
| learning_rate | 6.65e-5 |
| ent_coef | 0.039 |
| gae_lambda | 0.355 |
| features_dim | 128 |
| net_arch_layers | 3 |
| net_arch_dim | 256 |
| vf_coef | 0.254 |

To train with these parameters:

```bash
uv run train --timesteps 2000000 \
  --n-steps 512 \
  --batch-size 32 \
  --lr 6.65e-5 \
  --ent-coef 0.039 \
  --gae-lambda 0.355 \
  --features-dim 128 \
  --net-arch-layers 3 \
  --net-arch-dim 256 \
  --vf-coef 0.254
```

## Implementation Notes

### Design Decisions

1. **Dual-Head Policy**: Separate neural network heads for dice decisions and category selection, with phase-based masking to ensure clean gradient flow
2. **Action Masking**: Uses MaskablePPO to efficiently learn by only considering valid actions
3. **Sorted Dice**: Dice are sorted and one-hot encoded for permutation invariance
4. **Gamma = 1.0**: Yahtzee is a finite-horizon game, so we use no discounting
5. **Reward Normalization**: Rewards are scaled by 1/50 inside the environment to keep the value function's targets small
6. **High Entropy Coefficient**: Set to 0.01 to encourage exploration of the large action space
7. **Custom Feature Extractor**: YahtzeeFeatureExtractor processes the 48-dim observation

### Limitations

- **Yahtzee Bonuses**: The extra 100 points for subsequent Yahtzees after the first are not implemented

## Example Game Output

```
Turn 1/13, Roll 1/3
Dice: [2, 3, 4, 5, 5]
Kept [5, 5], Re-rolled [2, 3, 4]

Turn 1/13, Roll 2/3
Dice: [1, 3, 5, 5, 5]
Kept [5, 5, 5], Re-rolled [1, 3]

Turn 1/13, Roll 3/3
Dice: [2, 5, 5, 5, 5]
Scored in 'Fives': 20 points

Turn 2/13, Roll 1/3
Dice: [1, 2, 3, 4, 6]
Kept [1, 2, 3, 4], Re-rolled [6]

...

TOTAL SCORE: 245
```

## License

MIT

## Contributing

Contributions are welcome! Please ensure all tests pass before submitting a PR:

```bash
uv run pytest -v
```
