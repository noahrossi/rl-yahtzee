# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run all tests
uv run pytest

# Lint and format (CI enforces both)
uv run ruff check .
uv run ruff format --check .

# Run a single test file
uv run pytest tests/test_yahtzee_env.py -v

# Run a specific test
uv run pytest tests/test_yahtzee_env.py::TestDualHeadBehavior::test_roll1_only_dice_decisions -v

# Train a model
uv run train --timesteps 1000000 --n-envs 8

# Evaluate a trained model
uv run eval models/ppo_yahtzee/final_model --n-games 10

# Hyperparameter tuning
uv run tune --n-trials 50

# Launch visualizer
uv run viz
```

## Architecture

### Core Components

**`src/rl_yahtzee/yahtzee_env.py`** - Gymnasium environment with:
- Action space: `MultiDiscrete([32, 13])` - 32 keep-mask patterns + 13 category options
- Observation space: 48-dim normalized vector (dice one-hot, scorecard availability mask, roll counter, bonus progress)
- `action_masks()` returns shape (45,) boolean array for MaskablePPO
- Dual-head behavior: Rolls 1-2 use only the keep-mask, Roll 3 uses only category selection

**`src/rl_yahtzee/dual_head_policy.py`** - Custom MaskableActorCriticPolicy with:
- Separate dice head (32 outputs: one categorical over all 2^5 keep patterns) and category head (13 outputs)
- Uses `DualHeadMultiCategoricalDistribution` to exclude masked dimensions from loss

**`src/rl_yahtzee/dual_head_distribution.py`** - Custom distribution that:
- Tracks which action dimensions are active based on masking
- Excludes fully-masked dimensions from log_prob and entropy calculations
- Ensures gradients only flow through the active head

**`src/rl_yahtzee/yahtzee_engine.py`** - Game logic:
- Scoring functions for all 13 categories
- Category action indices: 32-44 (internal), 0-12 (agent-facing)
- `format_multidiscrete_action()` for human-readable action descriptions

**`src/rl_yahtzee/train.py`** - Training with MaskablePPO (entrypoint: `train`):
- Uses `DualHeadMaskablePolicy` (custom dual-head policy)
- Uses `YahtzeeFeatureExtractor` (custom feature extractor)
- `YahtzeeMetricsCallback` tracks game-specific metrics
- WandB integration for experiment tracking

**`src/rl_yahtzee/eval.py`** - Evaluation script (entrypoint: `eval`):
- Load and evaluate trained models
- Rich terminal output for game visualization

**`src/rl_yahtzee/tune.py`** - Hyperparameter tuning (entrypoint: `tune`):
- Optuna-based hyperparameter optimization
- WandB integration for tracking trials

**`src/rl_yahtzee/visualizer.py`** - Streamlit app (entrypoint: `viz`):
- Manual mode: construct custom game states
- Simulation mode: watch model play
- Requires model with matching action space `[32, 13]`

### Key Design Patterns

1. **Dual-head policy**: Separate action heads for dice (Rolls 1-2) and categories (Roll 3) with phase-based masking
2. **Sorted dice**: Dice are always sorted before encoding/action mapping for permutation invariance
3. **Action masking**: Environment provides masks via `action_masks()`, MaskablePPO uses them
4. **Category indexing**: Agent uses 0-12, engine uses 32-44 (conversion: `category_action = 32 + category_choice`)

### Package Structure

All source code lives in `src/rl_yahtzee/`. Import using:
```python
from rl_yahtzee.yahtzee_env import YahtzeeEnv
from rl_yahtzee.yahtzee_engine import calculate_score
```
