# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run all tests
uv run pytest

# Run a single test file
uv run pytest tests/test_yahtzee_env.py -v

# Run a specific test
uv run pytest tests/test_yahtzee_env.py::TestEarlyScoring::test_early_scoring_roll1 -v

# Train a model
uv run python train.py --timesteps 1000000 --n-envs 8

# Evaluate a trained model
uv run python eval.py models/ppo_yahtzee/final_model --n-games 10

# Launch visualizer
uv run streamlit run visualizer.py
```

## Architecture

### Core Components

**`src/yahtzee_env.py`** - Gymnasium environment with:
- Action space: `MultiDiscrete([2, 2, 2, 2, 2, 14])` - 5 dice decisions + 14 category options (including "continue rolling")
- Observation space: 48-dim normalized vector (dice one-hot, scorecard, roll counter, bonus progress)
- `action_masks()` returns shape (24,) boolean array for MaskablePPO
- Early scoring: Agent can score on any roll (category 0-12) or continue rolling (category 13)

**`src/yahtzee_engine.py`** - Game logic:
- Scoring functions for all 13 categories
- Category action indices: 32-44 (internal), 0-12 (agent-facing)
- `format_multidiscrete_action()` for human-readable action descriptions

**`train.py`** - Training with MaskablePPO:
- Uses `YahtzeeFeatureExtractor` (custom feature extractor)
- `YahtzeeMetricsCallback` tracks game-specific metrics
- WandB integration for experiment tracking

**`visualizer.py`** - Streamlit app:
- Manual mode: construct custom game states
- Simulation mode: watch model play
- Requires model with matching action space `[2,2,2,2,2,14]`

### Key Design Patterns

1. **Sorted dice**: Dice are always sorted before encoding/action mapping for permutation invariance
2. **Action masking**: Environment provides masks via `action_masks()`, MaskablePPO uses them
3. **Category indexing**: Agent uses 0-12, engine uses 32-44 (conversion: `category_action = 32 + category_choice`)
