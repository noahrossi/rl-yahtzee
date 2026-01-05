"""
Streamlit web app for visualizing and inspecting RL Yahtzee models.

Features:
- Load any model .zip file
- Manual mode: construct custom observation states
- Simulation mode: step through games and watch the model play
- View action probabilities and value estimates
- Interactive scorecard visualization
"""

# Standard library
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Third-party
import streamlit as st
import numpy as np
import torch
import plotly.graph_objects as go
import pandas as pd

# Stable Baselines
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Project imports
from rl_yahtzee.yahtzee_env import YahtzeeEnv
from rl_yahtzee.yahtzee_engine import (
    CATEGORIES,
    calculate_upper_section_total,
    UPPER_SECTION_BONUS,
    decode_keep_action,
    decode_keep_action_sorted,
    calculate_score,
)
from rl_yahtzee.eval import format_action_description


# =============================================================================
# CUSTOM POLICY (needed for model loading)
# =============================================================================

class YahtzeeFeatureExtractor(BaseFeaturesExtractor):
    """
    Custom feature extractor for Yahtzee.
    This must be defined for loading models that were trained with it.
    """
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        n_input = observation_space.shape[0]

        self.shared_net = torch.nn.Sequential(
            torch.nn.Linear(n_input, features_dim),
            torch.nn.ReLU(),
        )

    def forward(self, observations):
        return self.shared_net(observations)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

def initialize_session_state():
    """Initialize all session state variables on first run."""
    defaults = {
        # Model state
        'model_loaded': False,
        'model': None,
        'model_path': None,

        # Mode state
        'mode': 'Manual Mode',

        # Manual mode state
        'manual_dice': [1, 1, 1, 1, 1],
        'manual_scorecard': {i: -1 for i in range(32, 45)},
        'manual_roll_counter': 0,
        'manual_turns_completed': 0,

        # Simulation mode state
        'env': None,
        'sim_obs': None,
        'sim_info': None,
        'sim_done': False,
        'sim_history': [],
        'sim_step_count': 0,

        # Model outputs (shared)
        'action_probs': None,
        'action_masks': None,
        'value_estimate': None,
        'recommended_action': None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# =============================================================================
# MODEL UTILITIES
# =============================================================================

def load_model(model_path: str) -> MaskablePPO:
    """Load model with caching in session state."""
    if st.session_state.get('model_path') == model_path and st.session_state.model is not None:
        # Already loaded
        return st.session_state.model

    with st.spinner('Loading model...'):
        try:
            model = MaskablePPO.load(model_path)

            # Verify action space is compatible
            from gymnasium import spaces

            # Debug: Show what we detected
            action_space_type = type(model.action_space).__name__

            if not isinstance(model.action_space, spaces.MultiDiscrete):
                st.error(
                    f"❌ **Incompatible Model**: This model was trained with action space type '{action_space_type}'. "
                    f"The environment now uses MultiDiscrete([2,2,2,2,2,14]). "
                    f"Please retrain your model with the new action space."
                )
                return None

            if model.action_space.nvec.tolist() != [2, 2, 2, 2, 2, 14]:
                st.error(
                    f"❌ **Incompatible Model**: Expected action space MultiDiscrete([2,2,2,2,2,14]), "
                    f"but got MultiDiscrete({model.action_space.nvec.tolist()})."
                )
                return None

            st.session_state.model = model
            st.session_state.model_path = model_path
            st.session_state.model_loaded = True
            st.success(f'✅ Model loaded: {Path(model_path).name}')
            return model

        except Exception as e:
            st.error(f"❌ **Error loading model**: {str(e)}")
            return None


def get_action_probabilities(
    model: MaskablePPO,
    obs: np.ndarray,
    action_masks: np.ndarray
) -> Tuple[Dict, np.ndarray]:
    """
    Extract action probabilities from policy network for MultiDiscrete action space.

    Args:
        model: Loaded MaskablePPO model
        obs: Observation array (48,)
        action_masks: Boolean mask array (24,) for MultiDiscrete([2,2,2,2,2,14])

    Returns:
        probs_dict: Dictionary with separate probability distributions:
            - 'dice': List of 5 arrays, each shape (2,) for reroll/keep probabilities
            - 'category': Array of shape (14,) for category probabilities (0-12 = score, 13 = continue)
        recommended_action: Numpy array of shape (6,) with recommended action
    """
    # Convert to tensor and add batch dimension
    obs_tensor = torch.as_tensor(obs).unsqueeze(0).float()

    # Convert action masks to tensor
    action_masks_tensor = torch.as_tensor(action_masks).unsqueeze(0)

    # Get distribution from policy
    with torch.no_grad():
        # Access the policy's distribution (must pass action_masks for MaskablePPO)
        distribution = model.policy.get_distribution(
            obs_tensor,
            action_masks=action_masks_tensor
        )

        # For MultiDiscrete, use 'distributions' (plural) attribute
        # For Discrete, use 'distribution' (singular) attribute
        if hasattr(distribution, 'distributions') and distribution.distributions is not None:
            # MultiDiscrete action space - distribution.distributions is a list of Categoricals
            probs_dict = {}
            probs_dict['dice'] = []
            for i in range(5):
                # Each die has 2 options: reroll, keep
                die_probs = distribution.distributions[i].probs.cpu().numpy()[0]
                probs_dict['dice'].append(die_probs)

            # Category has 14 options (0-12 = score in category, 13 = continue rolling)
            probs_dict['category'] = distribution.distributions[5].probs.cpu().numpy()[0]
        else:
            raise ValueError(
                "This model was trained with the old Discrete(45) action space. "
                "The environment now uses MultiDiscrete([2,2,2,2,2,14]). "
                "Please retrain your model with the new action space."
            )

    # Get recommended action (highest probability for each dimension)
    recommended_action = np.zeros(6, dtype=np.int64)
    for i in range(5):
        recommended_action[i] = int(np.argmax(probs_dict['dice'][i]))
    recommended_action[5] = int(np.argmax(probs_dict['category']))

    return probs_dict, recommended_action


def get_value_estimate(
    model: MaskablePPO,
    obs: np.ndarray
) -> float:
    """
    Extract value estimate from value network.

    Args:
        model: Loaded MaskablePPO model
        obs: Observation array (48,)

    Returns:
        value: Estimated state value
    """
    # Convert to tensor and add batch dimension
    obs_tensor = torch.as_tensor(obs).unsqueeze(0).float()

    # Get value estimate from policy
    with torch.no_grad():
        value = model.policy.predict_values(obs_tensor)
        # Handle different possible tensor shapes
        value_np = value.cpu().numpy()
        if value_np.ndim == 0:
            value_scalar = float(value_np)
        else:
            value_scalar = float(value_np.flatten()[0])

    return value_scalar


# =============================================================================
# MANUAL MODE
# =============================================================================

def build_observation_from_widgets(
    dice_values: List[int],
    scorecard: Dict[int, int],
    roll_counter: int,
    turns_completed: int
) -> np.ndarray:
    """
    Construct normalized 48-dim observation from UI widgets.
    Mirrors the logic in YahtzeeEnv._get_observation().
    """
    obs = np.zeros(48, dtype=np.float32)

    # Dice: sorted one-hot encoding (5 dice x 6 values = 30 dimensions)
    sorted_dice = sorted(dice_values)
    for i, die_value in enumerate(sorted_dice):
        obs[i * 6 + (die_value - 1)] = 1.0

    # Scorecard (30-42): -1 for empty, score/50 for filled
    for i, category_action in enumerate(range(32, 45)):
        score = scorecard[category_action]
        obs[30 + i] = -1.0 if score == -1 else score / 50.0

    # Roll counter (43-45): one-hot
    obs[43 + roll_counter] = 1.0

    # Bonus progress (46): (63 - upper_sum) / 63
    upper_sum = calculate_upper_section_total(scorecard)
    obs[46] = (63.0 - upper_sum) / 63.0

    # Turn progress (47): turns_completed / 13
    obs[47] = turns_completed / 13.0

    return obs


def build_action_masks_from_widgets(
    scorecard: Dict[int, int],
    roll_counter: int
) -> np.ndarray:
    """
    Build action mask array for MultiDiscrete space matching YahtzeeEnv.action_masks().

    Shape: (24,) = sum([2,2,2,2,2,14])
    Layout:
        - Indices 0-9: Dice decisions (2 options per die × 5 dice)
        - Indices 10-22: Category selection (13 scoring categories)
        - Index 23: Continue rolling action
    """
    # Initialize all masks to False
    mask = np.zeros(24, dtype=np.bool_)

    if roll_counter < 2:  # Rolls 1-2: can reroll or score early
        # Enable all dice decisions (indices 0-9)
        mask[0:10] = True

        # Enable unfilled scoring categories (indices 10-22)
        for i, category_action in enumerate(range(32, 45)):
            if scorecard[category_action] == -1:  # Empty
                mask[10 + i] = True

        # Enable continue action (index 23)
        mask[23] = True

    else:  # Roll 3: must score
        # All dice decisions masked (indices 0-9)
        # Continue action masked (index 23)

        # Enable unfilled scoring categories (indices 10-22)
        for i, category_action in enumerate(range(32, 45)):
            if scorecard[category_action] == -1:  # Empty
                mask[10 + i] = True

    return mask


def render_manual_mode():
    """Render the manual mode interface."""
    st.header("Manual Mode: Construct Custom State")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dice Configuration")
        dice_values = []
        for i in range(5):
            die_value = st.number_input(
                f"Die {i+1}",
                min_value=1,
                max_value=6,
                value=st.session_state.manual_dice[i],
                key=f"manual_die_{i}"
            )
            dice_values.append(int(die_value))

        st.session_state.manual_dice = dice_values

        # Dice preview
        dice_counts = {}
        for val in range(1, 7):
            count = dice_values.count(val)
            if count > 0:
                dice_counts[val] = count

        if dice_counts:
            preview_parts = [f"{count}x {val}'s" for val, count in sorted(dice_counts.items())]
            st.caption(f"Preview: {', '.join(preview_parts)}")

    with col2:
        st.subheader("Game Progress")

        roll_options = ["Roll 1", "Roll 2", "Roll 3"]
        roll_selection = st.radio(
            "Current Roll",
            roll_options,
            index=st.session_state.manual_roll_counter,
            key="manual_roll_radio"
        )
        st.session_state.manual_roll_counter = roll_options.index(roll_selection)

        turns_completed = st.number_input(
            "Turns Completed",
            min_value=0,
            max_value=13,
            value=st.session_state.manual_turns_completed,
            key="manual_turns_input"
        )
        st.session_state.manual_turns_completed = int(turns_completed)

        # Validation
        filled_categories = sum(1 for v in st.session_state.manual_scorecard.values() if v != -1)
        if filled_categories != turns_completed:
            st.warning(f"⚠️ Scorecard has {filled_categories} filled categories but turns completed is {turns_completed}")

    st.subheader("Scorecard Configuration")

    # Split into upper and lower sections
    upper_col, lower_col = st.columns(2)

    with upper_col:
        st.markdown("**Upper Section**")
        for action in range(32, 38):
            category_name = CATEGORIES[action]
            current_score = st.session_state.manual_scorecard[action]

            is_filled = st.checkbox(
                f"{category_name}",
                value=(current_score != -1),
                key=f"manual_filled_{action}"
            )

            if is_filled:
                score = st.number_input(
                    f"{category_name} score",
                    min_value=0,
                    max_value=50,
                    value=max(0, current_score),
                    key=f"manual_score_{action}",
                    label_visibility="collapsed"
                )
                st.session_state.manual_scorecard[action] = int(score)
            else:
                st.session_state.manual_scorecard[action] = -1

    with lower_col:
        st.markdown("**Lower Section**")
        for action in range(38, 45):
            category_name = CATEGORIES[action]
            current_score = st.session_state.manual_scorecard[action]

            is_filled = st.checkbox(
                f"{category_name}",
                value=(current_score != -1),
                key=f"manual_filled_{action}"
            )

            if is_filled:
                score = st.number_input(
                    f"{category_name} score",
                    min_value=0,
                    max_value=50,
                    value=max(0, current_score),
                    key=f"manual_score_{action}",
                    label_visibility="collapsed"
                )
                st.session_state.manual_scorecard[action] = int(score)
            else:
                st.session_state.manual_scorecard[action] = -1

    # Build observation and masks
    obs = build_observation_from_widgets(
        st.session_state.manual_dice,
        st.session_state.manual_scorecard,
        st.session_state.manual_roll_counter,
        st.session_state.manual_turns_completed
    )

    action_masks = build_action_masks_from_widgets(
        st.session_state.manual_scorecard,
        st.session_state.manual_roll_counter
    )

    # Show observation details
    with st.expander("View Raw Observation Vector"):
        st.text(f"Shape: {obs.shape}")
        st.text(f"Observation vector (48 dimensions):")
        for i, val in enumerate(obs):
            if i < 30:
                die_idx = i // 6
                face_value = (i % 6) + 1
                st.text(f"  [{i}] Die {die_idx+1} (face={face_value}): {val:.3f}")
            elif i < 43:
                cat_idx = i - 30 + 32
                st.text(f"  [{i}] {CATEGORIES[cat_idx]}: {val:.3f}")
            elif i < 46:
                roll_num = i - 43 + 1
                st.text(f"  [{i}] Roll {roll_num}: {val:.3f}")
            elif i == 46:
                st.text(f"  [{i}] Bonus progress: {val:.3f}")
            else:
                st.text(f"  [{i}] Turn progress: {val:.3f}")

    # Return observation and masks for model inference
    return obs, action_masks


# =============================================================================
# SIMULATION MODE
# =============================================================================

def initialize_simulation() -> Tuple[YahtzeeEnv, np.ndarray, Dict]:
    """Create environment and reset for new game."""
    env = YahtzeeEnv()
    obs, info = env.reset()
    return env, obs, info


def step_simulation(
    env: YahtzeeEnv,
    model: MaskablePPO,
    deterministic: bool = True
) -> Tuple[np.ndarray, int, float, bool, Dict]:
    """
    Take one step in simulation using model's policy.
    Returns (obs, action, reward, done, info).
    """
    obs = st.session_state.sim_obs
    action_masks = env.action_masks()

    # Get action from model
    action, _states = model.predict(
        obs,
        deterministic=deterministic,
        action_masks=action_masks
    )

    # Take step
    next_obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    return next_obs, action, reward, done, info


def render_simulation_mode():
    """Render the simulation mode interface."""
    st.header("Simulation Mode: Watch the Model Play")

    if not st.session_state.model_loaded:
        st.warning("Please load a model first")
        return None, None

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🎲 Start New Game"):
            env, obs, info = initialize_simulation()
            st.session_state.env = env
            st.session_state.sim_obs = obs
            st.session_state.sim_info = info
            st.session_state.sim_done = False
            st.session_state.sim_history = []
            st.session_state.sim_step_count = 0
            st.rerun()

    with col2:
        if st.button("➡️ Take One Step", disabled=st.session_state.sim_done or st.session_state.env is None):
            if st.session_state.env is not None and not st.session_state.sim_done:
                next_obs, action, reward, done, info = step_simulation(
                    st.session_state.env,
                    st.session_state.model
                )

                # Save to history
                st.session_state.sim_history.append({
                    'step': st.session_state.sim_step_count,
                    'dice': st.session_state.sim_info['dice'].tolist(),
                    'action': action,
                    'reward': reward,
                    'roll_num': st.session_state.sim_info['roll_counter'],
                })

                st.session_state.sim_obs = next_obs
                st.session_state.sim_info = info
                st.session_state.sim_done = done
                st.session_state.sim_step_count += 1
                st.rerun()

    with col3:
        deterministic = st.checkbox("Deterministic", value=True, help="Use deterministic policy (greedy action selection)")

    # Display current game state
    if st.session_state.env is not None and st.session_state.sim_obs is not None:
        info = st.session_state.sim_info

        if st.session_state.sim_done:
            st.success(f"🎉 Game Complete! Final Score: {info['total_score']}")
        else:
            st.info(f"Turn {info['turns_completed'] + 1}/13 - Roll {info['roll_counter']}/3")

        # Game history
        if st.session_state.sim_history:
            with st.expander(f"Game History ({len(st.session_state.sim_history)} steps)"):
                for entry in st.session_state.sim_history:
                    dice = entry['dice']
                    action = entry['action']
                    reward = entry['reward']
                    roll_num = entry['roll_num']

                    # Format action description for MultiDiscrete
                    from rl_yahtzee.yahtzee_engine import format_multidiscrete_action
                    # roll_num is 1-indexed, convert to 0-indexed roll_counter
                    action_desc = format_multidiscrete_action(action, dice, roll_num - 1)
                    if reward > 0:
                        action_desc += f" (Reward: {reward})"

                    st.text(f"Step {entry['step']+1} - Roll {roll_num}/3: {dice} → {action_desc}")

        # Return current observation and masks for model inference
        action_masks = st.session_state.env.action_masks()
        return st.session_state.sim_obs, action_masks

    return None, None


# =============================================================================
# VISUALIZATION COMPONENTS
# =============================================================================

def render_action_probabilities(
    probs_dict: Dict,
    action_masks: np.ndarray,
    recommended_action: np.ndarray,
    dice: List[int]
):
    """
    Display action probabilities for MultiDiscrete action space.

    Shows separate visualizations for:
    - Dice keep/reroll probabilities (when on Rolls 1-2)
    - Category/Continue selection probabilities (all rolls, with continue on Rolls 1-2)
    """
    st.subheader("Action Probabilities")

    sorted_dice = sorted(dice)

    # Check which phase we're in based on masks
    # Dice decisions are indices 0-9, categories are indices 10-22, continue is index 23
    dice_active = any(action_masks[0:10])
    category_active = any(action_masks[10:24])  # Includes continue action
    continue_active = action_masks[23] if len(action_masks) > 23 else False

    if dice_active:
        # Rolls 1-2: Show dice keep/reroll probabilities
        st.write("**Dice Keep/Reroll Probabilities** (sorted dice)")

        dice_data = []
        for i in range(5):
            die_value = sorted_dice[i]
            reroll_prob = probs_dict['dice'][i][0]
            keep_prob = probs_dict['dice'][i][1]
            recommended_choice = "Keep" if recommended_action[i] == 1 else "Reroll"

            dice_data.append({
                'Die Position': f"#{i+1}",
                'Value': str(die_value),
                'Reroll Prob': f"{reroll_prob:.1%}",
                'Keep Prob': f"{keep_prob:.1%}",
                'Recommended': recommended_choice
            })

        st.dataframe(dice_data, use_container_width=True, hide_index=True)

        # Visualize as stacked bar chart
        fig = go.Figure()

        positions = [f"Die #{i+1} (value: {sorted_dice[i]})" for i in range(5)]
        reroll_probs = [probs_dict['dice'][i][0] for i in range(5)]
        keep_probs = [probs_dict['dice'][i][1] for i in range(5)]

        fig.add_trace(go.Bar(
            name='Reroll',
            x=positions,
            y=reroll_probs,
            marker_color='lightcoral',
            text=[f"{p:.1%}" for p in reroll_probs],
            textposition='inside'
        ))

        fig.add_trace(go.Bar(
            name='Keep',
            x=positions,
            y=keep_probs,
            marker_color='lightgreen',
            text=[f"{p:.1%}" for p in keep_probs],
            textposition='inside'
        ))

        fig.update_layout(
            barmode='stack',
            title="Dice Decision Probabilities",
            xaxis_title="Die (sorted position)",
            yaxis_title="Probability",
            height=400,
            yaxis_range=[0, 1]
        )

        st.plotly_chart(fig, use_container_width=True)

        # Show recommended dice action
        kept_dice = [sorted_dice[i] for i in range(5) if recommended_action[i] == 1]
        rerolled_dice = [sorted_dice[i] for i in range(5) if recommended_action[i] == 0]
        if len(kept_dice) == 0:
            rec_str = "Reroll all dice"
        elif len(rerolled_dice) == 0:
            rec_str = "Keep all dice"
        else:
            rec_str = f"Keep {kept_dice}, Reroll {rerolled_dice}"
        st.info(f"🎲 **Dice Decision:** {rec_str}")

    if category_active:
        # Show category selection probabilities (including continue on Rolls 1-2)
        from rl_yahtzee.yahtzee_engine import get_category_name

        if continue_active:
            st.write("**Score Now or Continue Rolling?**")
        else:
            st.write("**Category Selection Probabilities**")

        # Create category labels and probabilities (14 options: 0-12 = categories, 13 = continue)
        category_labels = [get_category_name(i) for i in range(13)] + ["Continue Rolling"]
        category_probs = probs_dict['category']

        # Filter to valid categories only (based on masks)
        valid_category_indices = []
        for i in range(13):
            if action_masks[10 + i]:  # Category i is at index 10+i in flattened mask
                valid_category_indices.append(i)
        # Check continue action (index 23)
        if len(action_masks) > 23 and action_masks[23]:
            valid_category_indices.append(13)  # Continue is category index 13

        valid_labels = [category_labels[i] for i in valid_category_indices]
        valid_probs = [category_probs[i] for i in valid_category_indices]

        # Sort by probability
        sorted_indices = np.argsort(valid_probs)[::-1]
        sorted_labels = [valid_labels[i] for i in sorted_indices]
        sorted_probs = [valid_probs[i] for i in sorted_indices]

        # Highlight recommended
        recommended_cat_idx = int(recommended_action[5])
        if recommended_cat_idx == 13:
            recommended_cat_name = "Continue Rolling"
        else:
            recommended_cat_name = get_category_name(recommended_cat_idx)

        # Color coding: green for recommended, orange for continue, blue for scoring categories
        colors = []
        for label in sorted_labels:
            if label == recommended_cat_name:
                colors.append('lightgreen')
            elif label == "Continue Rolling":
                colors.append('orange')
            else:
                colors.append('lightblue')

        # Create bar chart
        fig = go.Figure(data=[
            go.Bar(
                x=sorted_labels,
                y=sorted_probs,
                marker_color=colors,
                text=[f"{p:.1%}" for p in sorted_probs],
                textposition='outside'
            )
        ])

        chart_title = "Score vs Continue Probabilities" if continue_active else "Category Selection Probabilities"
        fig.update_layout(
            title=chart_title,
            xaxis_title="Action",
            yaxis_title="Probability",
            yaxis_range=[0, max(sorted_probs) * 1.2] if len(sorted_probs) > 0 else [0, 1],
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

        # Show recommended action
        recommended_prob = category_probs[recommended_cat_idx]
        if recommended_cat_idx == 13:
            st.info(f"🎯 **Recommended Action:** Continue Rolling ({recommended_prob:.1%})")
        else:
            from rl_yahtzee.yahtzee_engine import calculate_score
            category_action = 32 + recommended_cat_idx
            score = calculate_score(dice, category_action)
            st.info(f"🎯 **Recommended Category:** {recommended_cat_name} ({recommended_prob:.1%}) - would score {score} points")


def render_value_estimate(value: float):
    """Display value estimate as a metric."""
    st.subheader("Value Estimate")

    st.metric(
        label="Expected State Value",
        value=f"{value:.2f}",
        help="Expected cumulative reward from this state according to the value network"
    )

    # Add context
    if value > 200:
        st.success("💪 Strong position! Model expects high final score.")
    elif value > 150:
        st.info("📊 Average position.")
    else:
        st.warning("⚠️ Weak position. Model expects low final score.")


def render_scorecard_table(
    scorecard: Dict[int, int],
    upper_bonus_earned: bool = False
):
    """Render scorecard as Streamlit table."""
    st.subheader("Scorecard")

    # Build data structure
    rows = []

    # Upper section
    rows.append({"Category": "**UPPER SECTION**", "Score": ""})
    for action in range(32, 38):
        name = CATEGORIES[action]
        score = scorecard[action]
        score_str = "---" if score == -1 else str(score)
        rows.append({"Category": name, "Score": score_str})

    # Upper total and bonus
    upper_total = calculate_upper_section_total(scorecard)
    rows.append({"Category": "Upper Total", "Score": str(upper_total)})
    bonus_str = str(UPPER_SECTION_BONUS) if upper_bonus_earned else "0"
    rows.append({"Category": "Bonus (≥63)", "Score": bonus_str})
    rows.append({"Category": "", "Score": ""})

    # Lower section
    rows.append({"Category": "**LOWER SECTION**", "Score": ""})
    for action in range(38, 45):
        name = CATEGORIES[action]
        score = scorecard[action]
        score_str = "---" if score == -1 else str(score)
        rows.append({"Category": name, "Score": score_str})

    # Total
    total_score = sum(s for s in scorecard.values() if s >= 0)
    if upper_bonus_earned:
        total_score += UPPER_SECTION_BONUS
    rows.append({"Category": "", "Score": ""})
    rows.append({"Category": "**TOTAL SCORE**", "Score": f"**{total_score}**"})

    # Render as table
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_dice(dice: List[int]):
    """Display dice visually."""
    st.subheader("Current Dice")

    # Dice emoji mapping
    dice_emoji = {
        1: "⚀",
        2: "⚁",
        3: "⚂",
        4: "⚃",
        5: "⚄",
        6: "⚅"
    }

    # Use columns for horizontal layout
    cols = st.columns(5)
    for i, die_value in enumerate(dice):
        with cols[i]:
            st.markdown(
                f"<div style='text-align: center; font-size: 48px;'>{dice_emoji[die_value]}</div>",
                unsafe_allow_html=True
            )
            st.caption(f"Die {i+1}", help=None)


# =============================================================================
# MAIN APP
# =============================================================================

def render_sidebar():
    """Render sidebar with model loading and mode selection."""
    with st.sidebar:
        st.title("🎲 Yahtzee RL Visualizer")

        st.header("Model Loading")

        # File uploader for .zip files
        uploaded_file = st.file_uploader(
            "Upload model (.zip file)",
            type=['zip'],
            help="Select a trained MaskablePPO model"
        )

        # Or use file path input
        st.text("Or enter path:")
        model_path_input = st.text_input(
            "Model path",
            value="models/test_model/model.zip/final_model",
            label_visibility="collapsed"
        )

        load_button = st.button("Load Model", type="primary")

        if load_button:
            if uploaded_file is not None:
                # Save uploaded file temporarily
                temp_path = f"/tmp/{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                try:
                    load_model(temp_path)
                except Exception as e:
                    st.error(f"Error loading model: {e}")
            elif model_path_input:
                try:
                    load_model(model_path_input)
                except Exception as e:
                    st.error(f"Error loading model: {e}")

        # Model info
        if st.session_state.model_loaded and st.session_state.model is not None:
            st.success("✅ Model loaded")
            st.caption(f"Path: {Path(st.session_state.model_path).name}")
            if st.button("🗑️ Clear Model Cache"):
                st.session_state.model = None
                st.session_state.model_loaded = False
                st.session_state.model_path = None
                st.rerun()
        else:
            st.info("No model loaded")

        st.divider()

        st.header("Mode Selection")
        mode = st.radio(
            "Select mode",
            ["Manual Mode", "Simulation Mode"],
            index=0 if st.session_state.mode == "Manual Mode" else 1,
            label_visibility="collapsed"
        )
        st.session_state.mode = mode

        if mode == "Manual Mode":
            st.caption("Construct custom observation states using widgets")
        else:
            st.caption("Step through games and watch the model play")


def main():
    """Main Streamlit app entry point."""
    st.set_page_config(
        page_title="Yahtzee RL Visualizer",
        page_icon="🎲",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Initialize session state
    initialize_session_state()

    # Render sidebar
    render_sidebar()

    # Main content area
    if st.session_state.mode == "Manual Mode":
        obs, action_masks = render_manual_mode()

        if st.session_state.model_loaded and st.session_state.model is not None:
            st.divider()

            try:
                # Get model outputs
                probs, recommended_action = get_action_probabilities(
                    st.session_state.model,
                    obs,
                    action_masks
                )
                value = get_value_estimate(st.session_state.model, obs)
            except ValueError as e:
                st.error(f"❌ {str(e)}")
                st.session_state.model_loaded = False
                st.session_state.model = None
                return

            # Display outputs
            col1, col2 = st.columns([2, 1])

            with col1:
                render_action_probabilities(probs, action_masks, recommended_action, st.session_state.manual_dice)

            with col2:
                render_value_estimate(value)

            st.divider()

            # Display dice and scorecard
            col1, col2 = st.columns([1, 2])

            with col1:
                render_dice(st.session_state.manual_dice)

            with col2:
                upper_sum = calculate_upper_section_total(st.session_state.manual_scorecard)
                upper_bonus_earned = upper_sum >= 63
                render_scorecard_table(st.session_state.manual_scorecard, upper_bonus_earned)

    else:  # Simulation Mode
        obs, action_masks = render_simulation_mode()

        if obs is not None and action_masks is not None and st.session_state.model is not None:
            st.divider()

            try:
                # Get model outputs
                probs, recommended_action = get_action_probabilities(
                    st.session_state.model,
                    obs,
                    action_masks
                )
                value = get_value_estimate(st.session_state.model, obs)
            except ValueError as e:
                st.error(f"❌ {str(e)}")
                st.session_state.model_loaded = False
                st.session_state.model = None
                return

            # Display outputs
            col1, col2 = st.columns([2, 1])

            with col1:
                render_action_probabilities(probs, action_masks, recommended_action, st.session_state.sim_info['dice'].tolist())

            with col2:
                render_value_estimate(value)

            st.divider()

            # Display dice and scorecard
            col1, col2 = st.columns([1, 2])

            with col1:
                render_dice(st.session_state.sim_info['dice'].tolist())

            with col2:
                render_scorecard_table(
                    st.session_state.sim_info['scorecard'],
                    st.session_state.sim_info['upper_bonus_earned']
                )


def run_cli():
    """CLI entrypoint that runs the visualizer via streamlit."""
    import sys
    from streamlit.web.cli import main as st_main

    # Get the path to this file
    visualizer_path = Path(__file__).resolve()

    # Run streamlit with this file
    sys.argv = ["streamlit", "run", str(visualizer_path)] + sys.argv[1:]
    st_main()


if __name__ == "__main__":
    main()
