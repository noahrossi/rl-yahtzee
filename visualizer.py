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
from src.yahtzee_env import YahtzeeEnv
from src.yahtzee_engine import (
    CATEGORIES,
    calculate_upper_section_total,
    UPPER_SECTION_BONUS,
    decode_keep_action,
    decode_keep_action_sorted,
    calculate_score,
)
from eval import format_action_description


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
        model = MaskablePPO.load(model_path)
        st.session_state.model = model
        st.session_state.model_path = model_path
        st.session_state.model_loaded = True

    st.success(f'Model loaded: {Path(model_path).name}')
    return model


def get_action_probabilities(
    model: MaskablePPO,
    obs: np.ndarray,
    action_masks: np.ndarray
) -> Tuple[np.ndarray, int]:
    """
    Extract action probabilities from policy network.

    Args:
        model: Loaded MaskablePPO model
        obs: Observation array (24,)
        action_masks: Boolean mask array (45,)

    Returns:
        probs: Probability array (45,) - sums to 1.0
        recommended_action: Action with highest probability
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

        # For categorical distributions, get probabilities
        # MaskableDistribution wraps a Categorical distribution
        probs = distribution.distribution.probs.cpu().numpy()[0]

    # Get recommended action (highest probability)
    recommended_action = int(np.argmax(probs))

    return probs, recommended_action


def get_value_estimate(
    model: MaskablePPO,
    obs: np.ndarray
) -> float:
    """
    Extract value estimate from value network.

    Args:
        model: Loaded MaskablePPO model
        obs: Observation array (24,)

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
    Construct normalized 24-dim observation from UI widgets.
    Mirrors the logic in YahtzeeEnv._get_observation().
    """
    obs = np.zeros(24, dtype=np.float32)

    # Dice counts (0-5): normalized by /5
    for die_value in dice_values:
        obs[die_value - 1] += 0.2

    # Scorecard (6-18): -1 for empty, score/50 for filled
    for i, category_action in enumerate(range(32, 45)):
        score = scorecard[category_action]
        obs[6 + i] = -1.0 if score == -1 else score / 50.0

    # Roll counter (19-21): one-hot
    obs[19 + roll_counter] = 1.0

    # Bonus progress (22): (63 - upper_sum) / 63
    upper_sum = calculate_upper_section_total(scorecard)
    obs[22] = (63.0 - upper_sum) / 63.0

    # Turn progress (23): turns_completed / 13
    obs[23] = turns_completed / 13.0

    return obs


def build_action_masks_from_widgets(
    scorecard: Dict[int, int],
    roll_counter: int
) -> np.ndarray:
    """
    Build action mask array matching YahtzeeEnv.action_masks().
    """
    masks = np.ones(45, dtype=bool)

    # Mask re-roll actions if on Roll 3
    if roll_counter >= 2:
        masks[0:32] = False

    # Mask filled scorecard categories
    for action in range(32, 45):
        if scorecard[action] != -1:
            masks[action] = False

    return masks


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
        st.text(f"Observation vector (24 dimensions):")
        for i, val in enumerate(obs):
            if i < 6:
                st.text(f"  [{i}] Dice count ({i+1}'s): {val:.3f}")
            elif i < 19:
                cat_idx = i - 6 + 32
                st.text(f"  [{i}] {CATEGORIES[cat_idx]}: {val:.3f}")
            elif i < 22:
                roll_num = i - 19 + 1
                st.text(f"  [{i}] Roll {roll_num}: {val:.3f}")
            elif i == 22:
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
    next_obs, reward, terminated, truncated, info = env.step(int(action))
    done = terminated or truncated

    return next_obs, int(action), reward, done, info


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

                    # Format action description
                    if action >= 32:
                        action_desc = f"Scored in **{CATEGORIES[action]}** (Reward: {reward})"
                    else:
                        kept_mask = decode_keep_action(action)
                        kept_positions = [i+1 for i, k in enumerate(kept_mask) if k]
                        if action == 31:
                            action_desc = "Kept all dice"
                        elif action == 0:
                            action_desc = "Re-rolled all dice"
                        else:
                            action_desc = f"Kept dice at positions {kept_positions}"

                    st.text(f"Step {entry['step']+1} - Roll {roll_num}/3: {dice} → {action_desc}")

        # Return current observation and masks for model inference
        action_masks = st.session_state.env.action_masks()
        return st.session_state.sim_obs, action_masks

    return None, None


# =============================================================================
# VISUALIZATION COMPONENTS
# =============================================================================

def render_action_probabilities(
    probs: np.ndarray,
    action_masks: np.ndarray,
    recommended_action: int,
    dice: List[int]
):
    """Display action probabilities as interactive bar chart."""
    st.subheader("Action Probabilities")

    # Create action labels
    action_labels = []
    for i in range(45):
        if i <= 31:
            if i == 0:
                action_labels.append("Re-roll all")
            elif i == 31:
                action_labels.append("Keep all")
            else:
                # Decode based on sorted dice positions (not original positions)
                sorted_dice = sorted(dice)
                # Decode which sorted positions to keep
                sorted_keep_mask = [(i >> j) & 1 == 1 for j in range(5)]
                # Get the kept and re-rolled values from sorted dice
                kept_values = [sorted_dice[j] for j in range(5) if sorted_keep_mask[j]]
                rerolled_values = [sorted_dice[j] for j in range(5) if not sorted_keep_mask[j]]

                if rerolled_values:
                    rerolled_str = ','.join(map(str, rerolled_values))  # Already sorted
                    kept_str = ','.join(map(str, kept_values))  # Already sorted
                    action_labels.append(f"Keep [{kept_str}], re-roll [{rerolled_str}]")
                else:
                    action_labels.append("Keep all")
        else:
            action_labels.append(CATEGORIES[i])

    # Filter to valid actions only
    valid_indices = np.where(action_masks)[0]
    valid_probs = probs[valid_indices]
    valid_labels = [action_labels[i] for i in valid_indices]

    # Aggregate probabilities for duplicate labels (e.g., when dice have same values)
    label_to_prob = {}
    label_to_actions = {}
    for idx, (label, prob) in enumerate(zip(valid_labels, valid_probs)):
        action = valid_indices[idx]
        if label in label_to_prob:
            label_to_prob[label] += prob
            label_to_actions[label].append(action)
        else:
            label_to_prob[label] = prob
            label_to_actions[label] = [action]

    # Sort by aggregated probability (descending)
    sorted_labels = sorted(label_to_prob.items(), key=lambda x: x[1], reverse=True)
    top_k = min(10, len(sorted_labels))

    top_labels = [label for label, _ in sorted_labels[:top_k]]
    top_probs = np.array([prob for _, prob in sorted_labels[:top_k]])
    # For recommended action highlighting, check if any action in the group is recommended
    top_has_recommended = [recommended_action in label_to_actions[label] for label in top_labels]

    # Color recommended action differently
    colors = ['lightgreen' if has_rec else 'lightblue'
              for has_rec in top_has_recommended]

    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=top_labels,
            y=top_probs,
            marker_color=colors,
            text=[f"{p:.1%}" for p in top_probs],
            textposition='outside'
        )
    ])

    fig.update_layout(
        title="Top 10 Action Probabilities",
        xaxis_title="Action",
        yaxis_title="Probability",
        yaxis_range=[0, max(top_probs) * 1.2] if len(top_probs) > 0 else [0, 1],
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    # Show recommended action
    recommended_label = action_labels[recommended_action]
    recommended_prob = label_to_prob[recommended_label]
    st.info(f"🎯 **Recommended Action:** {recommended_label} ({recommended_prob:.1%})")

    # Show all probabilities in expandable table (aggregated)
    with st.expander("View all action probabilities (aggregated by dice values)"):
        all_sorted_labels = sorted(label_to_prob.items(), key=lambda x: x[1], reverse=True)
        df_data = {
            'Action': [label for label, _ in all_sorted_labels],
            'Probability': [f"{prob:.4f}" for _, prob in all_sorted_labels],
        }
        st.dataframe(df_data, use_container_width=True, hide_index=True)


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
        if st.session_state.model_loaded:
            st.success("✅ Model loaded")
            st.caption(f"Path: {Path(st.session_state.model_path).name}")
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

        if st.session_state.model_loaded:
            st.divider()

            # Get model outputs
            probs, recommended_action = get_action_probabilities(
                st.session_state.model,
                obs,
                action_masks
            )
            value = get_value_estimate(st.session_state.model, obs)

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

        if obs is not None and action_masks is not None:
            st.divider()

            # Get model outputs
            probs, recommended_action = get_action_probabilities(
                st.session_state.model,
                obs,
                action_masks
            )
            value = get_value_estimate(st.session_state.model, obs)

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


if __name__ == "__main__":
    main()
