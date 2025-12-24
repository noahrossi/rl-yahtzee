"""Quick sanity check for the Yahtzee environment."""

from src.yahtzee_env import YahtzeeEnv
import numpy as np

def test_environment():
    """Test a complete game with random actions."""
    print("Testing Yahtzee environment...")

    env = YahtzeeEnv()
    obs, info = env.reset(seed=42)

    print(f"✓ Environment reset successful")
    print(f"  Initial observation shape: {obs.shape}")
    print(f"  Initial dice: {info['dice']}")

    # Play a complete game with random valid actions
    episode_reward = 0
    steps = 0
    max_steps = 100  # Safety limit

    while steps < max_steps:
        # Choose a random action
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        steps += 1

        if terminated or truncated:
            break

    print(f"✓ Game completed")
    print(f"  Steps taken: {steps}")
    print(f"  Turns completed: {info['turns_completed']}/13")
    print(f"  Final score: {info['total_score']}")
    print(f"  Episode reward (with penalties): {episode_reward}")
    print(f"  Upper bonus earned: {info['upper_bonus_earned']}")

    if info['turns_completed'] == 13:
        print(f"✓ Full game completed successfully!")
    else:
        print(f"  Game ended early (likely invalid action)")

    # Test observation space
    assert env.observation_space.contains(obs), "Observation not in observation space"
    print(f"✓ Observation space validation passed")

    print("\n✅ All sanity checks passed!")

if __name__ == "__main__":
    test_environment()
