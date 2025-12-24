"""Test Stable Baselines3 integration with the Yahtzee environment."""

from stable_baselines3.common.env_checker import check_env
from src.yahtzee_env import YahtzeeEnv

def test_sb3_env():
    """Verify environment is compatible with Stable Baselines3."""
    print("Testing SB3 environment compatibility...")

    env = YahtzeeEnv()

    # This will raise an error if the environment doesn't follow the Gym interface
    check_env(env, warn=True)

    print("✅ Environment is compatible with Stable Baselines3!")

if __name__ == "__main__":
    test_sb3_env()
