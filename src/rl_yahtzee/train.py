"""
Training script for Yahtzee RL agent using PPO and WandB.
"""

import argparse
import time
from typing import Optional

import gymnasium as gym
import numpy as np
import optuna
import psutil
import torch as th
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from wandb.integration.sb3 import WandbCallback

import wandb
from rl_yahtzee.dual_head_policy import DualHeadMaskablePolicy
from rl_yahtzee.yahtzee_env import YahtzeeEnv


class YahtzeeFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        # The input dim is automatically inferred from the env
        n_input = observation_space.shape[0]

        self.shared_net = th.nn.Sequential(
            th.nn.Linear(n_input, features_dim),
            th.nn.ReLU(),
        )

    def forward(self, observations):
        return self.shared_net(observations)


class YahtzeeMetricsCallback(BaseCallback):
    """
    Custom callback for tracking Yahtzee-specific metrics.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_final_scores = []
        self.episode_scoring_rolls = []
        self.episode_upper_bonus_count = 0
        self.episode_count = 0

    def _on_step(self) -> bool:
        # Track scoring roll for each scoring action
        for i, info in enumerate(self.locals.get("infos", [])):
            if "scoring_roll" in info:
                self.episode_scoring_rolls.append(info["scoring_roll"])

        # Check if episode ended
        for i, done in enumerate(self.locals.get("dones", [])):
            if done:
                info = self.locals["infos"][i]

                # Track final score (excluding penalty)
                final_score = info.get("total_score", 0)
                self.episode_final_scores.append(final_score)

                # Track upper section bonus
                if info.get("upper_bonus_earned", False):
                    self.episode_upper_bonus_count += 1

                self.episode_count += 1

                # Log to WandB every 100 episodes (if WandB is enabled)
                if self.episode_count % 100 == 0 and len(self.episode_final_scores) > 0:
                    if wandb.run is not None:
                        metrics = {
                            "game/final_score_mean": np.mean(
                                self.episode_final_scores[-100:]
                            ),
                            "game/final_score_std": np.std(
                                self.episode_final_scores[-100:]
                            ),
                            "game/final_score_max": np.max(
                                self.episode_final_scores[-100:]
                            ),
                            "game/upper_section_bonus_rate": self.episode_upper_bonus_count
                            / self.episode_count,
                        }
                        if len(self.episode_scoring_rolls) > 0:
                            metrics["game/avg_roll_when_scoring"] = np.mean(
                                self.episode_scoring_rolls[
                                    -1300:
                                ]  # ~100 episodes * 13 scores
                            )
                        wandb.log(metrics, step=self.num_timesteps)

        return True


class ProfilingCallback(BaseCallback):
    """Track performance metrics and bottlenecks."""

    def __init__(self, log_freq=1, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq  # Log every N updates

        # Timing state
        self.rollout_start_time = None
        self.rollout_end_time = None
        self.last_log_time = None

        # Accumulators
        self.rollout_time = 0.0
        self.train_time = 0.0
        self.total_time = 0.0
        self.updates_since_log = 0

        # Process handle for CPU monitoring
        self.process = psutil.Process()

    def _on_training_start(self):
        """Called at start of training."""
        self.last_log_time = time.perf_counter()
        return True

    def _on_rollout_start(self):
        """Called before rollout collection begins."""
        # If we have a previous rollout_end, compute train time
        if self.rollout_end_time is not None:
            self.train_time += time.perf_counter() - self.rollout_end_time

        self.rollout_start_time = time.perf_counter()
        return True

    def _on_rollout_end(self):
        """Called after rollout collection completes."""
        self.rollout_end_time = time.perf_counter()
        self.rollout_time += self.rollout_end_time - self.rollout_start_time
        self.updates_since_log += 1

        # Log metrics at specified frequency
        if self.updates_since_log >= self.log_freq:
            self._log_metrics()

        return True

    def _on_step(self) -> bool:
        """Called after each environment step (required by BaseCallback)."""
        return True

    def _log_metrics(self):
        """Compute and log performance metrics to WandB."""
        current_time = time.perf_counter()
        self.total_time = current_time - self.last_log_time

        # Compute overhead
        overhead_time = self.total_time - self.rollout_time - self.train_time

        # Compute percentages
        rollout_pct = (
            (self.rollout_time / self.total_time * 100) if self.total_time > 0 else 0
        )
        train_pct = (
            (self.train_time / self.total_time * 100) if self.total_time > 0 else 0
        )
        overhead_pct = (
            (overhead_time / self.total_time * 100) if self.total_time > 0 else 0
        )

        # Compute throughput
        steps_per_sec = (
            self.num_timesteps / self.total_time if self.total_time > 0 else 0
        )

        # Log to WandB (if enabled)
        if wandb.run is not None:
            wandb.log(
                {
                    # Time breakdowns (milliseconds)
                    "perf/rollout_time_ms": self.rollout_time
                    * 1000
                    / self.updates_since_log,
                    "perf/train_time_ms": self.train_time
                    * 1000
                    / self.updates_since_log,
                    "perf/overhead_time_ms": overhead_time
                    * 1000
                    / self.updates_since_log,
                    "perf/total_time_ms": self.total_time
                    * 1000
                    / self.updates_since_log,
                    # Utilization percentages
                    "perf/rollout_pct": rollout_pct,
                    "perf/train_pct": train_pct,
                    "perf/overhead_pct": overhead_pct,
                    # Throughput
                    "perf/steps_per_sec": steps_per_sec,
                },
                step=self.num_timesteps,
            )

        # Reset accumulators
        self.rollout_time = 0.0
        self.train_time = 0.0
        self.updates_since_log = 0
        self.last_log_time = current_time

        return True


class OptunaPruningCallback(BaseCallback):
    """
    Callback for Optuna pruning during hyperparameter tuning.
    Periodically evaluates the model and reports to Optuna.
    """

    def __init__(
        self,
        trial: optuna.Trial,
        eval_freq: int = 100_000,
        n_eval_games: int = 20,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.trial = trial
        self.eval_freq = eval_freq
        self.n_eval_games = n_eval_games
        self.last_eval_step = 0

    def _on_step(self) -> bool:
        # Check if it's time to evaluate
        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.num_timesteps

            # Evaluate current policy
            mean_score = self._evaluate()

            # Report to Optuna
            checkpoint = self.num_timesteps // self.eval_freq
            self.trial.report(mean_score, step=checkpoint)

            if self.verbose:
                print(f"Checkpoint {checkpoint}: mean_score={mean_score:.1f}")

            # Check if should prune
            if self.trial.should_prune():
                raise optuna.TrialPruned()

        return True

    def _evaluate(self) -> float:
        """Run evaluation games and return mean score."""
        env = YahtzeeEnv()
        scores = []

        for _ in range(self.n_eval_games):
            obs, info = env.reset()
            done = False

            while not done:
                action, _ = self.model.predict(
                    obs, deterministic=True, action_masks=env.action_masks()
                )
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            scores.append(info["total_score"])

        return float(np.mean(scores))


class ScenarioEvalCallback(BaseCallback):
    """
    Callback to evaluate model on specific game scenarios and log action probabilities.
    Evaluates: dice=[1,1,1,1,1], roll=3, empty scorecard.
    Logs probability of scoring yahtzee to WandB.

    Note: In dual-head mode, category selection only happens on Roll 3.
    """

    def __init__(self, eval_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.last_eval_step = 0
        self.scenario_obs = self._build_scenario_obs()
        self.scenario_mask = self._build_scenario_mask()

    def _build_scenario_obs(self) -> np.ndarray:
        """Build observation for dice=[1,1,1,1,1], roll=3, empty scorecard."""
        obs = np.zeros(48, dtype=np.float32)

        # Dice [1,1,1,1,1] sorted one-hot: all 5 dice are 1s
        for i in range(5):
            obs[i * 6 + 0] = 1.0  # die value 1 → offset 0

        # Scorecard: all available (1.0)
        obs[30:43] = 1.0

        # Roll counter: roll 3 → index 45
        obs[45] = 1.0

        # Bonus progress: 0/63 = 0.0
        obs[46] = 0.0

        # Turn progress: 0/13 = 0.0
        obs[47] = 0.0

        return obs

    def _build_scenario_mask(self) -> np.ndarray:
        """Build action mask for roll 3 with empty scorecard (all categories valid)."""
        # Shape: (23,) = sum([2,2,2,2,2,13])
        # Roll 3: dice masked (0-9), categories enabled (10-22)
        mask = np.zeros(23, dtype=np.bool_)
        mask[10:23] = True  # All 13 categories available
        return mask

    def _get_category_probs(self) -> np.ndarray:
        """Extract category choice probabilities from the model."""
        obs_tensor = (
            th.as_tensor(self.scenario_obs).float().unsqueeze(0).to(self.model.device)
        )

        with th.no_grad():
            # Use policy.get_distribution which handles action masks properly
            distribution = self.model.policy.get_distribution(
                obs_tensor, action_masks=self.scenario_mask
            )
            # For MultiDiscrete, distribution.distributions is a list of MaskableCategorical
            # Category choice is the 6th dimension (index 5), shape (1, 13)
            category_probs = distribution.distributions[5].probs[0].cpu().numpy()

        return category_probs

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.num_timesteps

            try:
                probs = self._get_category_probs()
                yahtzee_prob = float(probs[11])  # Yahtzee is category index 11

                if wandb.run is not None:
                    wandb.log(
                        {
                            "scenario/yahtzee_dice_score_yahtzee_prob": yahtzee_prob,
                        },
                        step=self.num_timesteps,
                    )

                if self.verbose:
                    print(
                        f"Scenario eval @ {self.num_timesteps}: P(score yahtzee | [1,1,1,1,1]) = {yahtzee_prob:.4f}"
                    )
            except Exception as e:
                if self.verbose:
                    print(f"Scenario eval failed: {e}")

        return True


class RolloutYahtzeeCounter(BaseCallback):
    """
    Callback to count yahtzee observations in each rollout buffer.
    Logs count to WandB after each rollout.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.rollout_count = 0

    def _is_yahtzee_obs(self, obs: np.ndarray) -> bool:
        """Check if observation represents a yahtzee (all 5 dice same value)."""
        # Dice are in first 30 dims: 5 dice × 6 one-hot
        dice_values = []
        for i in range(5):
            die_onehot = obs[i * 6 : (i + 1) * 6]
            if die_onehot.sum() > 0:
                dice_values.append(np.argmax(die_onehot))
        return len(dice_values) == 5 and len(set(dice_values)) == 1

    def _on_rollout_end(self) -> None:
        """Called after rollout collection, before training update."""
        self.rollout_count += 1
        buffer = self.model.rollout_buffer
        observations = buffer.observations  # shape: (n_steps, n_envs, obs_dim)

        n_steps, n_envs, _ = observations.shape
        yahtzee_count = sum(
            1
            for step in range(n_steps)
            for env_idx in range(n_envs)
            if self._is_yahtzee_obs(observations[step, env_idx])
        )
        total_obs = n_steps * n_envs

        if wandb.run is not None:
            wandb.log(
                {
                    "rollout/yahtzee_count": yahtzee_count,
                    "rollout/yahtzee_rate": yahtzee_count / total_obs
                    if total_obs > 0
                    else 0,
                },
                step=self.num_timesteps,
            )

        if self.verbose:
            print(f"Rollout {self.rollout_count}: {yahtzee_count}/{total_obs} yahtzees")

    def _on_step(self) -> bool:
        return True


def make_env(seed=None, yahtzee_boost_prob=0.0):
    """Create and wrap the environment with action masking."""

    def _init():
        env = YahtzeeEnv(
            yahtzee_boost_prob=yahtzee_boost_prob,
        )
        env = ActionMasker(env, lambda e: e.action_masks())
        env = Monitor(env)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init


def train(
    total_timesteps=1_000_000,
    learning_rate=3e-4,
    batch_size=64,
    gamma=1.0,
    ent_coef=0.01,
    gae_lambda=0.95,
    n_steps=2048,
    n_envs=4,
    yahtzee_boost_prob=0.0,
    wandb_project="yahtzee-rl",
    save_path="models/ppo_yahtzee",
    seed=42,
    load_model_path=None,
    # Network architecture params
    features_dim=128,
    net_arch_layers=2,
    net_arch_dim=256,
    vf_coef=0.5,
    # Optuna pruning
    trial: Optional[optuna.Trial] = None,
    prune_eval_freq: int = 100_000,
    prune_n_eval_games: int = 20,
):
    """
    Train a PPO agent on Yahtzee.

    Args:
        total_timesteps: Total number of timesteps to train
        learning_rate: Learning rate for PPO
        batch_size: Batch size for PPO
        gamma: Discount factor
        ent_coef: Entropy coefficient (important for exploration)
        gae_lambda: GAE lambda parameter for advantage estimation
        n_steps: Number of steps to collect before update
        n_envs: Number of parallel environments
        yahtzee_boost_prob: Probability of forcing yahtzee on full dice rolls
        wandb_project: WandB project name
        save_path: Path to save the model
        seed: Random seed
        load_model_path: Path to existing model to continue training (optional)
        features_dim: Feature extractor output dimension
        net_arch_layers: Number of hidden layers in policy/value networks
        net_arch_dim: Hidden layer dimension
        trial: Optuna trial for pruning (optional)
        prune_eval_freq: How often to evaluate for pruning (timesteps)
        prune_n_eval_games: Number of games per pruning evaluation
    """
    # Initialize WandB (if enabled)
    if wandb_project is not None:
        run = wandb.init(
            project=wandb_project,
            config={
                "total_timesteps": total_timesteps,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "gamma": gamma,
                "ent_coef": ent_coef,
                "gae_lambda": gae_lambda,
                "n_steps": n_steps,
                "n_envs": n_envs,
                "yahtzee_boost_prob": yahtzee_boost_prob,
                "algorithm": "MaskablePPO",
                "env": "Yahtzee",
                "features_dim": features_dim,
                "net_arch_layers": net_arch_layers,
                "net_arch_dim": net_arch_dim,
                "vf_coef": vf_coef,
            },
            sync_tensorboard=True,
        )
    else:
        run = None

    # Create vectorized environment
    env = DummyVecEnv(
        [
            make_env(
                seed=seed + i,
                yahtzee_boost_prob=yahtzee_boost_prob,
            )
            for i in range(n_envs)
        ]
    )

    # Create or load MaskablePPO model
    if load_model_path:
        print(f"Loading existing model from {load_model_path}...")
        model = MaskablePPO.load(load_model_path, env=env)
        # Update hyperparameters if specified
        model.learning_rate = learning_rate
        model.lr_schedule = lambda _: learning_rate  # Fix: update the schedule
        model.batch_size = batch_size
        model.gamma = gamma
        model.ent_coef = ent_coef
        model.gae_lambda = gae_lambda
        model.n_steps = n_steps
        # Update optimizer's learning rate directly
        for param_group in model.policy.optimizer.param_groups:
            param_group["lr"] = learning_rate
        print(
            f"Model loaded successfully. Continuing training with lr={learning_rate}."
        )
    else:
        print("Creating new MaskablePPO model with DualHeadMaskablePolicy...")

        net_arch = [net_arch_dim] * net_arch_layers
        policy_kwargs = dict(
            features_extractor_class=YahtzeeFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=features_dim),
            net_arch=dict(
                pi=net_arch,
                vf=net_arch,
            ),
            activation_fn=th.nn.ReLU,
        )

        model = MaskablePPO(
            DualHeadMaskablePolicy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            verbose=1,
            tensorboard_log=f"runs/{run.id}" if run is not None else None,
            seed=seed,
            policy_kwargs=policy_kwargs,
            vf_coef=vf_coef,
        )

    # Set up callbacks
    callbacks = []
    if run is not None:
        wandb_callback = WandbCallback(
            model_save_path=f"{save_path}/{run.id}",
            verbose=2,
        )
        callbacks.append(wandb_callback)

    yahtzee_callback = YahtzeeMetricsCallback(verbose=1)
    profiling_callback = ProfilingCallback(log_freq=1, verbose=1)
    scenario_callback = ScenarioEvalCallback(eval_freq=10000, verbose=1)
    rollout_counter = RolloutYahtzeeCounter(verbose=1)
    callbacks.extend(
        [yahtzee_callback, profiling_callback, scenario_callback, rollout_counter]
    )

    # Add Optuna pruning callback if trial is provided
    if trial is not None:
        pruning_callback = OptunaPruningCallback(
            trial=trial,
            eval_freq=prune_eval_freq,
            n_eval_games=prune_n_eval_games,
            verbose=1,
        )
        callbacks.append(pruning_callback)

    # Train the model
    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    # Save final model
    model.save(f"{save_path}/final_model")
    print(f"Model saved to {save_path}/final_model")

    # Close WandB run (if enabled)
    if run is not None:
        run.finish()

    return model


def main():
    parser = argparse.ArgumentParser(description="Train Yahtzee RL agent")
    parser.add_argument(
        "--timesteps", type=int, default=1_000_000, help="Total timesteps"
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--gamma", type=float, default=1.0, help="Discount factor")
    parser.add_argument(
        "--ent-coef", type=float, default=0.01, help="Entropy coefficient"
    )
    parser.add_argument(
        "--gae-lambda", type=float, default=0.95, help="GAE lambda parameter"
    )
    parser.add_argument("--n-steps", type=int, default=2048, help="Steps per update")
    parser.add_argument(
        "--n-envs", type=int, default=4, help="Number of parallel environments"
    )
    parser.add_argument(
        "--yahtzee-boost-prob",
        type=float,
        default=0.0,
        help="Probability of forcing yahtzee on full dice rolls (for debugging)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--project", type=str, default="yahtzee-rl", help="WandB project name"
    )
    parser.add_argument(
        "--save-path", type=str, default="models/ppo_yahtzee", help="Model save path"
    )
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Path to existing model to continue training",
    )
    parser.add_argument(
        "--features-dim",
        type=int,
        default=128,
        help="Feature extractor output dimension",
    )
    parser.add_argument(
        "--net-arch-layers",
        type=int,
        default=2,
        help="Number of hidden layers in policy/value networks",
    )
    parser.add_argument(
        "--net-arch-dim",
        type=int,
        default=256,
        help="Hidden layer dimension",
    )
    parser.add_argument(
        "--vf-coef",
        type=float,
        default=0.1,
        help="Value function coefficient",
    )

    args = parser.parse_args()

    train(
        total_timesteps=args.timesteps,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        gae_lambda=args.gae_lambda,
        n_steps=args.n_steps,
        n_envs=args.n_envs,
        yahtzee_boost_prob=args.yahtzee_boost_prob,
        wandb_project=args.project,
        save_path=args.save_path,
        seed=args.seed,
        load_model_path=args.load_model,
        features_dim=args.features_dim,
        net_arch_layers=args.net_arch_layers,
        net_arch_dim=args.net_arch_dim,
        vf_coef=args.vf_coef,
    )


if __name__ == "__main__":
    main()
