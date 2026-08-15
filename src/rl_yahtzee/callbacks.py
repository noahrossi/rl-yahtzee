"""
Callbacks for training Yahtzee RL agents.

Contains custom callbacks for metrics tracking, profiling, scenario evaluation,
and Optuna hyperparameter tuning integration.
"""

import time

import numpy as np
import optuna
import psutil
import torch as th
from stable_baselines3.common.callbacks import BaseCallback

import wandb
from rl_yahtzee.constants import (
    NUM_DICE,
    DICE_FACES,
    NUM_CATEGORIES,
    OBSERVATION_DIM,
    ACTION_MASK_SIZE,
    OBS_SCORECARD_START,
    OBS_SCORECARD_END,
    OBS_ROLL_COUNTER_END,
    MASK_CATEGORY_START,
    MASK_CATEGORY_END,
)
from rl_yahtzee.yahtzee_env import YahtzeeEnv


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
        obs = np.zeros(OBSERVATION_DIM, dtype=np.float32)

        # Dice [1,1,1,1,1] sorted one-hot: all 5 dice are 1s
        for i in range(NUM_DICE):
            obs[i * DICE_FACES + 0] = 1.0  # die value 1 → offset 0

        # Scorecard: all available (1.0)
        obs[OBS_SCORECARD_START:OBS_SCORECARD_START + NUM_CATEGORIES] = 1.0

        # Roll counter: roll 3 → index 45 (OBS_ROLL_COUNTER_END - 1)
        obs[OBS_ROLL_COUNTER_END - 1] = 1.0

        # Bonus progress: 0/63 = 0.0
        obs[OBS_ROLL_COUNTER_END] = 0.0

        # Turn progress: 0/13 = 0.0
        obs[OBS_ROLL_COUNTER_END + 1] = 0.0

        return obs

    def _build_scenario_mask(self) -> np.ndarray:
        """Build action mask for roll 3 with empty scorecard (all categories valid)."""
        # Roll 3: keep patterns masked (0-31), categories enabled (32-44)
        mask = np.zeros(ACTION_MASK_SIZE, dtype=np.bool_)
        mask[MASK_CATEGORY_START:MASK_CATEGORY_END] = True  # All 13 categories available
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
            # Category choice is the 2nd dimension (index 1), shape (1, 13)
            category_probs = distribution.distributions[1].probs[0].cpu().numpy()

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
        for i in range(NUM_DICE):
            die_onehot = obs[i * DICE_FACES : (i + 1) * DICE_FACES]
            if die_onehot.sum() > 0:
                dice_values.append(np.argmax(die_onehot))
        return len(dice_values) == NUM_DICE and len(set(dice_values)) == 1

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
