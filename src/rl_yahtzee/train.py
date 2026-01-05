"""
Training script for Yahtzee RL agent using PPO and WandB.
"""

import argparse
from typing import Optional

import optuna
import torch as th
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from wandb.integration.sb3 import WandbCallback

import wandb
from rl_yahtzee.callbacks import (
    YahtzeeMetricsCallback,
    ProfilingCallback,
    OptunaPruningCallback,
    ScenarioEvalCallback,
    RolloutYahtzeeCounter,
)
from rl_yahtzee.dual_head_policy import DualHeadMaskablePolicy
from rl_yahtzee.feature_extractor import YahtzeeFeatureExtractor
from rl_yahtzee.yahtzee_env import YahtzeeEnv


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
