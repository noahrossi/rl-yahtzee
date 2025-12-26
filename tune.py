"""
Hyperparameter tuning script for Yahtzee RL agent using Optuna.
"""

import argparse
import json
import traceback
from pathlib import Path
from typing import Any, Dict

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from eval import evaluate
from train import train

# Initialize Rich console for beautiful output
console = Console()


def objective(trial: optuna.Trial, config: Dict[str, Any]) -> float:
    """
    Optuna objective function for hyperparameter optimization.

    Args:
        trial: Optuna trial object
        config: Configuration dict containing timesteps, save paths, etc.

    Returns:
        Mean score from evaluation (to be maximized)
    """
    # 1. Suggest hyperparameters with constraint enforcement
    # Suggest n_steps first (needed for batch_size constraint)
    n_steps = trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096, 8192])

    # Filter batch_size options to ensure batch_size <= n_steps
    valid_batch_sizes = [bs for bs in [32, 64, 128, 256, 512] if bs <= n_steps]
    batch_size = trial.suggest_categorical("batch_size", valid_batch_sizes)

    # Suggest other hyperparameters
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    gamma = trial.suggest_float("gamma", 0.95, 1.0)
    ent_coef = trial.suggest_float("ent_coef", 1e-4, 0.1, log=True)
    gae_lambda = trial.suggest_float("gae_lambda", 0.2, 0.99)
    invalid_move_penalty = trial.suggest_float("invalid_move_penalty", -1000.0, 0)

    # Network architecture hyperparameters
    features_dim = trial.suggest_categorical("features_dim", [64, 128, 256])
    net_arch_layers = trial.suggest_categorical("net_arch_layers", [2, 3])
    net_arch_dim = trial.suggest_categorical("net_arch_dim", [128, 256, 512])

    # 2. Create unique save path for this trial
    trial_save_path = f"{config['base_save_path']}/trial_{trial.number}"
    Path(trial_save_path).mkdir(parents=True, exist_ok=True)

    # Log trial info
    console.print(
        f"[cyan]Trial {trial.number}[/cyan] | "
        f"lr={learning_rate:.6f} | "
        f"bs={batch_size} | "
        f"steps={n_steps} | "
        f"arch={features_dim}-{net_arch_layers}x{net_arch_dim}"
    )

    # 3. Train model with suggested hyperparameters
    try:
        model = train(
            total_timesteps=config["timesteps_per_trial"],
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_steps=n_steps,
            gamma=gamma,
            ent_coef=ent_coef,
            gae_lambda=gae_lambda,
            invalid_move_penalty=invalid_move_penalty,
            n_envs=10,  # Fixed, not tuned
            wandb_project=config.get("wandb_project"),
            save_path=trial_save_path,
            seed=config["seed"] + trial.number,
            features_dim=features_dim,
            net_arch_layers=net_arch_layers,
            net_arch_dim=net_arch_dim,
            trial=trial,  # Enable pruning
        )
    except optuna.TrialPruned:
        console.print(f"[yellow]Trial {trial.number} pruned[/yellow]")
        raise  # Re-raise for Optuna to handle
    except Exception as e:
        console.print(
            f"[bold red]Trial {trial.number} failed during training:[/bold red]"
        )
        console.print(f"[red]{type(e).__name__}: {str(e)}[/red]")
        console.print(f"[red]{traceback.format_exc()}[/red]")
        return -1000.0  # Return worst possible score

    # 4. Evaluate the trained model
    model_path = f"{trial_save_path}/final_model"
    try:
        stats = evaluate(
            model_path=model_path, n_games=config["eval_games"], verbose=False
        )
        mean_score = float(stats["mean_score"])

        # 5. Log additional metrics to trial (convert NumPy types to Python types)
        trial.set_user_attr("completion_rate", float(stats["completion_rate"]))
        trial.set_user_attr("std_score", float(stats["std_score"]))
        trial.set_user_attr("max_score", float(stats["max_score"]))

        console.print(
            f"[green]Trial {trial.number} completed[/green] | "
            f"Mean score: {mean_score:.2f} | "
            f"Completion rate: {stats['completion_rate']:.1%}"
        )

        return mean_score

    except Exception as e:
        console.print(
            f"[bold red]Trial {trial.number} failed during evaluation:[/bold red]"
        )
        console.print(f"[red]{type(e).__name__}: {str(e)}[/red]")
        console.print(f"[red]Model path attempted: {model_path}[/red]")
        console.print(f"[red]{traceback.format_exc()}[/red]")
        return -1000.0


def save_study_results(study: optuna.Study, config: Dict[str, Any]):
    """Save study results to files."""
    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save best hyperparameters
    best_params_path = results_dir / "best_hyperparameters.json"
    best_trial = study.best_trial

    results = {
        "best_trial_number": best_trial.number,
        "best_mean_score": best_trial.value,
        "completion_rate": best_trial.user_attrs.get("completion_rate"),
        "std_score": best_trial.user_attrs.get("std_score"),
        "max_score": best_trial.user_attrs.get("max_score"),
        "hyperparameters": best_trial.params,
        "study_name": config["study_name"],
        "total_trials": len(study.trials),
    }

    with open(best_params_path, "w") as f:
        json.dump(results, f, indent=2)

    console.print(f"[green]Best hyperparameters saved to {best_params_path}[/green]")

    # Save all trials to CSV
    trials_df = study.trials_dataframe()
    trials_csv_path = results_dir / "all_trials.csv"
    trials_df.to_csv(trials_csv_path, index=False)

    console.print(f"[green]All trials saved to {trials_csv_path}[/green]")


def print_study_summary(study: optuna.Study):
    """Print formatted summary of tuning results."""
    # Summary statistics table
    table = Table(title="Tuning Results Summary", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Trials", str(len(study.trials)))
    table.add_row("Best Trial", str(study.best_trial.number))
    table.add_row("Best Mean Score", f"{study.best_value:.2f}")
    table.add_row(
        "Completion Rate",
        f"{study.best_trial.user_attrs.get('completion_rate', 0):.1%}",
    )

    console.print("\n")
    console.print(table)

    # Best hyperparameters table
    params_table = Table(title="Best Hyperparameters", show_header=True)
    params_table.add_column("Parameter", style="cyan")
    params_table.add_column("Value", style="yellow")

    for param, value in study.best_params.items():
        if isinstance(value, float):
            params_table.add_row(param, f"{value:.6f}")
        else:
            params_table.add_row(param, str(value))

    console.print(params_table)


def create_visualizations(study: optuna.Study, config: Dict[str, Any]):
    """Generate and save Optuna visualization plots."""
    import optuna.visualization as vis

    plots_dir = Path(config["results_dir"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    console.print("[cyan]Generating visualizations...[/cyan]")

    # Optimization history
    fig = vis.plot_optimization_history(study)
    fig.write_html(plots_dir / "optimization_history.html")

    # Parameter importances
    try:
        fig = vis.plot_param_importances(study)
        fig.write_html(plots_dir / "param_importances.html")
    except Exception:
        console.print(
            "[yellow]Skipping parameter importances (need more trials)[/yellow]"
        )

    # Parallel coordinate plot
    fig = vis.plot_parallel_coordinate(study)
    fig.write_html(plots_dir / "parallel_coordinate.html")

    # Slice plot (individual parameter effects)
    fig = vis.plot_slice(study)
    fig.write_html(plots_dir / "slice_plot.html")

    # Contour plot (parameter interactions)
    try:
        fig = vis.plot_contour(study)
        fig.write_html(plots_dir / "contour_plot.html")
    except Exception:
        console.print("[yellow]Skipping contour plot (need more trials)[/yellow]")

    console.print(f"[green]Visualizations saved to {plots_dir}[/green]")


def run_tuning(config: Dict[str, Any]):
    """Run the hyperparameter tuning study."""
    console.print(
        Panel(
            f"[bold cyan]Starting Optuna Study: {config['study_name']}[/bold cyan]\n"
            f"Trials: {config['n_trials']}\n"
            f"Timesteps per trial: {config['timesteps_per_trial']:,}\n"
            f"Evaluation games: {config['eval_games']}\n"
            f"Database: {config['study_name']}.db",
            title="Hyperparameter Tuning",
        )
    )

    # Create sampler
    sampler = TPESampler(
        seed=config["seed"],
        n_startup_trials=10,  # Random sampling for first 10 trials
        multivariate=True,  # Consider parameter interactions
    )

    # Create pruner
    pruner = MedianPruner(
        n_startup_trials=5,  # No pruning for first 5 trials
        n_warmup_steps=1,  # Start pruning after 1 checkpoints
    )

    # Create or load study
    storage = f"sqlite:///{config['study_name']}.db"
    study = optuna.create_study(
        study_name=config["study_name"],
        storage=storage,
        direction="maximize",  # Maximize mean score
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,  # Resume if interrupted
    )

    # Set study attributes
    study.set_user_attr("timesteps_per_trial", config["timesteps_per_trial"])
    study.set_user_attr("eval_games", config["eval_games"])
    study.set_user_attr("seed", config["seed"])

    # Run optimization
    study.optimize(
        lambda trial: objective(trial, config),
        n_trials=config["n_trials"],
        show_progress_bar=True,
    )

    # Save results
    save_study_results(study, config)

    # Generate visualizations
    if config["generate_plots"]:
        create_visualizations(study, config)

    return study


def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter tuning for Yahtzee RL agent using Optuna",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Study configuration
    parser.add_argument(
        "--study-name",
        type=str,
        default="yahtzee-ppo-tuning",
        help="Name of the Optuna study",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Number of trials to run",
    )
    parser.add_argument(
        "--timesteps-per-trial",
        type=int,
        default=500_000,
        help="Training timesteps per trial",
    )
    parser.add_argument(
        "--eval-games",
        type=int,
        default=50,
        help="Number of games to evaluate each trial",
    )

    # Storage and output
    parser.add_argument(
        "--results-dir",
        type=str,
        default="tuning_results",
        help="Directory to save results and plots",
    )
    parser.add_argument(
        "--base-save-path",
        type=str,
        default="models/tuning",
        help="Base directory for saving trial models",
    )

    # WandB integration
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="yahtzee-rl-tuning",
        help="WandB project name for tuning runs",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable WandB logging",
    )

    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    # Visualization
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating visualization plots",
    )

    args = parser.parse_args()

    # Build config dict
    config = {
        "study_name": args.study_name,
        "n_trials": args.n_trials,
        "timesteps_per_trial": args.timesteps_per_trial,
        "eval_games": args.eval_games,
        "results_dir": args.results_dir,
        "base_save_path": args.base_save_path,
        "wandb_project": args.wandb_project if not args.no_wandb else None,
        "seed": args.seed,
        "generate_plots": not args.no_plots,
    }

    # Run tuning
    study = run_tuning(config)

    # Print summary
    print_study_summary(study)


if __name__ == "__main__":
    main()
