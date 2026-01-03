"""
Evaluation script for trained Yahtzee RL agent.
Runs games with human-readable output using rich formatting.
"""

import argparse
from pathlib import Path
from sb3_contrib import MaskablePPO
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track
import numpy as np

from src.yahtzee_env import YahtzeeEnv
from src.yahtzee_engine import (
    CATEGORIES,
    format_dice,
    calculate_upper_section_total,
    UPPER_SECTION_BONUS,
    decode_keep_action,
    decode_keep_action_sorted,
)


console = Console()


def format_scorecard_table(scorecard, upper_bonus_earned=False):
    """Format scorecard as a rich table."""
    table = Table(title="Scorecard", show_header=True, header_style="bold magenta")
    table.add_column("Category", style="cyan", width=20)
    table.add_column("Score", justify="right", style="green", width=10)

    # Upper section
    for action in range(32, 38):
        name = CATEGORIES[action]
        score = scorecard[action]
        score_str = "---" if score == -1 else str(score)
        table.add_row(name, score_str)

    # Upper section total and bonus
    upper_total = calculate_upper_section_total(scorecard)
    table.add_row("", "", style="dim")
    table.add_row("Upper Total", str(upper_total), style="bold")
    bonus_str = str(UPPER_SECTION_BONUS) if upper_bonus_earned else "0"
    table.add_row("Bonus (≥63)", bonus_str, style="bold yellow" if upper_bonus_earned else "dim")
    table.add_row("", "", style="dim")

    # Lower section
    for action in range(38, 45):
        name = CATEGORIES[action]
        score = scorecard[action]
        score_str = "---" if score == -1 else str(score)
        table.add_row(name, score_str)

    # Total
    total_score = sum(s for s in scorecard.values() if s >= 0)
    if upper_bonus_earned:
        total_score += UPPER_SECTION_BONUS
    table.add_row("", "", style="dim")
    table.add_row("TOTAL SCORE", str(total_score), style="bold green")

    return table


def format_action_description(action, dice, env):
    """Format a human-readable description of the action taken (sorted-dice based)."""
    if action >= 32:  # Scoring action
        category = CATEGORIES[action]
        score = env.scorecard[action]
        return f"[yellow]Scored in '{category}'[/yellow]: [green]{score} points[/green]"
    else:  # Re-roll action (based on sorted dice positions)
        # Sort the dice to understand the action
        sorted_dice = sorted(dice)
        # Decode which sorted positions to keep
        sorted_keep_mask = [(action >> i) & 1 == 1 for i in range(5)]
        kept_values = [sorted_dice[i] for i in range(5) if sorted_keep_mask[i]]
        reroll_values = [sorted_dice[i] for i in range(5) if not sorted_keep_mask[i]]

        if len(kept_values) == 5:
            return "[yellow]Kept all dice[/yellow]"
        elif len(kept_values) == 0:
            return "[yellow]Re-rolled all dice[/yellow]"
        else:
            return f"[yellow]Kept {kept_values}, Re-rolled {reroll_values}[/yellow]"


def play_game(model, env, game_num=1, verbose=True):
    """
    Play one game and return the final score.

    Args:
        model: Trained PPO model
        env: YahtzeeEnv instance
        game_num: Game number for display
        verbose: Whether to print detailed output

    Returns:
        final_score: The total score achieved
    """
    obs, info = env.reset()
    done = False
    step_count = 0

    if verbose:
        console.print(Panel(f"[bold cyan]Game {game_num}[/bold cyan]", expand=False))

    while not done:
        step_count += 1

        # Get current state
        dice = info["dice"].copy()
        roll_num = info["roll_counter"]

        if verbose:
            console.print(f"\n[bold]Turn {info['turns_completed'] + 1}/13, Roll {roll_num}/3[/bold]")
            console.print(f"Dice: {format_dice(dice)}")

        # Get action from model (with action masking)
        action, _states = model.predict(obs, deterministic=True, action_masks=env.action_masks())

        # Store dice before action (for display)
        dice_before = dice.copy()

        # Take action
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

        # Display action
        if verbose:
            action_desc = format_action_description(int(action), dice_before, env)
            console.print(action_desc)

            # If it was an invalid action, show the error
            if "invalid_action" in info:
                console.print(f"[bold red]INVALID ACTION: {info['invalid_action']}[/bold red]")
                console.print(f"[bold red]Game ended with penalty: {reward}[/bold red]")

    # Game finished
    final_score = info["total_score"]
    turns_completed = info["turns_completed"]

    if verbose:
        console.print("\n" + "=" * 60)
        console.print(format_scorecard_table(info["scorecard"], info["upper_bonus_earned"]))
        console.print("=" * 60)

        if turns_completed == 13:
            console.print(f"[bold green]Game completed! Final score: {final_score}[/bold green]")
        else:
            console.print(f"[bold red]Game ended early (turn {turns_completed}/13)[/bold red]")
            console.print(f"[bold red]Final score: {final_score}[/bold red]")

    return final_score, turns_completed


def evaluate(model_path, n_games=10, verbose=True):
    """
    Evaluate a trained model by playing multiple games.

    Args:
        model_path: Path to the trained model
        n_games: Number of games to play
        verbose: Whether to print detailed output for each game

    Returns:
        dict with evaluation statistics
    """
    # Load model
    console.print(f"[bold]Loading model from {model_path}...[/bold]")
    model = MaskablePPO.load(model_path)

    # Create environment
    env = YahtzeeEnv()

    # Play games
    scores = []
    turns_completed_list = []
    games_completed = 0

    for i in track(range(n_games), description="Playing games...") if not verbose else range(n_games):
        final_score, turns_completed = play_game(model, env, game_num=i + 1, verbose=verbose)
        scores.append(final_score)
        turns_completed_list.append(turns_completed)

        if turns_completed == 13:
            games_completed += 1

        if verbose:
            console.print("\n\n")

    # Compute statistics
    stats = {
        "mean_score": np.mean(scores),
        "std_score": np.std(scores),
        "min_score": np.min(scores),
        "max_score": np.max(scores),
        "median_score": np.median(scores),
        "completion_rate": games_completed / n_games,
        "mean_turns_completed": np.mean(turns_completed_list),
    }

    # Display summary
    console.print("\n" + "=" * 60)
    console.print(Panel("[bold cyan]Evaluation Summary[/bold cyan]", expand=False))
    console.print(f"Games played: {n_games}")
    console.print(f"Games completed: {games_completed}/{n_games} ({stats['completion_rate']:.1%})")
    console.print(f"Mean score: {stats['mean_score']:.1f} ± {stats['std_score']:.1f}")
    console.print(f"Min score: {stats['min_score']:.0f}")
    console.print(f"Max score: {stats['max_score']:.0f}")
    console.print(f"Median score: {stats['median_score']:.1f}")
    console.print(f"Mean turns completed: {stats['mean_turns_completed']:.1f}/13")
    console.print("=" * 60)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Yahtzee RL agent")
    parser.add_argument("model_path", type=str, help="Path to trained model")
    parser.add_argument("--n-games", type=int, default=10, help="Number of games to play")
    parser.add_argument("--quiet", action="store_true", help="Only show summary, not individual games")

    args = parser.parse_args()

    # Check if model exists
    if not Path(args.model_path).exists() and not Path(f"{args.model_path}.zip").exists():
        console.print(f"[bold red]Error: Model not found at {args.model_path}[/bold red]")
        return

    evaluate(args.model_path, n_games=args.n_games, verbose=not args.quiet)


if __name__ == "__main__":
    main()
