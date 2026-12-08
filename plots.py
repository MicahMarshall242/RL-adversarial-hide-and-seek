"""
Plots for a training run, read from the history file train() writes.

    python plots.py models/hider_qlearning_history.json                 # opens a window
    python plots.py models/hider_qlearning_history.json --save run.png  # writes an image instead
    python plots.py models/hider_qlearning_history.json --window 200 --bins 40

Top:     the learner's reward per training episode, with a rolling average over `--window` episodes.
Bottom:  heatmap of how often the learner chose each action, over training (episodes grouped into `--bins`
         columns; each column sums to 1). Training actions include exploration, so early columns look random.
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

from gridworld import ACTION_NAMES
from training import TrainingHistory

# Colors: one blue for the learner, gray ink for text and grid lines.
LINE_COLOR = "#257de0"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"


# =============================================================================
# Data
# =============================================================================
def load_history(path: str) -> TrainingHistory:
    with open(path) as file:
        history: TrainingHistory = json.load(file)
    if "episode_returns" not in history or "episode_action_counts" not in history:
        raise SystemExit(f"{path} has no per-episode data (it was written by an older training.py); retrain to plot it")
    if not history["episode_returns"]:
        raise SystemExit(f"{path} has no training episodes")
    return history


def rolling_average(values: list[float], window: int) -> npt.NDArray[np.float64]:
    """Mean of each `window` consecutive values (the first window - 1 episodes have no full window)."""
    window = max(1, min(window, len(values)))
    return np.convolve(np.asarray(values, dtype=np.float64), np.ones(window) / window, mode="valid")


def action_shares(action_counts: list[list[int]], bins: int) -> npt.NDArray[np.float64]:
    """(actions, bins) array: the fraction of the learner's actions that were each action, per group of episodes."""
    counts = np.asarray(action_counts, dtype=np.float64)                    # (episodes, actions)
    groups = np.array_split(counts, max(1, min(bins, len(counts))))         # consecutive groups of episodes
    totals = np.stack([group.sum(axis=0) for group in groups], axis=1)      # (actions, bins)
    return totals / np.maximum(totals.sum(axis=0, keepdims=True), 1.0)


# =============================================================================
# Plots
# =============================================================================
def style_axes(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SECONDARY_TEXT_COLOR)
    ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelcolor=TEXT_COLOR)


def plot_rolling_rewards(ax: Axes, history: TrainingHistory, window: int) -> None:
    returns = history["episode_returns"]
    episodes = np.arange(1, len(returns) + 1)
    averages = rolling_average(returns, window)
    window_used = len(returns) - len(averages) + 1

    ax.plot(episodes, returns, color=LINE_COLOR, alpha=0.2, linewidth=0.8, label="each episode")
    ax.plot(episodes[window_used - 1:], averages, color=LINE_COLOR, linewidth=2,
            label=f"rolling average ({window_used} episodes)")
    ax.axhline(0, color=SECONDARY_TEXT_COLOR, linewidth=0.8)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(1, len(returns))
    ax.set_xlabel("training episode", color=TEXT_COLOR)
    ax.set_ylabel("episode reward", color=TEXT_COLOR)
    ax.set_title("Reward per episode", color=TEXT_COLOR, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT_COLOR, loc="lower right")
    style_axes(ax)


def plot_action_heatmap(ax: Axes, history: TrainingHistory, bins: int) -> None:
    shares = action_shares(history["episode_action_counts"], bins)
    episode_count = len(history["episode_action_counts"])

    image = ax.imshow(shares, aspect="auto", cmap="Blues", vmin=0.0, vmax=float(shares.max()),
                      extent=(0.5, episode_count + 0.5, len(ACTION_NAMES) - 0.5, -0.5), interpolation="nearest")
    ax.set_yticks(range(len(ACTION_NAMES)), ACTION_NAMES)
    ax.set_xlabel("training episode", color=TEXT_COLOR)
    ax.set_title("Share of actions chosen (training, includes exploration)", color=TEXT_COLOR, loc="left")
    style_axes(ax)
    colorbar = ax.figure.colorbar(image, ax=ax, pad=0.01)
    colorbar.set_label("share of the learner's actions", color=TEXT_COLOR)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelcolor=TEXT_COLOR)


# =============================================================================
# Command line
# =============================================================================
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("history", help="a <role>_<algo>_history.json file from models/")
    parser.add_argument("--window", type=int, default=100, help="episodes in the rolling average")
    parser.add_argument("--bins", type=int, default=50, help="columns in the action heatmap")
    parser.add_argument("--save", metavar="IMAGE.png", help="write the figure to a file instead of opening a window")
    args = parser.parse_args(argv)

    history = load_history(args.history)
    figure, (reward_ax, action_ax) = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    figure.suptitle(f"{history['agent']} vs {history['opponent']}", color=TEXT_COLOR)
    plot_rolling_rewards(reward_ax, history, args.window)
    plot_action_heatmap(action_ax, history, args.bins)

    if args.save:
        figure.savefig(args.save, dpi=150)
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
