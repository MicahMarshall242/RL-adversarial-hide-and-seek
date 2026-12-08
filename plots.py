"""
Plots for a training run, read from the history file train() writes.

    python plots.py models/hider_qlearning_history.json                 # opens a window
    python plots.py models/hider_qlearning_history.json --save run.png  # writes an image instead
    python plots.py models/hider_qlearning_history.json --window 200 --bins 40

Top:     the learner's reward per training episode, with a rolling average over `--window` episodes.
Middle:  heatmap of how often the learner chose each action, over training (episodes grouped into `--bins`
         columns; each column sums to 1). Training actions include exploration, so early columns look random.
Bottom:  how the training episodes ended (caught, hider starved, seeker starved, timeout), as the share of each
         logging interval (log_every episodes, e.g. 100; neighbouring intervals are merged when there are many).
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from gridworld import ACTION_NAMES
from training import TrainingHistory

# Colors: one blue for the learner, gray ink for text and grid lines.
LINE_COLOR = "#257de0"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
ZERO_COLOR = "#999999"
SURFACE_COLOR = "#ffffff"

# How an episode can end (the history's outcome names), in stacking order from the bottom, with fixed colors.
OUTCOMES = [
    ("caught", "caught", "#257de0"),
    ("hider_starved", "hider starved", "#f47230"),
    ("seeker_starved", "seeker starved", "#00b894"),
    ("timeout", "timeout (hider evaded)", "#f2a600"),
]
MAX_OUTCOME_BARS = 60        # more logging intervals than this are merged into wider bars, so bars stay readable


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
    """Average of the last `window` episodes, one value per episode (early episodes average what exists so far)."""
    data = np.asarray(values, dtype=np.float64)
    window = max(1, min(window, len(data)))
    running_total = np.cumsum(np.insert(data, 0, 0.0))
    starts = np.maximum(np.arange(1, len(data) + 1) - window, 0)
    return (running_total[1:] - running_total[starts]) / (np.arange(1, len(data) + 1) - starts)


def action_shares(action_counts: list[list[int]], bins: int) -> npt.NDArray[np.float64]:
    """(actions, bins) array: the fraction of the learner's actions that were each action, per group of episodes."""
    counts = np.asarray(action_counts, dtype=np.float64)                    # (episodes, actions)
    groups = np.array_split(counts, max(1, min(bins, len(counts))))         # consecutive groups of episodes
    totals = np.stack([group.sum(axis=0) for group in groups], axis=1)      # (actions, bins)
    return totals / np.maximum(totals.sum(axis=0, keepdims=True), 1.0)


def outcome_shares(history: TrainingHistory,
                   max_bars: int = MAX_OUTCOME_BARS) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64],
                                                           npt.NDArray[np.float64]]:
    """From the training log: (last episode of each bar, episodes in each bar, (outcomes, bars) shares).
    Each log entry covers the log_every episodes before it; consecutive entries are summed when there are more
    than max_bars of them."""
    log = history["train_log"]
    group_size = max(1, math.ceil(len(log) / max_bars))
    ends, sizes, shares = [], [], []
    for start in range(0, len(log), group_size):
        group = log[start:start + group_size]
        counts = np.array([sum(entry["outcomes"].get(name, 0) for entry in group) for name, _, _ in OUTCOMES],
                          dtype=np.float64)
        ends.append(group[-1]["episode"])
        sizes.append(sum(entry["episodes"] for entry in group))
        shares.append(counts / max(counts.sum(), 1.0))
    return np.array(ends, dtype=np.float64), np.array(sizes, dtype=np.float64), np.array(shares).T


# =============================================================================
# Plots
# =============================================================================
def style_axes(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SECONDARY_TEXT_COLOR)
    ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def plot_rolling_rewards(ax: Axes, history: TrainingHistory, window: int) -> None:
    returns = np.asarray(history["episode_returns"], dtype=np.float64)
    episodes = np.arange(1, len(returns) + 1)
    averages = rolling_average(history["episode_returns"], window)
    window_used = min(max(1, window), len(returns))

    # Single episodes are very noisy, so they are drawn as faint dots behind the average.
    ax.scatter(episodes, returns, s=6, color=LINE_COLOR, alpha=0.18, linewidths=0, zorder=2)
    ax.plot(episodes, averages, color=LINE_COLOR, linewidth=2.5, solid_capstyle="round", zorder=3)
    ax.axhline(0, color=ZERO_COLOR, linewidth=1, linestyle=(0, (4, 3)), zorder=1)

    # Label the end of the line with its value instead of using a legend.
    ax.annotate(f"{averages[-1]:.1f}", (episodes[-1], averages[-1]), xytext=(8, 0), textcoords="offset points",
                color=LINE_COLOR, fontsize=11, fontweight="bold", va="center", annotation_clip=False)
    ax.scatter([episodes[-1]], [averages[-1]], s=40, color=LINE_COLOR, zorder=4, clip_on=False)

    # Fit the view to the average and the bulk of the episodes (not to the rare extremes).
    low, high = np.percentile(returns, [1, 99])
    low, high = min(low, averages.min(), 0.0), max(high, averages.max(), 0.0)
    margin = 0.08 * (high - low or 1.0)
    ax.set_ylim(low - margin, high + margin)
    ax.set_xlim(1, len(returns))
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("training episode", color=TEXT_COLOR)
    ax.set_ylabel("episode reward", color=TEXT_COLOR)
    ax.set_title(f"Reward per episode  (line: average of the last {window_used} episodes, dots: single episodes)",
                 color=TEXT_COLOR, loc="left", fontsize=12)
    style_axes(ax)


def plot_action_heatmap(ax: Axes, history: TrainingHistory, bins: int) -> None:
    shares = action_shares(history["episode_action_counts"], bins)
    episode_count = len(history["episode_action_counts"])

    image = ax.imshow(shares, aspect="auto", cmap="Blues", vmin=0.0, vmax=float(shares.max()),
                      extent=(0.5, episode_count + 0.5, len(ACTION_NAMES) - 0.5, -0.5), interpolation="nearest")
    ax.set_yticks(range(len(ACTION_NAMES)), ACTION_NAMES)
    ax.set_xlabel("training episode", color=TEXT_COLOR)
    ax.set_title("Share of actions chosen  (includes exploration, so early columns look random)",
                 color=TEXT_COLOR, loc="left", fontsize=12)
    style_axes(ax)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)

    # Percent colorbar, one label per tick.
    colorbar = ax.figure.colorbar(image, ax=ax, pad=0.01, format=FuncFormatter(lambda value, _: f"{value:.0%}"))
    colorbar.set_label("share of the learner's actions", color=TEXT_COLOR)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelcolor=TEXT_COLOR, labelsize=10)


def plot_outcomes(ax: Axes, history: TrainingHistory) -> None:
    """Stacked bars: the share of each interval's training episodes that ended each way."""
    if not history["train_log"]:
        ax.set_axis_off()
        ax.set_title("How episodes ended: no training log (log_every was 0)", color=TEXT_COLOR, loc="left")
        return
    ends, sizes, shares = outcome_shares(history)
    centers = ends - sizes / 2 + 0.5

    # Stacked segments, separated by a thin gap in the surface color.
    bottoms = np.zeros(len(ends))
    for (_, label, color), row in zip(OUTCOMES, shares):
        ax.bar(centers, row, width=sizes, bottom=bottoms, color=color, label=label,
               edgecolor=SURFACE_COLOR, linewidth=1.0, zorder=2)
        bottoms += row

    # Direct labels: the last interval's share of each outcome, beside its segment (small ones are skipped).
    last_bottom = 0.0
    for (_, label, _), share in zip(OUTCOMES, shares[:, -1]):
        if share >= 0.05:
            ax.annotate(f"{label.split(' (')[0]} {share:.0%}", (ends[-1] + 0.5, last_bottom + share / 2), xytext=(6, 0),
                        textcoords="offset points", color=TEXT_COLOR, fontsize=10, va="center",
                        annotation_clip=False)
        last_bottom += float(share)

    interval = int(sizes[0]) if len(sizes) else 0
    ax.set_xlim(0.5, ends[-1] + 0.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("training episode", color=TEXT_COLOR)
    ax.set_ylabel("share of episodes", color=TEXT_COLOR)
    ax.set_title(f"How episodes ended  (per {interval:,} training episodes)", color=TEXT_COLOR, loc="left",
                 fontsize=12, pad=26)
    legend = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=len(OUTCOMES), frameon=False,
                       fontsize=10, handlelength=1.0, handleheight=1.0, borderaxespad=0)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)
    style_axes(ax)


def make_figure(history: TrainingHistory, window: int, bins: int) -> Figure:
    """All three plots in one figure: rolling rewards, the action heatmap, and how episodes ended."""
    figure, (reward_ax, action_ax, outcome_ax) = plt.subplots(3, 1, figsize=(12, 13), constrained_layout=True,
                                                              gridspec_kw={"height_ratios": [3, 2, 2.2]})
    figure.suptitle(f"{history['agent']} vs {history['opponent']}", color=TEXT_COLOR, fontsize=15,
                    fontweight="bold", x=0.01, ha="left")
    plot_rolling_rewards(reward_ax, history, window)
    plot_action_heatmap(action_ax, history, bins)
    plot_outcomes(outcome_ax, history)
    return figure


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

    figure = make_figure(load_history(args.history), args.window, args.bins)
    if args.save:
        figure.savefig(args.save, dpi=150)
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()