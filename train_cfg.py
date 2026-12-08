#!/usr/bin/env python3
"""
Master training file: every agent is trained from here. Set the values in the MODIFIABLE section, then run
this file (python train_cfg.py, or the Run button in your editor). It trains the agent, then saves to models/:

    <model>_<role>_g<gamma>_d<decay_rate>_n<n_steps>_e<episodes>.pkl      final model (no _n part for Q-learning)
    ..._best.pkl, ..._history.json, ..._plot.png                            best model, history, plots

e.g. models/dqn_hider_g0.99_d0.995_n1_e5000.pkl, so runs with different settings never overwrite each other.
To keep training a saved model, set LOAD_MODEL: it trains num_episodes more with the model's own settings, and the
new files count all its episodes (resuming that example for 5000 more saves ..._e10000.pkl).
Everything below the MODIFIABLE section stays fixed so results are comparable between runs. A setting the
chosen agent does not take is skipped (the run prints which were applied and which were skipped).
"""
from __future__ import annotations

import inspect
import os
import re
from typing import Any

import matplotlib.pyplot as plt

from agents.AgentBase import AgentBase, load_agent
from gridworld import HIDER, SEEKER, GridConfig, HideSeekEnv, Observation, StepInfo
from plots import make_figure
from train import agent_class_from_file
from training import make_opponent, train

# =============================================================================
# MODIFIABLE: change these between runs
# =============================================================================
LOAD_MODEL = ""                  # a saved model to keep training, e.g. "models/dqn_hider_g0.99_d0.995_n1_e5000.pkl".
                                 # It keeps its own settings and environment, so AGENT, gamma, decay_rate, n_steps
                                 # and the FIXED section are ignored. "" = a new agent built from the settings below.
AGENT = "qlearning_hider"        # one of AGENT_FILES below
gamma = 0.999                     # discount factor
decay_rate = 0.999              # epsilon is multiplied by this after every episode (DQN ~0.995)
n_steps = 1                      # n-step returns, DQN only (1 = ordinary one-step)
num_episodes = 10000            # training episodes (when resuming: episodes to add)

# =============================================================================
# FIXED: keep these the same so runs stay comparable
# =============================================================================
AGENT_FILES = {
    "qlearning_hider":  "agents/hiders/QLearningHider.py",
    "dqn_hider":        "agents/hiders/DQNHider.py",
    "qlearning_seeker": "agents/seekers/qlearning_seeker.py",
    "dqn_seeker":       "agents/seekers/dqn_seeker.py",
    "ddqn_seeker":      "agents/seekers/ddqn_seeker.py",
}

# --- Every agent ---
alpha = 0.001                    # learning rate (Q-learning ~0.1-0.2, DQN ~0.001)
epsilon = 1.0                    # starting exploration rate
epsilon_min = 0.00               # exploration never drops below this

# --- Seekers ---
restrict_leap = True             # only allow a leap when the hider is lined up ahead
chase_bonus = 0.3                # training bonus for each cell closer to the hider while it is in view (0 = off)

# --- DQN: network and replay buffer ---
hidden_size = 128                # neurons in each hidden layer
buffer_size = 50_000             # replay buffer capacity
batch_size = 64                  # transitions per gradient step
learning_starts = 1_000          # transitions collected before learning starts
train_every = 2                  # one gradient step per this many environment steps
target_update_every = 250        # gradient steps between target network syncs

# --- DQN: extras ---
stack_size = 3                   # recent observations stacked as the network input
shaping_weight = 2.0             # energy reward shaping strength (0 = off)
explore_bonus = 0.02             # training bonus for each new cell visited
sight_bonus = 0.5                # training bonus for first seeing the opponent

# Every hyperparameter above, by name; each agent gets only the ones its __init__ takes.
HYPERPARAMETERS: dict[str, Any] = {
    "gamma": gamma, "epsilon_decay": decay_rate, "n_steps": n_steps,
    "alpha": alpha, "epsilon": epsilon, "epsilon_min": epsilon_min,
    "restrict_leap": restrict_leap, "chase_bonus": chase_bonus,
    "hidden_size": hidden_size, "buffer_size": buffer_size, "batch_size": batch_size,
    "learning_starts": learning_starts, "train_every": train_every, "target_update_every": target_update_every,
    "stack_size": stack_size, "shaping_weight": shaping_weight,
    "explore_bonus": explore_bonus, "sight_bonus": sight_bonus,
}

# Agents that call a setting by another name: the name above -> the other names it is passed as.
ALIASES = {
    "n_steps": ["n_step"],
    "hidden_size": ["hidden"],
    "learning_starts": ["warmup"],
    "target_update_every": ["target_every"],
}


# =============================================================================
# Training
# =============================================================================
class Training:
    opponent = "astar"           # "astar", "random", or a saved model of the other role, e.g. "models/seeker_dqn.pkl"
    seed = 0                     # seeds the learner and the opponent
    fixed_map = True             # True: every episode uses the one map Environment.seed generates
    log_every = 100              # print rolling statistics every this many episodes
    eval_every = 500             # evaluate on the fixed evaluation maps every this many episodes
    eval_episodes = 100          # episodes per evaluation
    eval_seed = 100_000          # first evaluation map seed


# =============================================================================
# Environment (every GridConfig field)
# =============================================================================
class Environment:
    # --- map layout ---
    size = 20                    # grid is size x size cells
    wall_density = 0.15          # fraction of cells that are walls
    wall_glob = 0.5              # 0 = scattered cells, 1 = a few big blobs
    ice_density = 0.10           # fraction of cells that are ice
    ice_glob = 0.5               # clumping of ice, like wall_glob
    # --- food ---
    food_ratio = 0.05            # fraction of cells that start with food
    food_respawn = 25            # steps until an eaten cell regrows
    # --- energy ---
    max_energy = 10
    energy_interval = 10         # active steps until 1 energy is lost (waiting is free)
    special_cost = 2             # energy spent on a trap or a leap
    # --- movement ---
    trap_stall = 3               # steps frozen after stepping on a trap
    trap_consumed = True         # a trap disappears once triggered
    ice_slip = 0.3               # chance of slipping when moving off ice
    leap_dist = 3                # cells covered by the seeker's leap
    special_prob = {HIDER: 1.0, SEEKER: 1.0}     # chance each agent has its special this episode
    # --- observability ---
    view_range = {HIDER: 3, SEEKER: 3}           # view radius (3 = a 7x7 window)
    # --- episode ---
    max_steps = 200              # episode length
    min_spawn_dist = None        # min distance between agents at reset (None = size // 2)
    # --- rewards ---
    catch_reward = 10.0          # seeker +, hider -
    timeout_penalty = 10.0       # seeker - when the hider survives to max_steps
    survive_reward = 0.1         # hider + per step survived
    eat_scale = 1.0              # eat reward = eat_scale / (1 + energy)
    empty_eat_penalty = 0.1      # eating on a non-food cell
    seed = 0                     # map seed (the fixed map when fixed_map is True; None = random maps)


# =============================================================================
# Plots shown after training
# =============================================================================
class Plots:
    window = 50                  # episodes in the rolling reward average
    bins = 50                    # columns in the action heatmap


# =============================================================================
# Running it (no need to edit below)
# =============================================================================
class FixedMapEnv(HideSeekEnv):
    """Every episode starts from the same map: the one cfg.seed generates."""

    def reset(self, seed: int | None = None,
              options: dict[str, object] | None = None) -> tuple[dict[str, Observation], dict[str, StepInfo]]:
        return super().reset(seed=self.cfg.seed, options=options)


def settings(section: type) -> dict[str, Any]:
    """A section's settings as a dict (its name = value lines)."""
    return {name: value for name, value in vars(section).items() if not name.startswith("_")}


def hyperparameters_for(agent_class: type) -> dict[str, Any]:
    """The hyperparameters the agent's __init__ takes (under an alias if that is the name it uses)."""
    accepted = set(inspect.signature(agent_class).parameters) - {"role", "seed", "config"}
    applied: dict[str, Any] = {}
    skipped: list[str] = []
    for name, value in HYPERPARAMETERS.items():
        matches = [option for option in [name, *ALIASES.get(name, [])] if option in accepted]
        if matches:
            applied[matches[0]] = value
        else:
            skipped.append(name)

    print(f"{agent_class.__name__}: applied {applied}")
    if skipped:
        print(f"  skipped (not taken by this agent): {', '.join(skipped)}")
    return applied


def run_name(learner: AgentBase, total_episodes: int) -> str:
    """<model>_<role>_g<gamma>_d<decay>_n<n_steps>_e<total episodes>, from the agent's own settings, e.g.
    dqn_hider_g0.99_d0.995_n1_e5000. The n part is left out for agents without n-step returns (Q-learning)."""
    settings_used = learner.hyperparameters
    model = learner.algo or type(learner).__name__
    n_value = next((settings_used[option] for option in ["n_steps", *ALIASES["n_steps"]] if option in settings_used),
                   None)
    n_part = f"_n{n_value}" if n_value is not None else ""
    return (f"{model}_{learner.role}_g{settings_used.get('gamma')}_d{settings_used.get('epsilon_decay')}"
            f"{n_part}_e{total_episodes}")


def load_learner() -> AgentBase:
    """The saved agent in LOAD_MODEL, ready to keep training with its own settings."""
    learner = load_agent(LOAD_MODEL, training=True)
    if learner.episodes_trained == 0:                  # saved before episodes were counted: read _e<N> from the name
        match = re.search(r"_e(\d+)(_best)?\.pkl$", LOAD_MODEL)
        if match:
            learner.episodes_trained = int(match.group(1))
            print(f"note: {LOAD_MODEL} has no episode count; taking {learner.episodes_trained} from its name")
    print(f"resuming {LOAD_MODEL} ({learner.episodes_trained} episodes so far) with its own settings: "
          f"{learner.hyperparameters}")
    return learner


def main() -> None:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # run from the repo root, wherever it was started

    # --- The learner: a saved one to keep training, or a new one from the settings above ---
    if LOAD_MODEL:
        learner = load_learner()
    else:
        if AGENT not in AGENT_FILES:
            raise SystemExit(f"AGENT = {AGENT!r} is not one of {', '.join(AGENT_FILES)}")
        agent_class = agent_class_from_file(AGENT_FILES[AGENT])
        config = GridConfig(**settings(Environment))
        learner = agent_class(seed=Training.seed, config=config, **hyperparameters_for(agent_class))

    # --- The environment (the learner's own rules) and the opponent ---
    env = FixedMapEnv(learner.config) if Training.fixed_map else HideSeekEnv(learner.config)
    opponent = make_opponent(Training.opponent, role=learner.opponent_role, env=env, seed=Training.seed + 1)

    name = run_name(learner, learner.episodes_trained + num_episodes)
    history = train(learner, opponent, env, episodes=num_episodes, log_every=Training.log_every,
                    eval_every=Training.eval_every, eval_episodes=Training.eval_episodes,
                    eval_seed=Training.eval_seed, name=name)

    figure = make_figure(history, Plots.window, Plots.bins)
    plot_path = os.path.join("models", f"{name}_plot.png")
    figure.savefig(plot_path, dpi=150)
    print(f"saved {plot_path}")
    plt.show()


if __name__ == "__main__":
    main()
