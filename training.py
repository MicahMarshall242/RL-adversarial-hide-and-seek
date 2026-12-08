"""
Training and evaluation for any AgentBase learner (hider or seeker).

    from training import make_opponent, train
    from agents.hiders.QLearningHider import QLearningHider
    from gridworld import GridConfig, HideSeekEnv

    env = HideSeekEnv(GridConfig(size=20, seed=0))
    learner = QLearningHider(seed=0, config=env.cfg, gamma=0.95)
    opponent = make_opponent("random", role="seeker", env=env, seed=1)
    history = train(learner, opponent, env, episodes=5000)

Files written to models/:
    <role>_<algo>.pkl              final model
    <role>_<algo>_best.pkl         model with the best evaluation win rate
    <role>_<algo>_history.json     configs + training / evaluation statistics (plot with plots.py)

"Win" is from the learner's point of view: the seeker wins when the hider is caught or starves,
the hider wins otherwise (survives to the time limit, or the seeker starves).
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NotRequired, TypedDict

import numpy as np

from agents.AgentBase import MODEL_DIR, AgentBase, load_agent
from agents.BaselineAgents import AStarHider, AStarSeeker, RandomAgent
from gridworld import ACTION_NAMES, HIDER, SEEKER, HideSeekEnv, StepInfo


# =============================================================================
# Result types
# =============================================================================
@dataclass
class EpisodeResult:
    outcome: str                    # "caught", "hider_starved", "seeker_starved" or "timeout"
    hider_lost: bool
    steps: int
    returns: dict[str, float] = field(default_factory=dict)   # role -> total reward this episode
    action_counts: dict[str, list[int]] = field(default_factory=dict)   # role -> times each action was chosen

    def won_by(self, role: str) -> bool:
        return self.hider_lost if role == SEEKER else not self.hider_lost


class Summary(TypedDict):
    """Statistics over a batch of episodes, from the learner's point of view."""
    episodes: int
    win_rate: float
    avg_return: float
    avg_steps: float
    outcomes: dict[str, int]        # outcome -> number of episodes


class TrainLogEntry(Summary):
    """Rolling statistics over the last `log_every` training episodes."""
    episode: int
    seconds: float                  # wall-clock time since training started


class EvaluationEntry(Summary):
    """Eval-mode statistics on the fixed evaluation maps."""
    episode: int


class TrainingSettings(TypedDict):
    episodes: int
    log_every: int
    eval_every: int
    eval_episodes: int
    eval_seed: int


class TrainingHistory(TypedDict):
    """Everything train() records; written to <role>_<algo>_history.json."""
    agent: str
    opponent: str
    hyperparameters: dict[str, object]
    env_config: dict[str, object]
    training: TrainingSettings
    train_log: list[TrainLogEntry]
    evaluations: list[EvaluationEntry]
    episode_returns: list[float]                # the learner's total reward in each training episode
    episode_action_counts: list[list[int]]      # per training episode: times the learner chose each action
    final_model: str
    best_model: str | None
    seconds: NotRequired[float]


# =============================================================================
# Running episodes
# =============================================================================
def run_episode(env: HideSeekEnv, agents: dict[str, AgentBase], seed: int | None = None) -> EpisodeResult:
    """Play one episode. `agents` maps role -> agent. A learner in training mode learns during this call."""
    observations, _ = env.reset(seed=seed)
    for agent in agents.values():
        agent.reset()

    returns: dict[str, float] = {role: 0.0 for role in agents}
    action_counts: dict[str, list[int]] = {role: [0] * len(ACTION_NAMES) for role in agents}
    infos: dict[str, StepInfo] = {}
    while env.agents:
        actions = {role: agent.choose_action(observations[role]) for role, agent in agents.items()}
        next_observations, rewards, _, _, infos = env.step(actions)
        done = not env.agents                       # the step that ended the episode
        for role, agent in agents.items():
            returns[role] += rewards[role]
            action_counts[role][actions[role]] += 1
            if agent.training:
                agent.update(observations[role], actions[role], rewards[role], next_observations[role], done)
        observations = next_observations

    for agent in agents.values():
        agent.end_episode()

    hider_info = infos[HIDER]
    return EpisodeResult(outcome=hider_info["outcome"], hider_lost=bool(hider_info["hider_lost"]),
                         steps=env.t, returns=returns, action_counts=action_counts)


def evaluate(env: HideSeekEnv, agents: dict[str, AgentBase], learner_role: str, episodes: int = 100,
             seed_start: int = 100_000) -> Summary:
    """Play `episodes` episodes in eval mode on the same fixed maps every time (seeds seed_start, ...).
    Each agent's mode is restored afterwards, and so is the environment's random stream, so evaluating
    does not change which maps training sees next."""
    saved_env_rng = env.rng
    saved_modes = {role: agent.training for role, agent in agents.items()}
    for agent in agents.values():
        agent.eval_mode()
    try:
        results = [run_episode(env, agents, seed=seed_start + episode) for episode in range(episodes)]
    finally:
        env.rng = saved_env_rng
        for role, was_training in saved_modes.items():
            agents[role].training = was_training
    return summarize(results, learner_role)


def summarize(results: list[EpisodeResult], learner_role: str) -> Summary:
    if not results:
        return {"episodes": 0, "win_rate": 0.0, "avg_return": 0.0, "avg_steps": 0.0, "outcomes": {}}
    return {
        "episodes": len(results),
        "win_rate": float(np.mean([result.won_by(learner_role) for result in results])),
        "avg_return": float(np.mean([result.returns[learner_role] for result in results])),
        "avg_steps": float(np.mean([result.steps for result in results])),
        "outcomes": dict(Counter(result.outcome for result in results)),
    }


# =============================================================================
# Opponents
# =============================================================================
OPPONENT_KINDS: tuple[str, ...] = ("random", "astar", "<path to a saved model>.pkl")


def make_opponent(spec: str, role: str, env: HideSeekEnv, seed: int | None = None) -> AgentBase:
    """An opponent for `role`, in eval mode:
        "random"         RandomAgent
        "astar"          AStarHider or AStarSeeker
        "models/x.pkl"   a saved agent (plays its best, does not learn)"""
    if spec == "random":
        return RandomAgent(role=role, seed=seed, config=env.cfg)
    if spec == "astar":
        return AStarHider(env, seed=seed) if role == HIDER else AStarSeeker(env, seed=seed)
    if spec.endswith(".pkl"):
        opponent = load_agent(spec)
        if opponent.role != role:
            raise ValueError(f"{spec} is a {opponent.role} model, but the opponent must be a {role}")
        return opponent
    raise ValueError(f"unknown opponent {spec!r}: use one of {', '.join(OPPONENT_KINDS)}")


# =============================================================================
# Training loop
# =============================================================================
def train(learner: AgentBase, opponent: AgentBase, env: HideSeekEnv, episodes: int = 5000,
          log_every: int = 100, eval_every: int = 500, eval_episodes: int = 100, eval_seed: int = 100_000,
          save_dir: str = MODEL_DIR, name: str | None = None, log: Callable[[str], None] = print) -> TrainingHistory:
    """Train `learner` against `opponent` in `env`, logging rolling statistics every `log_every` episodes and
    evaluating every `eval_every` episodes (and at the end). Saves the final model, the best-evaluated model and
    a JSON history, named <name>.pkl, <name>_best.pkl and <name>_history.json in `save_dir` (name defaults to
    <role>_<algo>). Returns the history dict."""
    if dataclasses.asdict(learner.config) != dataclasses.asdict(env.cfg):
        raise ValueError("learner.config must match env.cfg (the observation size and rules depend on it); "
                         "construct the learner with config=env.cfg")

    # --- Setup: who plays, where results go ---
    role = learner.role
    agents: dict[str, AgentBase] = {role: learner, learner.opponent_role: opponent}
    final_path = os.path.join(save_dir, f"{name}.pkl") if name else learner.model_path(save_dir)
    stem = final_path[:-len(".pkl")]
    best_path, history_path = f"{stem}_best.pkl", f"{stem}_history.json"

    history: TrainingHistory = {
        "agent": repr(learner), "opponent": repr(opponent),
        "hyperparameters": learner.hyperparameters,
        "env_config": dataclasses.asdict(env.cfg),
        "training": {"episodes": episodes, "log_every": log_every, "eval_every": eval_every,
                     "eval_episodes": eval_episodes, "eval_seed": eval_seed},
        "train_log": [],            # rolling statistics over the last `log_every` training episodes
        "evaluations": [],          # eval-mode statistics on the fixed evaluation maps
        "episode_returns": [], "episode_action_counts": [],     # one entry per training episode (for plots.py)
        "final_model": final_path, "best_model": None,
    }
    best_win_rate = -1.0
    recent_results: deque[EpisodeResult] = deque(maxlen=max(1, log_every))
    start_time = time.time()

    def run_evaluation(episode: int) -> None:
        nonlocal best_win_rate
        stats: EvaluationEntry = {**evaluate(env, agents, role, eval_episodes, eval_seed), "episode": episode}
        history["evaluations"].append(stats)
        improved = stats["win_rate"] > best_win_rate
        if improved:
            best_win_rate = stats["win_rate"]
            history["best_model"] = learner.save(best_path)
        log(f"  eval @ {episode:>6}: win rate {stats['win_rate']:.2f}  avg return {stats['avg_return']:+.2f}  "
            f"avg steps {stats['avg_steps']:.0f}{'  (best, saved)' if improved else ''}")

    # --- The loop ---
    learner.train_mode()
    opponent.eval_mode()                # the opponent never learns here
    log(f"training {learner!r} vs {opponent!r} for {episodes} episodes")

    for episode in range(1, episodes + 1):
        result = run_episode(env, agents)
        learner.episodes_trained += 1
        recent_results.append(result)
        history["episode_returns"].append(result.returns[role])
        history["episode_action_counts"].append(result.action_counts[role])

        if log_every and episode % log_every == 0:
            log_entry: TrainLogEntry = {**summarize(list(recent_results), role), "episode": episode,
                                        "seconds": round(time.time() - start_time, 1)}
            history["train_log"].append(log_entry)
            log(f"episode {episode:>6}: win rate {log_entry['win_rate']:.2f}  "
                f"avg return {log_entry['avg_return']:+.2f}")
        if eval_every and episode % eval_every == 0:
            run_evaluation(episode)

    if not eval_every or episodes % eval_every != 0:
        run_evaluation(episodes)                        # always finish with an evaluation

    # --- Save the final model and the history ---
    learner.save(final_path)
    history["seconds"] = round(time.time() - start_time, 1)
    with open(history_path, "w") as file:
        json.dump(history, file, indent=2, default=str)
    log(f"saved {final_path}, best {history['best_model']}, history {history_path}")
    return history
