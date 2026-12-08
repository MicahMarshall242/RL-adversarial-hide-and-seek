"""
AgentData: the structured form an agent is pickled in.

AgentBase.save() copies an agent into an AgentData and pickles it; AgentBase.load() / load_agent() read it back
and rebuild the agent. Agents never use it directly. Every saved file has the same fields, so any model can be
inspected the same way:

    from agents.AgentData import read_agent_data
    agent_data = read_agent_data("models/hider_qlearning.pkl")
    agent_data.epsilon, agent_data.hyperparameters, sorted(agent_data.data)
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

from gridworld import GridConfig

# Learning settings most agents share. Each gets its own AgentData field (None if the agent doesn't have it),
# so agents should use exactly these attribute names for them.
COMMON_SETTINGS: tuple[str, ...] = ("gamma", "alpha", "epsilon", "epsilon_min", "epsilon_decay")


@dataclass
class AgentData:
    """What AgentBase.save() writes to disk and AgentBase.load() reads back."""
    # --- Which agent this is ---
    agent_class: tuple[str, str]            # (module, class name) of the agent that was saved
    algo: str | None
    role: str
    seed: int | None
    config: GridConfig                      # the game rules it was trained with

    # --- Common learning settings, as they were when saved (None = the agent doesn't use it) ---
    gamma: float | None = None              # discount factor
    alpha: float | None = None              # learning rate
    epsilon: float | None = None            # current exploration rate
    epsilon_min: float | None = None
    epsilon_decay: float | None = None

    # --- The hyperparameters the agent was constructed with (used to rebuild it) ---
    hyperparameters: dict[str, object] = field(default_factory=dict)

    # --- Everything else the agent set itself: Q-table, networks, optimizer, ... ---
    data: dict[str, object] = field(default_factory=dict)


def read_agent_data(path: str) -> AgentData:
    """Unpickle a saved model file; raises ValueError if it does not contain an AgentData."""
    with open(path, "rb") as file:
        agent_data = pickle.load(file)
    if not isinstance(agent_data, AgentData):
        raise ValueError(f"{path} is not a saved agent")
    return agent_data
