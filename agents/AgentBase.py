"""
AgentBase: the interface every hider and seeker has, plus helpers for reading observations and actions.

------------------------------------------------------------------------------------------------------------
What the training loop / play.py call on every agent
------------------------------------------------------------------------------------------------------------
    agent.reset()                   start of an episode (clear per-episode memory, keep what was learned)
    agent.choose_action(obs) -> int pick an action (0..NUM_ACTIONS-1) from the agent's OWN observation
    agent.observe(reward)           reward for that action
    agent.end_episode()             the episode is over (final learning update, epsilon decay, ...)
    agent.train_mode() / eval_mode() sets agent.training: explore and learn, or play your best

Only choose_action() is required. Each RL agent writes its own exploration, greedy selection and learning
inside these methods; self.training tells it which mode it is in.

------------------------------------------------------------------------------------------------------------
Hyperparameters, and saving / loading
------------------------------------------------------------------------------------------------------------
    class QLearningHider(AgentBase):
        algo, role = "qlearning", HIDER

        def __init__(self, role=None, seed=None, config=None, gamma=0.9, alpha=0.1, epsilon=1.0,
                     epsilon_min=0.05, epsilon_decay=0.999):
            super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon,
                             epsilon_min=epsilon_min, epsilon_decay=epsilon_decay)   # -> self.gamma, ...
            self.q_table = {}

    agent.save()                                          # models/hider_qlearning.pkl
    agent = QLearningHider.load("models/hider_qlearning.pkl")
    agent = load_agent("models/hider_qlearning.pkl")      # same, when you don't know the class in advance

Hyperparameters passed to AgentBase.__init__ become attributes (self.gamma).
save() copies the agent into an AgentData (agents/AgentData.py) and pickles it. Every saved file has the same fields: which
agent it is, the common learning settings (gamma, alpha, epsilon, epsilon_min, epsilon_decay; None when the agent
doesn't use one), the hyperparameters it was built with, and `data`: every other attribute the agent set itself
(its Q-table, networks, optimizer, ...). Use those common names for those settings so they land in their fields.
load() constructs the agent with the saved settings, then puts the saved values back. It refuses a file saved
by a different agent class (e.g. a Q-learning hider loading a DQN hider's file).
"""
from __future__ import annotations

import dataclasses
import importlib
import os
import pickle
from abc import ABC, abstractmethod

import numpy as np

from agents.AgentData import COMMON_SETTINGS, AgentData, read_agent_data
from gridworld import (ACTION_NAMES, DIRS, DOWN, EAT, FOOD, HIDER, ICE, LEFT, OPEN, RIGHT, SEEKER, SPECIAL, TRAP,
                       UP, WAIT, WALL, GridConfig)

# Number of actions an agent chooses from: LEFT, RIGHT, UP, DOWN, WAIT, EAT, SPECIAL.
NUM_ACTIONS = len(ACTION_NAMES)

# What SPECIAL does for each role (mirrors HideSeekEnv._apply_action).
SPECIAL_ABILITY = {HIDER: "trap", SEEKER: "leap"}

# The four movement actions, in a fixed order.
MOVE_ACTIONS = [LEFT, RIGHT, UP, DOWN]

# Value used in obs["view"] for cells that lie outside the map.
OUTSIDE_MAP = -1

# Every value a view cell can hold, in a fixed order (used for one-hot encoding).
VIEW_CELL_VALUES = (OUTSIDE_MAP, OPEN, WALL, TRAP, ICE, FOOD)

# Default folder for saved models.
MODEL_DIR = "models"


class AgentBase(ABC):
    """Abstract base class shared by all hiders and seekers."""

    # Subclasses fix their role here (e.g. `role = HIDER`) so callers don't have to pass it.
    role: str | None = None
    # Short name of the algorithm, used in the save file name (models/<role>_<algo>.pkl).
    algo: str | None = None

    # Attributes set by AgentBase.__init__ itself. They are rebuilt from the AgentData's fields on load,
    # so they are not copied into AgentData.data (everything else the agent sets is).
    _BASE_ATTRIBUTES = ("role", "opponent_role", "special_ability", "seed", "rng", "config", "max_energy",
                        "special_cost", "trap_stall", "view_radius", "training", "hyperparameters")

    def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                 **hyperparameters):
        # --- Role: which side this agent plays ---
        self.role = role if role is not None else type(self).role
        if self.role not in (HIDER, SEEKER):
            raise ValueError(f"role must be {HIDER!r} or {SEEKER!r}, got {self.role!r}")
        self.opponent_role = SEEKER if self.role == HIDER else HIDER
        self.special_ability = SPECIAL_ABILITY[self.role]     # what this agent's SPECIAL action does

        # --- Randomness: each agent owns its generator so runs are reproducible from `seed` ---
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # --- Game rules the agent is allowed to know ---
        self.config = config if config is not None else GridConfig()
        self.max_energy = self.config.max_energy
        self.special_cost = self.config.special_cost
        self.trap_stall = self.config.trap_stall
        self.view_radius = self.config.view_range[self.role]

        # --- Mode: training (explore + learn) or evaluation (play your best, no learning) ---
        self.training = False

        # --- Hyperparameters: saved with the agent, and available as attributes (self.gamma, ...) ---
        self.hyperparameters = dict(hyperparameters)
        for name, value in hyperparameters.items():
            setattr(self, name, value)

    # -------------------------------------------------------------------------
    # The interface
    # -------------------------------------------------------------------------
    def reset(self):
        """Start of an episode."""

    @abstractmethod
    def choose_action(self, obs: dict) -> int:
        """Return an action id in 0..NUM_ACTIONS-1 for this step's observation. Explore / learn when
        self.training is True; play your best when it is False. An action that has no effect this step
        (walking into a wall, EAT off food, an unusable SPECIAL) is allowed: the environment treats it as a no-op."""

    def observe(self, reward: float):
        """Reward for the most recent action."""

    def end_episode(self):
        """The episode is over."""

    def train_mode(self):
        self.training = True
        return self

    def eval_mode(self):
        self.training = False
        return self

    # -------------------------------------------------------------------------
    # Saving and loading
    # -------------------------------------------------------------------------
    def model_path(self, directory: str = MODEL_DIR) -> str:
        """Default save location, e.g. models/hider_qlearning.pkl."""
        return os.path.join(directory, f"{self.role}_{self.algo or type(self).__name__}.pkl")

    def save(self, path: str | None = None) -> str:
        """Copy this agent into an AgentData and pickle it to `path` (default: model_path()). Returns the path."""
        agent_data = AgentData(
            agent_class=(type(self).__module__, type(self).__qualname__),
            algo=self.algo,
            role=self.role,
            seed=self.seed,
            config=dataclasses.asdict(self.config),
            **{name: getattr(self, name, None) for name in COMMON_SETTINGS},
            hyperparameters=dict(self.hyperparameters),
            data={name: value for name, value in vars(self).items()
                  if name not in self._BASE_ATTRIBUTES and name not in COMMON_SETTINGS},
        )
        path = path or self.model_path()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(agent_data, file)
        return path

    @classmethod
    def load(cls, agent_data: AgentData | str, training: bool = False, **hyperparameter_overrides) -> AgentBase:
        """Construct an agent from an AgentData (or the path of a saved model): build it with the saved role,
        seed, config and hyperparameters, then put back the saved settings and data.
        Raises ValueError if the file was saved by a different agent class.
        Returned in eval mode unless training=True (to keep training). `hyperparameter_overrides` replace saved
        values (e.g. epsilon=0.1)."""
        if isinstance(agent_data, str):
            agent_data = read_agent_data(agent_data)
        saved_class = ".".join(agent_data.agent_class)
        this_class = f"{cls.__module__}.{cls.__qualname__}"
        if saved_class != this_class:
            raise ValueError(f"this file was saved by {saved_class}, so {this_class} cannot load it")

        # --- Rebuild the agent the same way it was first built ---
        agent = cls(role=agent_data.role, seed=agent_data.seed, config=GridConfig(**agent_data.config),
                    **{**agent_data.hyperparameters, **hyperparameter_overrides})

        # --- Put back the values it had when saved (current epsilon, Q-table, networks, ...) ---
        for name in COMMON_SETTINGS:
            value = getattr(agent_data, name)
            if value is not None:
                setattr(agent, name, value)
        vars(agent).update(agent_data.data)
        for name, value in hyperparameter_overrides.items():
            setattr(agent, name, value)                # an override wins over the saved value
        return agent.train_mode() if training else agent.eval_mode()

    # -------------------------------------------------------------------------
    # Observation helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def cell_at_offset(obs: dict, row_offset: int, col_offset: int) -> int:
        """Terrain at (row_offset, col_offset) relative to the agent; OUTSIDE_MAP if beyond the view/map."""
        view = obs["view"]
        center = view.shape[0] // 2
        window_row, window_col = center + row_offset, center + col_offset
        if 0 <= window_row < view.shape[0] and 0 <= window_col < view.shape[1]:
            return int(view[window_row, window_col])
        return OUTSIDE_MAP

    @classmethod
    def is_passable(cls, obs: dict, row_offset: int, col_offset: int) -> bool:
        """True if the cell at the offset is visible, inside the map, and not a wall."""
        return cls.cell_at_offset(obs, row_offset, col_offset) not in (OUTSIDE_MAP, WALL)

    @classmethod
    def standing_on(cls, obs: dict) -> int:
        """Terrain type of the agent's own cell."""
        return cls.cell_at_offset(obs, 0, 0)

    def encode_vector(self, obs: dict) -> np.ndarray:
        """Flat float32 vector for neural networks (length = self.feature_size):
        one-hot terrain per view cell, opponent mask, one-hot facing, and scaled status values."""
        view = obs["view"]
        terrain_one_hot = np.stack([view == cell_value for cell_value in VIEW_CELL_VALUES]).astype(np.float32).ravel()
        opponent_mask = np.asarray(obs["other"], dtype=np.float32).ravel()
        facing_one_hot = np.zeros(len(MOVE_ACTIONS), np.float32)
        if obs["facing"] in DIRS:
            facing_one_hot[MOVE_ACTIONS.index(obs["facing"])] = 1.0
        status = np.array([obs["energy"] / self.max_energy,
                           obs["stalled"] / max(1, self.trap_stall),
                           float(obs["special"]), float(self.can_use_special(obs))], np.float32)
        return np.concatenate([terrain_one_hot, opponent_mask, facing_one_hot, status])

    @property
    def feature_size(self) -> int:
        """Length of encode_vector(obs): the input size of a network for this agent."""
        window_cells = (2 * self.view_radius + 1) ** 2
        return window_cells * len(VIEW_CELL_VALUES) + window_cells + len(MOVE_ACTIONS) + 4

    # -------------------------------------------------------------------------
    # Action helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def is_stalled(obs: dict) -> bool:
        """True while frozen by a trap (any action is ignored by the environment)."""
        return obs["stalled"] > 0

    def can_use_special(self, obs: dict) -> bool:
        """True if choosing SPECIAL would actually do something this step.
        Hider (trap): the environment reports it directly in obs["can_trap"] (it checks placement rules).
        Seeker (leap): has the ability, is not stalled, and can pay the energy cost (a wall may cut it short)."""
        if self.special_ability == "trap":
            return bool(obs["can_trap"])
        return bool(obs["special"]) and not self.is_stalled(obs) and obs["energy"] >= self.special_cost

    def legal_actions(self, obs: dict, allow_wait: bool = True, allow_special: bool = True) -> list[int]:
        """Actions that have an effect this step: moves into passable cells, EAT on food, a usable SPECIAL,
        and (optionally) WAIT. While stalled nothing has an effect, so only WAIT is returned.
        Never returns an empty list."""
        if self.is_stalled(obs):
            return [WAIT]
        actions = [action for action in MOVE_ACTIONS if self.is_passable(obs, *DIRS[action])]
        if self.standing_on(obs) == FOOD:
            actions.append(EAT)
        if allow_special and self.can_use_special(obs):
            actions.append(SPECIAL)
        if allow_wait or not actions:
            actions.append(WAIT)
        return actions

    def legal_action_mask(self, obs: dict, **legal_kwargs) -> np.ndarray:
        """Boolean array of length NUM_ACTIONS, True for legal actions (for masking network outputs)."""
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[self.legal_actions(obs, **legal_kwargs)] = True
        return mask

    def __repr__(self) -> str:
        return f"{type(self).__name__}(role={self.role!r}, seed={self.seed!r})"


# =============================================================================
# Loading a saved agent of any class
# =============================================================================
def load_agent(path: str, training: bool = False, **hyperparameter_overrides) -> AgentBase:
    """Load a saved agent without knowing its class in advance (the file records it); see AgentBase.load()."""
    agent_data = read_agent_data(path)
    module_name, class_name = agent_data.agent_class
    agent_class = getattr(importlib.import_module(module_name), class_name)
    return agent_class.load(agent_data, training, **hyperparameter_overrides)
