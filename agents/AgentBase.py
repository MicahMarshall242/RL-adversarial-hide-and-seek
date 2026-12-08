"""
AgentBase: the interface every hider and seeker has, plus helpers for reading observations and actions.

------------------------------------------------------------------------------------------------------------
What the training loop / play.py call on every agent
------------------------------------------------------------------------------------------------------------
    agent.reset()                   start of an episode (clear per-episode memory, keep what was learned)
    agent.choose_action(obs) -> int pick an action (0..NUM_ACTIONS-1) from the agent's OWN observation
    agent.update(obs, action, reward, next_obs, done)
                                    the result of that action: one (s, a, r, s', done) transition.
                                    Called only while training; done is True on the episode's last step.
    agent.end_episode()             the episode is over (epsilon decay, ...)
    agent.train_mode() / eval_mode() sets agent.training: explore and learn, or play your best

Each step of the game loop is:  action = agent.choose_action(obs);  env.step(...);  agent.update(...).
Only choose_action() is required. Each RL agent writes its own exploration, greedy selection and learning
inside these methods; self.training tells choose_action() whether to explore.

------------------------------------------------------------------------------------------------------------
Hyperparameters, and saving / loading
------------------------------------------------------------------------------------------------------------
    class QLearningHider(AgentBase):
        algo = "qlearning"
        role = HIDER

        def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                     gamma: float = 0.9, alpha: float = 0.1, epsilon: float = 1.0) -> None:
            super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon)  # recorded for saving
            self.gamma: float = gamma                     # ...and kept as typed attributes by the agent itself
            self.alpha: float = alpha
            self.epsilon: float = epsilon
            self.q_table: dict[ObservationKey, npt.NDArray[np.float64]] = {}

    agent.save()                                          # models/hider_qlearning.pkl
    agent = QLearningHider.load("models/hider_qlearning.pkl")
    agent = load_agent("models/hider_qlearning.pkl")      # same, when you don't know the class in advance

Hyperparameters passed to AgentBase.__init__ are recorded (self.hyperparameters) so load() can rebuild the agent
with the same constructor arguments; the agent stores them as its own attributes.
save() copies the agent into an AgentData (agents/AgentData.py) and pickles it. Every saved file has the same
fields: which agent it is, the common learning settings (gamma, alpha, epsilon, epsilon_min, epsilon_decay; None
when the agent doesn't use one), the hyperparameters it was built with, and `data`: every other attribute the
agent set itself (its Q-table, networks, optimizer, ...). Use those common names for those settings so they land
in their fields. load() constructs the agent with the saved settings, then puts the saved values back. It refuses
a file saved by a different agent class (e.g. a Q-learning hider loading a DQN hider's file).
"""
from __future__ import annotations

import copy
import importlib
import os
import pickle
from abc import ABC, abstractmethod
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt

from agents.AgentData import COMMON_SETTINGS, AgentData, read_agent_data
from gridworld import (ACTION_NAMES, DIRS, DOWN, EAT, FOOD, HIDER, ICE, LEFT, OPEN, RIGHT, SEEKER, SPECIAL, TRAP,
                       UP, WAIT, WALL, GridConfig, Observation)

# Number of actions an agent chooses from: LEFT, RIGHT, UP, DOWN, WAIT, EAT, SPECIAL.
NUM_ACTIONS: int = len(ACTION_NAMES)

# What SPECIAL does for each role (mirrors HideSeekEnv._apply_action).
SPECIAL_ABILITY: dict[str, str] = {HIDER: "trap", SEEKER: "leap"}

# The four movement actions, in a fixed order.
MOVE_ACTIONS: list[int] = [LEFT, RIGHT, UP, DOWN]

# Value used in obs["view"] for cells that lie outside the map.
OUTSIDE_MAP: int = -1

# Every value a view cell can hold, in a fixed order (used for one-hot encoding).
VIEW_CELL_VALUES: tuple[int, ...] = (OUTSIDE_MAP, OPEN, WALL, TRAP, ICE, FOOD)

# Default folder for saved models.
MODEL_DIR: str = "models"


class AgentBase(ABC):
    """Abstract base class shared by all hiders and seekers."""

    # Subclasses fix their role here (e.g. `role = HIDER`) so callers don't have to pass it;
    # an agent that can play either role (RandomAgent) leaves it unset and is given role= when constructed.
    role: str
    # Short name of the algorithm, used in the save file name (models/<role>_<algo>.pkl).
    algo: ClassVar[str | None] = None

    # Attributes set by AgentBase.__init__ itself. They are rebuilt from the AgentData's fields on load,
    # so they are not copied into AgentData.data (everything else the agent sets is).
    _BASE_ATTRIBUTES: ClassVar[tuple[str, ...]] = (
        "role", "opponent_role", "special_ability", "seed", "rng", "config", "max_energy", "special_cost",
        "trap_stall", "view_radius", "training", "hyperparameters")

    def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                 **hyperparameters: object) -> None:
        # --- Role: which side this agent plays ---
        class_role: str | None = getattr(type(self), "role", None)
        chosen_role = role if role is not None else class_role
        if chosen_role not in (HIDER, SEEKER):
            raise ValueError(f"role must be {HIDER!r} or {SEEKER!r}, got {chosen_role!r}")
        assert chosen_role is not None
        self.role = chosen_role
        self.opponent_role: str = SEEKER if self.role == HIDER else HIDER
        self.special_ability: str = SPECIAL_ABILITY[self.role]     # what this agent's SPECIAL action does

        # --- Randomness: each agent owns its generator so runs are reproducible from `seed` ---
        self.seed: int | None = seed
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # --- Game rules the agent is allowed to know ---
        self.config: GridConfig = config if config is not None else GridConfig()
        self.max_energy: int = self.config.max_energy
        self.special_cost: int = self.config.special_cost
        self.trap_stall: int = self.config.trap_stall
        self.view_radius: int = self.config.view_range[self.role]

        # --- Mode: training (explore + learn) or evaluation (play your best, no learning) ---
        self.training: bool = False
        self.episodes_trained: int = 0          # training episodes so far; saved, so it carries on when resumed

        # --- Hyperparameters: recorded so load() can rebuild the agent with the same arguments ---
        self.hyperparameters: dict[str, object] = dict(hyperparameters)

    # -------------------------------------------------------------------------
    # The interface
    # -------------------------------------------------------------------------
    def reset(self) -> None:
        """Start of an episode."""

    @abstractmethod
    def choose_action(self, obs: Observation) -> int:
        """Return an action id in 0..NUM_ACTIONS-1 for this step's observation. Explore / learn when
        self.training is True; play your best when it is False. An action that has no effect this step
        (walking into a wall, EAT off food, an unusable SPECIAL) is allowed: the environment treats it as a no-op."""

    def update(self, obs: Observation, action: int, reward: float, next_obs: Observation, done: bool) -> None:
        """Learn from one transition: in `obs` the agent chose `action`, received `reward`, and now sees
        `next_obs`. `done` is True when that step ended the episode (caught, starved or out of time).
        Called by the training loop after every step, only while training."""

    def end_episode(self) -> None:
        """The episode is over."""

    def train_mode(self) -> Self:
        self.training = True
        return self

    def eval_mode(self) -> Self:
        self.training = False
        return self

    # -------------------------------------------------------------------------
    # Saving and loading
    # -------------------------------------------------------------------------
    def model_path(self, directory: str = MODEL_DIR) -> str:
        """Default save location, e.g. models/hider_qlearning.pkl."""
        return os.path.join(directory, f"{self.role}_{self.algo or type(self).__name__}.pkl")

    def _common_setting(self, name: str) -> float | None:
        """The agent's current value of a COMMON_SETTINGS attribute, or None if it doesn't have one."""
        value = getattr(self, name, None)
        return None if value is None else float(value)

    def save(self, path: str | None = None) -> str:
        """Copy this agent into an AgentData and pickle it to `path` (default: model_path()). Returns the path."""
        agent_data = AgentData(
            agent_class=(type(self).__module__, type(self).__qualname__),
            algo=self.algo,
            role=self.role,
            seed=self.seed,
            config=copy.deepcopy(self.config),
            gamma=self._common_setting("gamma"),
            alpha=self._common_setting("alpha"),
            epsilon=self._common_setting("epsilon"),
            epsilon_min=self._common_setting("epsilon_min"),
            epsilon_decay=self._common_setting("epsilon_decay"),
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
    def load(cls, agent_data: AgentData | str, training: bool = False, **hyperparameter_overrides: object) -> Self:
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
        agent = cls(role=agent_data.role, seed=agent_data.seed, config=copy.deepcopy(agent_data.config),
                    **{**agent_data.hyperparameters, **hyperparameter_overrides})

        # --- Put back the values it had when saved (current epsilon, Q-table, networks, ...) ---
        for name in COMMON_SETTINGS:
            value = getattr(agent_data, name)
            if value is not None:
                setattr(agent, name, value)
        vars(agent).update(agent_data.data)
        for name, override in hyperparameter_overrides.items():
            setattr(agent, name, override)             # an override wins over the saved value
        return agent.train_mode() if training else agent.eval_mode()

    # -------------------------------------------------------------------------
    # Observation helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def cell_at_offset(obs: Observation, row_offset: int, col_offset: int) -> int:
        """Terrain at (row_offset, col_offset) relative to the agent; OUTSIDE_MAP if beyond the view/map."""
        view = obs["view"]
        center = view.shape[0] // 2
        window_row, window_col = center + row_offset, center + col_offset
        if 0 <= window_row < view.shape[0] and 0 <= window_col < view.shape[1]:
            return int(view[window_row, window_col])
        return OUTSIDE_MAP

    @classmethod
    def is_passable(cls, obs: Observation, row_offset: int, col_offset: int) -> bool:
        """True if the cell at the offset is visible, inside the map, and not a wall."""
        return cls.cell_at_offset(obs, row_offset, col_offset) not in (OUTSIDE_MAP, WALL)

    @classmethod
    def standing_on(cls, obs: Observation) -> int:
        """Terrain type of the agent's own cell."""
        return cls.cell_at_offset(obs, 0, 0)

    def encode_vector(self, obs: Observation) -> npt.NDArray[np.float32]:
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
    def is_stalled(obs: Observation) -> bool:
        """True while frozen by a trap (any action is ignored by the environment)."""
        return obs["stalled"] > 0

    def can_use_special(self, obs: Observation) -> bool:
        """True if choosing SPECIAL would actually do something this step.
        Hider (trap): the environment reports it directly in obs["can_trap"] (it checks placement rules).
        Seeker (leap): has the ability, is not stalled, and can pay the energy cost (a wall may cut it short)."""
        if self.special_ability == "trap":
            return bool(obs["can_trap"])
        return bool(obs["special"]) and not self.is_stalled(obs) and obs["energy"] >= self.special_cost

    def legal_actions(self, obs: Observation, allow_wait: bool = True, allow_special: bool = True) -> list[int]:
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

    def legal_action_mask(self, obs: Observation, allow_wait: bool = True,
                          allow_special: bool = True) -> npt.NDArray[np.bool_]:
        """Boolean array of length NUM_ACTIONS, True for legal actions (for masking network outputs)."""
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[self.legal_actions(obs, allow_wait=allow_wait, allow_special=allow_special)] = True
        return mask

    def __repr__(self) -> str:
        return f"{type(self).__name__}(role={self.role!r}, seed={self.seed!r})"


# =============================================================================
# Loading a saved agent of any class
# =============================================================================
def load_agent(path: str, training: bool = False, **hyperparameter_overrides: object) -> AgentBase:
    """Load a saved agent without knowing its class in advance (the file records it); see AgentBase.load()."""
    agent_data = read_agent_data(path)
    module_name, class_name = agent_data.agent_class
    agent_class: object = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(agent_class, type) and issubclass(agent_class, AgentBase)):
        raise ValueError(f"{path} names {module_name}.{class_name}, which is not an AgentBase subclass")
    return agent_class.load(agent_data, training, **hyperparameter_overrides)
