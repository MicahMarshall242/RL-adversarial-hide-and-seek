"""
Q-learning hider.

Train:  python train.py agents/hiders/QLearningHider.py --opponent random
Load:   QLearningHider.load("models/hider_qlearning.pkl")
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

from agents import AgentBase
from gridworld import HIDER, GridConfig, Observation, ObservationKey
from gridworld import HideSeekEnv as hns

from agents.AgentBase import NUM_ACTIONS

class QLearningHider(AgentBase):
    algo = "qlearning"      # save file name: models/hider_qlearning.pkl
    role = HIDER

    def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                 gamma: float = 0.9, alpha: float = 0.1, epsilon: float = 1.0, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.999) -> None:
        # AgentBase sets self.role, self.seed, self.rng and self.config, and records the hyperparameters
        # so load() can rebuild this agent with the same constructor arguments.
        super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon,
                         epsilon_min=epsilon_min, epsilon_decay=epsilon_decay)

        
        self.gamma: float = gamma
        self.alpha: float = alpha
        self.epsilon: float = epsilon
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay

        

        # Q-table: observation key (HideSeekEnv.obs_key(obs)) -> one value per action.
        # Anything set on self is saved by save() and restored by load().
        self.Q: dict[ObservationKey, npt.NDArray[np.float64]] = {}

    # -------------------------------------------------------------------------
    # Called by the training loop / play.py
    # -------------------------------------------------------------------------
    def reset(self) -> None:
        """Start of an episode: clear per-episode memory (keep the Q-table)."""
        # TODO

    def choose_action(self, obs: Observation) -> int:
        """Return an action id (0..NUM_ACTIONS-1) for this step's observation.
        self.training is True while training (explore + learn) and False when playing (greedy)."""
        
        
        obs_key = self._get_and_ensure_obs(obs)
        return self._epsilon_greedy(obs_key) if self.training else self._greedy_action(obs_key)


    def update(self, obs: Observation, action: int, reward: float, next_obs: Observation, done: bool) -> None:
        """Learn from one transition (s, a, r, s', done). Called after every step, only while training.
        done is True when this step ended the episode."""

        obs_key = self._get_and_ensure_obs(obs)
        next_key = self._get_and_ensure_obs(next_obs)

        target = reward + (0.0 if done else self.gamma * np.max(self.Q[next_key])) - self.Q[obs_key][action]
        self.Q[obs_key][action] = self.Q[obs_key][action] + self.alpha * target


    def end_episode(self) -> None:
        """The episode is over: epsilon decay, ..."""
        self.epsilon = min (self.epsilon * self.epsilon_decay, self.epsilon_min)

    
    def _get_and_ensure_obs(self, obs):
        obs_key = hns.obs_key(obs)
        if obs_key not in self.Q: # make sure we have an entry in the Q table
            self.Q[obs_key] = np.zeros(NUM_ACTIONS)
        return obs_key

    def _epsilon_greedy(self, obs_key):
        prob = self.rng.random()
        if prob < self.epsilon: # exploring action
            return self.rng.choice(range(NUM_ACTIONS))
        else: # choose greedy actions
            return self._greedy_action(obs_key)
      
    def _greedy_action(self, obs_key):
        maxx = np.max(self.Q[obs_key])
        best = np.flatnonzero(self.Q[obs_key] == maxx)
        return self.rng.choice(best)    

