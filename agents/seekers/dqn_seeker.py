"""
DQN seeker: Q-learning where the table is replaced by a neural network.

    network:  features -> 128 -> 128 -> one value per action
    target:   y = r + gamma * max_a' Q_target(s', a')     (Q_target is a slow-moving copy of the network)
    loss:     Huber loss between Q(s, a) and y, on a random batch from the replay buffer

Two tricks make it stable. The replay buffer stores every step and trains on random batches (consecutive steps are
too similar to learn from directly). The target network keeps y from chasing the values being trained.

Input = the standard feature vector from AgentBase.encode_vector (one-hot terrain of the window, hider mask, facing,
energy, ...) plus the memory hints from qlearning_seeker.py. Actions that are not allowed in the next state (walls,
eating on bare ground, ...) are masked out of the max.

    python train.py agents/seekers/dqn_seeker.py --opponent astar --episodes 5000 --env size=20
"""
from __future__ import annotations

import copy

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.nn import functional as F

from agents.AgentBase import NUM_ACTIONS, AgentBase
from agents.seekers.qlearning_seeker import NO_HINT, Look, SeekerMemory, allowed_actions
from gridworld import SEEKER, Cell, GridConfig, Observation

Vector = npt.NDArray[np.float32]
# One stored step: (state, action, reward, next state, done, which actions are allowed in the next state).
Transition = tuple[Vector, int, float, Vector, bool, npt.NDArray[np.bool_]]

HINT_SIZE = NO_HINT + 1                     # a hint takes one of 5 values, so it is one-hot encoded with 5 numbers
EXTRA_FEATURES = 3 * HINT_SIZE + 3          # chase / explore / food hints + low energy, on food, can leap at the hider


class DQNSeeker(AgentBase):
    algo = "dqn"
    role = SEEKER

    def __init__(
        self,
        role: str | None = None,
        seed: int | None = None,
        config: GridConfig | None = None,
        # --- learning ---
        gamma: float = 0.9,             # discount factor: how much future reward counts
        alpha: float = 1e-3,            # learning rate of the optimizer
        # --- exploration ---
        epsilon: float = 1.0,           # starting chance of a random action
        epsilon_min: float = 0.05,      # the chance never drops below this
        epsilon_decay: float = 0.999,   # epsilon is multiplied by this after every episode
        # --- training-only bonus rewards ---
        explore_bonus: float = 0.02,    # for each cell stepped on for the first time this episode
        sight_bonus: float = 0.5,       # once per episode, the first time the hider is seen
        # --- action rules ---
        restrict_leap: bool = True,     # only allow a leap when the hider is lined up ahead
        # --- network and replay buffer ---
        hidden: int = 128,              # neurons in each hidden layer
        batch_size: int = 64,           # transitions per training step
        buffer_size: int = 20000,       # replay buffer capacity
        warmup: int = 500,              # steps to collect before training starts
        train_every: int = 2,           # one training step per this many environment steps
        target_every: int = 250,        # copy the network into the target network every N training steps
    ) -> None:
        # Record the settings so load() can rebuild the agent, then keep them as attributes.
        super().__init__(
            role, seed, config,
            gamma=gamma, alpha=alpha,
            epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay,
            explore_bonus=explore_bonus, sight_bonus=sight_bonus,
            restrict_leap=restrict_leap,
            hidden=hidden, batch_size=batch_size, buffer_size=buffer_size,
            warmup=warmup, train_every=train_every, target_every=target_every,
        )
        self.gamma: float = gamma
        self.alpha: float = alpha
        self.epsilon: float = epsilon
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay
        self.explore_bonus: float = explore_bonus
        self.sight_bonus: float = sight_bonus
        self.restrict_leap: bool = restrict_leap
        self.batch_size: int = batch_size
        self.buffer_size: int = buffer_size
        self.warmup: int = warmup
        self.train_every: int = train_every
        self.target_every: int = target_every

        self.memory: SeekerMemory = SeekerMemory(self.config.leap_dist, low_energy_at=max(2, self.max_energy // 3))
        self.visited: set[Cell] = {self.memory.pos}      # cells stepped on this episode (for the explore bonus)
        self.has_seen_hider: bool = False                # whether the hider was seen this episode (for the sight bonus)
        if seed is not None:
            torch.manual_seed(seed)
        in_size = self.feature_size + EXTRA_FEATURES
        self.online: nn.Module = nn.Sequential(nn.Linear(in_size, hidden), nn.ReLU(),
                                               nn.Linear(hidden, hidden), nn.ReLU(),
                                               nn.Linear(hidden, NUM_ACTIONS))
        self.target: nn.Module = copy.deepcopy(self.online)
        self.optimizer: torch.optim.Optimizer = torch.optim.Adam(self.online.parameters(), lr=alpha)

        self.buffer: list[Transition] = []       # replay buffer; once full, the oldest entry is overwritten
        self.buffer_next: int = 0                # where the next transition is written
        self.steps: int = 0                      # environment steps seen while training
        self.train_steps: int = 0                # gradient steps taken
        self.last_features: Vector | None = None # the state the last action was chosen in

    def reset(self) -> None:
        self.memory.reset()
        self.last_features = None
        self.visited = {self.memory.pos}
        self.has_seen_hider = False

    # --- State and values ---
    def features(self, obs: Observation, look: Look) -> Vector:
        hints = np.eye(HINT_SIZE, dtype=np.float32)[[look.chase, look.explore, look.food]].ravel()
        flags = np.array([look.low_energy, look.on_food, look.aligned], dtype=np.float32)
        return np.concatenate([self.encode_vector(obs), hints, flags])

    def q_values(self, features: Vector) -> npt.NDArray[np.float32]:
        with torch.no_grad():
            return self.online(torch.from_numpy(features).unsqueeze(0))[0].numpy()

    # --- Acting ---
    def choose_action(self, obs: Observation) -> int:
        look = self.memory.look(obs, self.can_use_special(obs))
        features = self.features(obs, look)
        legal = allowed_actions(self, obs, look, self.restrict_leap)

        if self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.choice(legal))                  # explore
        else:
            values = self.q_values(features)[legal]                # exploit, breaking ties at random
            action = int(self.rng.choice(np.array(legal)[values == values.max()]))

        self.last_features = features
        self.memory.advance(action, obs)
        return action

    # --- Learning ---
    def update(self, obs: Observation, action: int, reward: float, next_obs: Observation, done: bool) -> None:
        next_look = self.memory.look(next_obs, self.can_use_special(next_obs))
        reward += self.training_bonus(next_look)
        assert self.last_features is not None

        next_allowed = np.zeros(NUM_ACTIONS, dtype=bool)
        next_allowed[allowed_actions(self, next_obs, next_look, self.restrict_leap)] = True
        transition: Transition = (self.last_features, action, reward, self.features(next_obs, next_look), done,
                                  next_allowed)

        # Store the step in the replay buffer (overwriting the oldest once it is full).
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(transition)
        else:
            self.buffer[self.buffer_next] = transition
        self.buffer_next = (self.buffer_next + 1) % self.buffer_size

        self.steps += 1
        if len(self.buffer) >= self.warmup and self.steps % self.train_every == 0:
            self.train_on_batch()

    def training_bonus(self, look: Look) -> float:
        """Extra reward that only helps training (update() is never called when playing): a small bonus for
        a cell visited for the first time this episode, and a larger one for the first sighting of the hider."""
        bonus = 0.0
        if self.memory.pos not in self.visited:
            self.visited.add(self.memory.pos)
            bonus += self.explore_bonus
        if look.offset is not None and not self.has_seen_hider:
            self.has_seen_hider = True
            bonus += self.sight_bonus
        return bonus

    def next_state_value(self, next_states: torch.Tensor, next_allowed: torch.Tensor) -> torch.Tensor:
        """Value of each next state: the target network's best allowed action.
        (Double DQN overrides just this method.)"""
        return self.target(next_states).masked_fill(~next_allowed, -1e9).max(dim=1).values

    def train_on_batch(self) -> None:
        batch = [self.buffer[i] for i in self.rng.integers(len(self.buffer), size=self.batch_size)]
        states = torch.from_numpy(np.stack([t[0] for t in batch]))
        actions = torch.tensor([t[1] for t in batch], dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor([t[2] for t in batch], dtype=torch.float32)
        next_states = torch.from_numpy(np.stack([t[3] for t in batch]))
        dones = torch.tensor([t[4] for t in batch], dtype=torch.float32)
        next_allowed = torch.from_numpy(np.stack([t[5] for t in batch]))

        predicted = self.online(states).gather(1, actions).squeeze(1)                        # Q(s, a)
        with torch.no_grad():
            target = rewards + self.gamma * (1.0 - dones) * self.next_state_value(next_states, next_allowed)
        loss = F.smooth_l1_loss(predicted, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_every == 0:
            self.target.load_state_dict(self.online.state_dict())

    def end_episode(self) -> None:
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # --- Saving: the replay buffer is large and only useful while training, so it is left out of the model file ---
    def save(self, path: str | None = None) -> str:
        saved_buffer, saved_next = self.buffer, self.buffer_next
        self.buffer, self.buffer_next = [], 0
        try:
            return super().save(path)
        finally:
            self.buffer, self.buffer_next = saved_buffer, saved_next