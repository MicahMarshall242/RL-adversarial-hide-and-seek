"""
Deep Q-network (DQN) hider.

Train:  python train.py agents/hiders/DQNHider.py --opponent random
Load:   DQNHider.load("models/hider_dqn.pkl")

Network input:   the last `stack_size` observations, each through self.encode_vector(obs), joined end to end
Network output:  one Q-value per action (NUM_ACTIONS values)
Masking:         self.legal_action_mask(obs) marks the actions that have an effect this step

How it learns (Mnih et al., 2015, plus three additions):
  - Experience replay: transitions go into a buffer; each step the network trains on a random minibatch from it,
    which breaks the correlation between consecutive steps.
  - Target network: a frozen copy of the Q-network computes the targets, synced every `target_update_every`
    gradient steps, so the targets don't move with every update.
  - Huber loss and gradient clipping keep single large errors from destabilising training.
  - Illegal actions are masked: never chosen, and never used as max_a' in a target.
  - Frame stacking (`stack_size`): the network sees the last few observations, not just the current one. Without
    this, two neighbouring cells that look alike can each say "go to the other one", and the hider bounces
    between them; the history also remembers a seeker or food that just left the view.
  - n-step returns (`n_steps`): each target sums the next n rewards before bootstrapping,
        r_t + g*r_t+1 + ... + g^(n-1)*r_t+n-1 + g^n * max_a' Q_target(s_t+n, a'),
    so a catch or starvation reaches the decisions that led to it n times faster than with 1-step targets.
    Off by default (n_steps=1): the summed rewards come from the exploring policy that was running when the
    steps were stored, not the current greedy one, and against the A* seeker n_steps=5 made learning fail
    (best evaluation win rate 0.01-0.02 vs 0.36-0.47 with n_steps=1, over two seeds).
  - Energy reward shaping (`shaping_weight`): adds  g*phi(s') - phi(s)  to every reward, with
    phi(s) = shaping_weight * energy / max_energy  (and phi = 0 once the episode is over). Eating is rewarded
    as soon as energy goes up and moving is charged as energy drains, instead of only through a starvation
    many steps later. Shaping of this "potential-based" form does not change which policy is optimal; it only
    makes it faster to learn (Ng, Harada & Russell, 1999). shaping_weight=0 turns it off.

The replay buffer stores raw observations (small int8 arrays) and encodes them when a batch is sampled, so the
buffer, which is saved with the agent, stays small (stacks share the same observation objects, so stacking adds
almost nothing to the file size).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from agents import AgentBase
from agents.AgentBase import NUM_ACTIONS
from gridworld import HIDER, GridConfig, Observation

# The network's input: the last `stack_size` observations, oldest first.
ObservationStack = tuple[Observation, ...]

# One step as it happened: (stack, action, shaped reward, next stack, done, legal-action mask of next stack)
Step = tuple[ObservationStack, int, float, ObservationStack, bool, npt.NDArray[np.bool_]]

# One replay-buffer entry (an n-step transition):
# (stack, action, discounted reward sum, stack n steps later, done, legal mask there, gamma ** steps covered)
Transition = tuple[ObservationStack, int, float, ObservationStack, bool, npt.NDArray[np.bool_], float]


class QNetwork(nn.Module):
    """Two-hidden-layer MLP: an encoded observation stack in, one Q-value per action out."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.layers(x)
        return output


class DQNHider(AgentBase):
    algo = "dqn"            # save file name: models/hider_dqn.pkl
    role = HIDER

    def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                 gamma: float = 0.99, alpha: float = 1e-3, epsilon: float = 1.0, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.995, hidden_size: int = 128, buffer_size: int = 50_000,
                 batch_size: int = 64, target_update_every: int = 250, learning_starts: int = 1_000,
                 n_steps: int = 1, stack_size: int = 3, shaping_weight: float = 2.0) -> None:
        # AgentBase sets self.role, self.seed, self.rng and self.config, and records the hyperparameters
        # so load() can rebuild this agent with the same constructor arguments.
        super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon,
                         epsilon_min=epsilon_min, epsilon_decay=epsilon_decay, hidden_size=hidden_size,
                         buffer_size=buffer_size, batch_size=batch_size, target_update_every=target_update_every,
                         learning_starts=learning_starts, n_steps=n_steps, stack_size=stack_size,
                         shaping_weight=shaping_weight)

        # Hyperparameters, as typed attributes
        self.gamma: float = gamma
        self.alpha: float = alpha                           # learning rate (the optimizer's lr)
        self.epsilon: float = epsilon
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay           # epsilon is multiplied by this after every episode
        self.hidden_size: int = hidden_size                 # units per hidden layer
        self.buffer_size: int = buffer_size                 # transitions kept in the replay buffer
        self.batch_size: int = batch_size                   # transitions per gradient step
        self.target_update_every: int = target_update_every  # gradient steps between target-network syncs
        self.learning_starts: int = learning_starts         # transitions collected before learning begins
        self.n_steps: int = n_steps                         # rewards summed per target before bootstrapping
        self.stack_size: int = stack_size                   # observations the network sees at once
        self.shaping_weight: float = shaping_weight         # energy shaping strength (0 = off)

        # --- Networks: built from `seed` without touching torch's global random state ---
        input_size = stack_size * self.feature_size
        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            self.q_net: QNetwork = QNetwork(input_size, hidden_size, NUM_ACTIONS)
        self.target_net: QNetwork = QNetwork(input_size, hidden_size, NUM_ACTIONS)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.requires_grad_(False)               # only ever updated by copying the Q-network
        self.optimizer: torch.optim.Adam = torch.optim.Adam(self.q_net.parameters(), lr=alpha)

        # --- Experience ---
        self.replay_buffer: deque[Transition] = deque(maxlen=buffer_size)
        self.gradient_steps: int = 0

        # --- This episode only (cleared by reset) ---
        self.recent_observations: deque[Observation] = deque(maxlen=stack_size)  # newest last
        self.pending_steps: deque[Step] = deque()           # steps waiting for n rewards before entering the buffer

    # -------------------------------------------------------------------------
    # Called by the training loop / play.py
    # -------------------------------------------------------------------------
    def reset(self) -> None:
        """New episode: forget the previous episode's observations and unfinished n-step sums."""
        self.recent_observations.clear()
        self.pending_steps.clear()

    def choose_action(self, obs: Observation) -> int:
        """Epsilon-greedy over the legal actions while training; greedy when playing."""
        self.recent_observations.append(obs)
        legal = self.legal_action_mask(obs)
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(legal)))          # explore

        state = self._encode_stack(self._current_stack())
        with torch.no_grad():
            q_values = self.q_net(torch.from_numpy(state)).numpy()
        q_values[~legal] = -np.inf
        return int(np.argmax(q_values))                                   # exploit

    def update(self, obs: Observation, action: int, reward: float, next_obs: Observation, done: bool) -> None:
        """Shape the reward, turn the step into n-step transitions for the buffer, then take one gradient step."""
        assert self.recent_observations and self.recent_observations[-1] is obs, \
            "update() must follow choose_action() on the same observation"
        stack = self._current_stack()                       # ends with `obs`, added by choose_action
        next_stack = (stack + (next_obs,))[-self.stack_size:]
        shaped_reward = reward + self._shaping(obs, next_obs, done)
        self.pending_steps.append((stack, action, shaped_reward, next_stack, done,
                                   self.legal_action_mask(next_obs)))

        # A step enters the buffer once the n rewards after it are known, or when the episode ends.
        if len(self.pending_steps) == self.n_steps:
            self._store_oldest_pending_step()
        if done:
            while self.pending_steps:
                self._store_oldest_pending_step()

        if len(self.replay_buffer) >= max(self.learning_starts, self.batch_size):
            self._learn_from_minibatch()

    def end_episode(self) -> None:
        """Decay exploration after each training episode."""
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # -------------------------------------------------------------------------
    # Inputs
    # -------------------------------------------------------------------------
    def _current_stack(self) -> ObservationStack:
        """The last `stack_size` observations, oldest first; early in an episode the first one is repeated."""
        observations = tuple(self.recent_observations)
        padding = (observations[0],) * (self.stack_size - len(observations))
        return padding + observations

    def _encode_stack(self, stack: ObservationStack) -> npt.NDArray[np.float32]:
        return np.concatenate([self.encode_vector(obs) for obs in stack])

    # -------------------------------------------------------------------------
    # Rewards
    # -------------------------------------------------------------------------
    def _energy_potential(self, obs: Observation) -> float:
        return self.shaping_weight * obs["energy"] / self.max_energy

    def _shaping(self, obs: Observation, next_obs: Observation, done: bool) -> float:
        """Potential-based shaping term  gamma * phi(s') - phi(s), with phi = 0 after the episode ends."""
        next_potential = 0.0 if done else self._energy_potential(next_obs)
        return self.gamma * next_potential - self._energy_potential(obs)

    def _store_oldest_pending_step(self) -> None:
        """Combine the oldest pending step with the rewards after it into one n-step transition."""
        stack, action = self.pending_steps[0][0], self.pending_steps[0][1]
        reward_sum, discount = 0.0, 1.0
        for _, _, reward, next_stack, done, next_legal in self.pending_steps:
            reward_sum += discount * reward
            discount *= self.gamma
            if done:
                break
        self.replay_buffer.append((stack, action, reward_sum, next_stack, done, next_legal, discount))
        self.pending_steps.popleft()

    # -------------------------------------------------------------------------
    # Learning
    # -------------------------------------------------------------------------
    def _learn_from_minibatch(self) -> None:
        # --- Sample and encode a minibatch ---
        indices = self.rng.choice(len(self.replay_buffer), size=self.batch_size, replace=False)
        batch = [self.replay_buffer[int(index)] for index in indices]
        states = torch.from_numpy(np.stack([self._encode_stack(t[0]) for t in batch]))
        actions = torch.tensor([t[1] for t in batch], dtype=torch.int64)
        reward_sums = torch.tensor([t[2] for t in batch], dtype=torch.float32)
        next_states = torch.from_numpy(np.stack([self._encode_stack(t[3]) for t in batch]))
        dones = torch.tensor([t[4] for t in batch], dtype=torch.float32)
        next_legal = torch.from_numpy(np.stack([t[5] for t in batch]))
        discounts = torch.tensor([t[6] for t in batch], dtype=torch.float32)

        # --- Q(s, a) for the actions that were taken ---
        predicted = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # --- n-step targets: reward sum + gamma^n * max over legal a' of Q_target(s_n, a'), no bootstrap at the end
        with torch.no_grad():
            next_q = self.target_net(next_states).masked_fill(~next_legal, float("-inf"))
            targets = reward_sums + discounts * next_q.max(dim=1).values * (1.0 - dones)

        # --- One gradient step ---
        for group in self.optimizer.param_groups:
            group["lr"] = self.alpha        # follows self.alpha, e.g. after --resume --param alpha=...
        loss = nn.functional.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad()
        loss.backward()                     # type: ignore[no-untyped-call]  # torch leaves backward() unannotated
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # --- Sync the target network ---
        self.gradient_steps += 1
        if self.gradient_steps % self.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
