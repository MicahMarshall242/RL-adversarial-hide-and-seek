"""
Double DQN seeker: DQN with one change, in how the next state is valued.

    DQN:         y = r + gamma * max_a' Q_target(s', a')                    (the target network picks AND judges)
    Double DQN:  y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))   (online network picks, target judges)

Taking a max over noisy estimates is biased upward, so plain DQN tends to overestimate values. Splitting "which action
is best" from "how good is it" removes most of that bias. Everything else (network, replay buffer, hyperparameters)
is inherited from DQNSeeker in dqn_seeker.py.

    python train.py agents/seekers/ddqn_seeker.py --opponent astar --episodes 5000 --env size=20
"""
from __future__ import annotations

import torch

from agents.seekers.dqn_seeker import DQNSeeker
from gridworld import SEEKER


class DoubleDQNSeeker(DQNSeeker):
    algo = "ddqn"
    role = SEEKER

    def next_state_value(self, next_states: torch.Tensor, next_allowed: torch.Tensor) -> torch.Tensor:
        best_action = self.online(next_states).masked_fill(~next_allowed, -1e9).argmax(dim=1, keepdim=True)
        return self.target(next_states).gather(1, best_action).squeeze(1)