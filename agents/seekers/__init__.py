"""
Seeker agents. Add one file per algorithm, e.g. agents/seekers/dqn_seeker.py:

    from agents import AgentBase
    from gridworld import SEEKER, GridConfig, Observation

    class DQNSeeker(AgentBase):
        algo, role = "dqn", SEEKER

        def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                     gamma: float = 0.99, alpha: float = 1e-3, epsilon: float = 1.0, hidden: int = 128) -> None:
            super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon,
                             hidden=hidden)       # recorded for load()
            self.gamma: float = gamma             # the agent keeps its own typed attributes
            self.alpha: float = alpha
            self.epsilon: float = epsilon
            self.hidden: int = hidden
            self.q_net: torch.nn.Module = ...     # everything set is saved
            self.optimizer: torch.optim.Optimizer = ...

        def choose_action(self, obs: Observation) -> int: ...     # explore if self.training, else play your best
        def update(self, obs: Observation, action: int, reward: float, next_obs: Observation,
                   done: bool) -> None: ...      # learn from one (s, a, r, s', done)
        def end_episode(self) -> None: ...       # epsilon decay, ...

Name these settings gamma / alpha / epsilon / epsilon_min / epsilon_decay so they are saved in their
own fields (see agents/AgentData.py).
Train it with:  python train.py agents/seekers/dqn_seeker.py --opponent astar
Load a trained one with  <ClassName>.load("models/<file>.pkl")  or  load_agent("models/<file>.pkl").
See agents/AgentBase.py for the full interface and the helpers.
"""
