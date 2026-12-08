"""
Hider agents. Add one file per algorithm, e.g. agents/hiders/qlearning_hider.py:

    from agents import AgentBase
    from gridworld import HIDER, GridConfig, Observation, ObservationKey

    class QLearningHider(AgentBase):
        algo, role = "qlearning", HIDER

        def __init__(self, role: str | None = None, seed: int | None = None, config: GridConfig | None = None,
                     gamma: float = 0.9, alpha: float = 0.1, epsilon: float = 1.0) -> None:
            super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon)  # recorded for load()
            self.gamma: float = gamma             # the agent keeps its own typed attributes
            self.alpha: float = alpha
            self.epsilon: float = epsilon
            self.q_table: dict[ObservationKey, npt.NDArray[np.float64]] = {}   # everything set is saved

        def choose_action(self, obs: Observation) -> int: ...     # explore if self.training, else play your best
        def update(self, obs: Observation, action: int, reward: float, next_obs: Observation,
                   done: bool) -> None: ...      # learn from one (s, a, r, s', done)
        def end_episode(self) -> None: ...       # epsilon decay, ...

Name these settings gamma / alpha / epsilon / epsilon_min / epsilon_decay so they are saved in their
own fields (see agents/AgentData.py).
Train it with:  python train.py agents/hiders/qlearning_hider.py --opponent random
Load a trained one with  <ClassName>.load("models/<file>.pkl")  or  load_agent("models/<file>.pkl").
See agents/AgentBase.py for the full interface and the helpers.
"""
