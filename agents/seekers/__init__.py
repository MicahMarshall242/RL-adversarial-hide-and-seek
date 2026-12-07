"""
Seeker agents. Add one file per algorithm, e.g. agents/seekers/dqn_seeker.py:

    from agents import AgentBase
    from gridworld import SEEKER

    class DQNSeeker(AgentBase):
        algo, role = "dqn", SEEKER

        def __init__(self, role=None, seed=None, config=None, gamma=0.99, alpha=1e-3, epsilon=1.0, hidden=128):
            super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon, hidden=hidden)
            self.q_net = ...                      # anything the agent sets is saved by save()
            self.optimizer = ...

        def choose_action(self, obs): ...         # explore if self.training, otherwise play your best
        def observe(self, reward): ...            # reward for the last action
        def end_episode(self): ...                # final update, epsilon decay, ...

Name these settings gamma / alpha / epsilon / epsilon_min / epsilon_decay so they are saved in their
own fields (see agents/AgentData.py).
Train it with:  python -m agents.train agents/seekers/dqn_seeker.py --opponent astar
Load a trained one with  <ClassName>.load("models/<file>.pkl")  or  load_agent("models/<file>.pkl").
See agents/AgentBase.py for the full interface and the helpers.
"""
