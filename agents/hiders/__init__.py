"""
Hider agents. Add one file per algorithm, e.g. agents/hiders/qlearning_hider.py:

    from agents import AgentBase
    from gridworld import HIDER

    class QLearningHider(AgentBase):
        algo, role = "qlearning", HIDER

        def __init__(self, role=None, seed=None, config=None, gamma=0.9, alpha=0.1, epsilon=1.0,
                     epsilon_min=0.05, epsilon_decay=0.999):
            super().__init__(role, seed, config, gamma=gamma, alpha=alpha, epsilon=epsilon,
                             epsilon_min=epsilon_min, epsilon_decay=epsilon_decay)
            self.q_table = {}                     # anything the agent sets is saved by save()

        def choose_action(self, obs): ...         # explore if self.training, otherwise play your best
        def observe(self, reward): ...            # reward for the last action
        def end_episode(self): ...                # final update, epsilon decay, ...

Name these settings gamma / alpha / epsilon / epsilon_min / epsilon_decay so they are saved in their
own fields (see agents/AgentData.py).
Train it with:  python -m agents.train agents/hiders/qlearning_hider.py --opponent random
Load a trained one with  <ClassName>.load("models/<file>.pkl")  or  load_agent("models/<file>.pkl").
See agents/AgentBase.py for the full interface and the helpers.
"""
