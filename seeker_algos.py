"""
Seekers for the comparison  Q-learning (a table)  vs  DQN (a neural network).

Both share everything except HOW Q(state, action) is stored and updated:
  - the same map memory (built from the seeker's own observations),
  - the same legal-action rule, epsilon-greedy exploration, rewards and training-only exploration bonuses.

    seeker.train_act(obs) -> action    pick an action while training (epsilon-greedy)
    seeker.observe(reward)             tell it the reward for that action
    seeker.end_episode()               episode over: finish learning, decay epsilon
    seeker.act(obs) -> action          greedy action, used when playing (play.py)
    seeker.save(path) / load_seeker(algo)
"""
import os
import pickle
from collections import deque

import numpy as np

from agents import _MapMemory            # the map the seeker builds from its own observations
from gridworld import DIRS, EAT, FOOD, ICE, LEAP, N_ACTIONS, OPEN, TRAP, TRAP_ACT, WAIT, WALL

MODEL_DIR = "models"


def model_path(algo):
    return os.path.join(MODEL_DIR, f"{algo}.pkl")


# --------------------------------------------------------------------------- what the seeker may do
def legal_actions(obs, use_trap=False, allow_wait=False):
    """Actions that can do something. Illegal ones (eating on bare ground, leaping without the ability...) are never
    tried, so the seeker can't 'look like it is waiting' by picking an action that does nothing."""
    R = obs["view"].shape[0] // 2
    acts = list(DIRS)                                                     # the 4 moves
    if obs["can_leap"]:
        acts.append(LEAP)
    if obs["view"][R, R] == FOOD:
        acts.append(EAT)
    if use_trap and obs["can_trap"]:
        acts.append(TRAP_ACT)
    if allow_wait:
        acts.append(WAIT)
    return acts


# --------------------------------------------------------------------------- shared base class
class SeekerBase:
    algo, label, default_alpha = "base", "Base", 0.1
    allow_wait = False       # waiting is free (costs no energy), so an undertrained seeker learns to stand still
    use_trap = False         # the seeker may also lay traps if True (usually only useful for the hider)
    explore_bonus = 0.02     # training only: reward per newly discovered map cell (gives exploring a learning signal)
    sight_bonus = 0.5        # training only: reward for spotting the hider (again) after losing sight of it

    def __init__(self, gamma=0.9, alpha=None, epsilon=1.0, eps_min=0.05, eps_decay=0.999, seed=None):
        self.gamma = gamma
        self.alpha = self.default_alpha if alpha is None else alpha
        self.epsilon, self.eps_min, self.eps_decay = epsilon, eps_min, eps_decay
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):                                 # start of an episode (learned values are kept)
        self.episode = []                            # [state, action, reward] for this episode
        self.mem = _MapMemory()                      # dead-reckoned map + where the hider was last seen

    # ---- the state the seeker sees: observation + memory ----
    def memory_feats(self, obs):
        """(chase, explore, food): first move (0-3, or None) along the shortest path to where the hider was last seen /
        to the nearest unexplored area / to remembered food (only when energy is low). Call once per step."""
        mem = self.mem
        mem.update(obs)
        chase = None
        if mem.hider is not None and mem.t - mem.hider[1] <= 25 and mem.hider[0] != mem.pos:
            chase = mem.step_to(mem.hider[0])
        explore = mem.explore_step()
        food = mem.step_to_nearest(FOOD) if obs["energy"] <= 3 else None
        return (chase, explore, food)

    # ---- implemented by Q-learning / DQN ----
    def encode(self, obs):          raise NotImplementedError    # observation -> state (table key / network input)
    def values(self, s):            raise NotImplementedError    # state -> array of N_ACTIONS action values
    def update_previous(self, s, legal): raise NotImplementedError   # learn from the previous step now that s is known
    def finish_episode(self):       pass                          # learn from the last step (no next state)
    def save(self, path):           raise NotImplementedError

    # ---- shared behaviour ----
    def legal(self, obs):
        return legal_actions(obs, self.use_trap, self.allow_wait)

    def best(self, s, legal):
        """Highest-value LEGAL action; ties (e.g. a state never seen before) are broken at random."""
        q = np.asarray(self.values(s))[legal]
        return int(legal[int(self.rng.choice(np.flatnonzero(q == q.max())))])

    def act(self, obs):                              # greedy (no exploring): used in play.py
        a = self.best(self.encode(obs), self.legal(obs))
        self.mem.remember_action(obs, a)
        return a

    def train_act(self, obs):                        # epsilon-greedy: used while training
        s, legal = self.encode(obs), self.legal(obs)
        a = int(self.rng.choice(legal)) if self.rng.random() < self.epsilon else self.best(s, legal)
        if self.episode:                             # what the PREVIOUS action discovered is its exploration bonus
            self.episode[-1][2] += self.explore_bonus * self.mem.new_cells + self.sight_bonus * self.mem.just_spotted
        self.mem.remember_action(obs, a)
        self.update_previous(s, legal)
        self.episode.append([s, a, 0.0])
        return a

    def observe(self, reward):
        self.episode[-1][2] += reward

    def end_episode(self):
        self.finish_episode()
        self.reset()
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def size_info(self):
        return ""


# --------------------------------------------------------------------------- Q-learning: a table
def get_state(obs, memory=(None, None, None)):
    """Small, egocentric state for the table (relative to the seeker, so grid size doesn't matter).
    Hider visible : (its exact offset, which neighbours are walls, can I leap straight at it?)
    Not visible   : (memory features, which neighbours are walls, standing on food?, low energy?)"""
    R = obs["view"].shape[0] // 2
    walls = tuple(int(obs["view"][R + dr, R + dc] in (-1, WALL)) for dr, dc in DIRS.values())   # 4 neighbours
    hit = np.argwhere(obs["other"] == 1)
    if len(hit):
        dr, dc = int(hit[0][0]) - R, int(hit[0][1]) - R
        fr, fc = DIRS[obs["facing"]] if obs["facing"] in DIRS else (0, 0)
        lined_up = int(bool(obs["can_leap"]) and any((dr, dc) == (fr * k, fc * k) for k in range(2, 4)))
        return ("see", (dr, dc), walls, lined_up)
    return ("memory", memory, walls, int(obs["view"][R, R] == FOOD), int(obs["energy"] <= 3))


class QLearningSeeker(SeekerBase):
    """Q-learning (off-policy TD): Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)), stored in a table."""
    algo, label, default_alpha = "qlearning", "Q-learning", 0.1

    def __init__(self, *args, **kw):
        self.Q = {}                                  # state -> array of N_ACTIONS action values
        super().__init__(*args, **kw)

    def encode(self, obs):
        return get_state(obs, self.memory_feats(obs))

    def q(self, s):
        return self.Q.setdefault(s, np.zeros(N_ACTIONS))

    def values(self, s):
        return self.q(s)

    def update_previous(self, s, legal):
        if self.episode:
            ps, pa, pr = self.episode[-1]
            target = pr + self.gamma * np.max(self.q(s)[legal])       # best next LEGAL action, not the one we take
            self.q(ps)[pa] += self.alpha * (target - self.q(ps)[pa])

    def finish_episode(self):
        if self.episode:                             # last step has no next state: the target is just the reward
            ps, pa, pr = self.episode[-1]
            self.q(ps)[pa] += self.alpha * (pr - self.q(ps)[pa])

    def size_info(self):
        return f"{len(self.Q)} states"

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"algo": self.algo, "Q": self.Q}, f)


# --------------------------------------------------------------------------- DQN: a neural network
_TERRAIN = (-1, OPEN, WALL, TRAP, ICE, FOOD)         # -1 = outside the map


def encode_vector(obs, memory):
    """The observation as one flat vector of numbers for the network (same information the table gets, plus the raw window)."""
    view = obs["view"]
    terrain = np.stack([(view == c) for c in _TERRAIN]).astype(np.float32).ravel()      # one-hot terrain, per cell
    other = np.asarray(obs["other"], dtype=np.float32).ravel()                           # where the hider is (if visible)
    facing = np.zeros(4, np.float32)
    if obs["facing"] in DIRS:
        facing[obs["facing"]] = 1
    scalars = np.array([min(obs["energy"] / 20.0, 2.0), obs["stalled"] / 3.0,
                        float(obs["special"]), float(obs["can_trap"]), float(obs["can_leap"])], np.float32)
    mem = np.zeros(15, np.float32)                                                       # chase / explore / food: 4 moves + none
    for i, m in enumerate(memory):
        mem[i * 5 + (4 if m is None else int(m))] = 1
    return np.concatenate([terrain, other, facing, scalars, mem])


class DQNSeeker(SeekerBase):
    """DQN: Q(s,.) is a small neural network. Learns from random batches of past steps (replay buffer) toward targets
    from a slowly updated copy of the network (target network). Needs PyTorch."""
    algo, label, default_alpha = "dqn", "DQN", 1e-3

    def __init__(self, gamma=0.9, alpha=None, buffer_size=20000, batch=64, warmup=500, target_every=250,
                 train_every=2, hidden=128, **kw):
        try:
            import torch
        except ImportError as e:
            raise ImportError("DQN needs PyTorch: pip install torch") from e
        self.torch = torch
        torch.set_num_threads(1)                     # a network this small trains faster on one thread
        self.batch, self.warmup, self.target_every, self.train_every, self.hidden = batch, warmup, target_every, train_every, hidden
        self.buffer = deque(maxlen=buffer_size)      # (state, action, reward, next state, next legal mask, done)
        self.steps, self.last_loss = 0, None
        self.net = self.target = self.opt = None
        super().__init__(gamma=gamma, alpha=alpha, **kw)

    def _build(self, dim):
        nn, torch = self.torch.nn, self.torch
        torch.manual_seed(int(self.rng.integers(1 << 30)))
        make = lambda: nn.Sequential(nn.Linear(dim, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.hidden), nn.ReLU(),
                                     nn.Linear(self.hidden, N_ACTIONS))
        self.in_dim, self.net, self.target = dim, make(), make()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.alpha)

    def encode(self, obs):
        vec = encode_vector(obs, self.memory_feats(obs))
        if self.net is None:
            self._build(len(vec))
        return vec

    def values(self, s):
        with self.torch.no_grad():
            return self.net(self.torch.from_numpy(s).unsqueeze(0))[0].numpy()

    def _push(self, s, a, r, s2, legal2, done):
        mask = np.zeros(N_ACTIONS, bool)
        mask[legal2] = True
        self.buffer.append((s, a, r, s2, mask, done))
        self.steps += 1
        if len(self.buffer) >= self.warmup and self.steps % self.train_every == 0:
            self._learn()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def update_previous(self, s, legal):
        if self.episode:
            ps, pa, pr = self.episode[-1]
            self._push(ps, pa, pr, s, legal, False)

    def finish_episode(self):
        if self.episode:                             # last step: terminal transition (no next state)
            ps, pa, pr = self.episode[-1]
            self._push(ps, pa, pr, ps, list(range(N_ACTIONS)), True)

    def _next_value(self, s2, m2):
        """Value of the next state used in the training target. DQN: the target network both picks the best next legal
        action and says how good it is. (Double DQN overrides this.)"""
        return self.target(s2).masked_fill(~m2, -1e9).max(1).values

    def _learn(self):
        torch = self.torch
        idx = self.rng.choice(len(self.buffer), self.batch, replace=False)
        s, a, r, s2, m2, d = zip(*[self.buffer[i] for i in idx])
        s, s2 = torch.from_numpy(np.stack(s)), torch.from_numpy(np.stack(s2))
        a, r = torch.tensor(a), torch.tensor(r, dtype=torch.float32)
        m2, d = torch.from_numpy(np.stack(m2)), torch.tensor(d, dtype=torch.float32)
        q = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = r + self.gamma * (1 - d) * self._next_value(s2, m2)
        loss = torch.nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.last_loss = float(loss.detach())

    def size_info(self):
        return f"{len(self.buffer)} steps in buffer, loss {self.last_loss if self.last_loss is None else round(self.last_loss, 3)}"

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.torch.save({"algo": self.algo, "in_dim": self.in_dim, "hidden": self.hidden,
                         "state_dict": self.net.state_dict()}, path)


class DoubleDQNSeeker(DQNSeeker):
    """Double DQN: same as DQN, but the ONLINE network picks the best next action and the TARGET network evaluates it.
    Splitting 'choose' and 'evaluate' reduces DQN's tendency to over-estimate Q-values (max over noisy estimates is biased up)."""
    algo, label = "ddqn", "Double DQN"

    def _next_value(self, s2, m2):
        best = self.net(s2).masked_fill(~m2, -1e9).argmax(1, keepdim=True)      # online network chooses the action
        return self.target(s2).gather(1, best).squeeze(1)                        # target network evaluates it


# --------------------------------------------------------------------------- registry + loading
ALGOS = {"qlearning": QLearningSeeker, "dqn": DQNSeeker, "ddqn": DoubleDQNSeeker}


def load_seeker(algo, path=None):
    """Load a trained seeker for play.py (greedy: epsilon = 0)."""
    path = path or model_path(algo)
    if algo in ("dqn", "ddqn"):
        agent = ALGOS[algo](epsilon=0.0, eps_min=0.0)
        data = agent.torch.load(path, weights_only=False)
        agent.hidden = data["hidden"]
        agent._build(data["in_dim"])
        agent.net.load_state_dict(data["state_dict"])
        agent.net.eval()
        return agent
    with open(path, "rb") as f:
        data = pickle.load(f)
    agent = ALGOS[algo](epsilon=0.0, eps_min=0.0)
    agent.Q = data["Q"]
    return agent