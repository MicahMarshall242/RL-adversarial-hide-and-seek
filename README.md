# RL-adversarial-hide-and-seek

#Description

## Setup

    pip install -r requirments.txt     # numpy, pygame


## Play

    python play.py              # asks for the hyperparameters, then lets you pick hider / seeker / watch
    python play.py --defaults   # skip the prompts (grid size is still asked: it is required)

| Key | Action |
|---|---|
| arrows / WASD | move |
| SPACE | wait |
| E | eat (on a food cell) |
| X | special: trap (hider) / leap (seeker) |
| F | fog of war on/off (watch mode: cycles full map / hider view / seeker view) |
| R | new game after an episode ends |
| ESC or Q | quit |

The bottom caption shows the status of your special move (ready, no ability this episode, need more energy, can't place here).

### Hyperparameters asked at start

| Prompt | Meaning | Default |
|---|---|---|
| Grid size n | n x n world. **Required, 20-100** (the visuals need a big world) | none |
| Energy limit | max energy | 10 |
| Energy interval | active steps until 1 energy is lost | 20 |
| Wall density / glob size | fraction of walls / 0 = scattered, 1 = big blobs | 0.15 / 0.5 |
| Ice density / glob size | fraction of ice / 0 = scattered, 1 = big patches | 0.10 / 0.5 |
| Food supply | number of food cells | 10 |
| Food respawn interval | steps until an eaten cell regrows | 25 |
| Special-ability chance | probability the hider / seeker has its special this episode | 1.0 / 1.0 |

To change a default, edit the number in the `GROUPS` table in `play.py`. Everything else (step limit, view range, rewards, ...)
lives in the `GridConfig` dataclass at the top of `gridworld.py` (e.g. `max_steps = 1000`, `view_range = {hider: 3, seeker: 3}`).
Note that values asked by `play.py` override the matching `GridConfig` values.

## Rules

- **Terrain:** open, wall, ice, trap, food. Walls and ice come from smooth noise (exact density, glob size = blob size). Walls never
  disconnect the map (union-find + carved corridors). Moving into a wall does nothing.
- **Ice:** moving off an ice cell slips with probability 0.3 (extra cell forward 10%, sideways 20%).
- **Energy:** each agent has its own countdown and loses 1 energy every `energy_interval` *active* steps. Moving, eating and using a
  special count; **waiting and being frozen in a trap do not**. At 0 energy the agent starves and **the episode ends**.
- **Food:** `food_ratio` (default 0.05) of all cells start with food, so bigger maps get more (20 on a 20x20 map). Eating
  refills energy completely and gives reward `1 / (1 + energy)`.
  The cell regrows after `food_respawn` steps. Eating on a non-food cell costs 0.1.
- **Hider special = trap:** costs 2 energy, placed on the hider's own bare-grass cell, and only where there is still a free way around
  it. An agent that steps on it is frozen for 3 steps, then the trap is gone.
- **Seeker special = leap:** costs 2 energy, jumps 3 cells in the facing direction (stops at walls, catches the hider if it passes it).
- **Episode end / outcome** (`info[agent]["outcome"]`):

| outcome | rewards |
|---|---|
| `caught` | seeker +10, hider -10 |
| `hider_starved` | same as caught |
| `seeker_starved` | hider +0.1 per step, seeker -10 |
| `timeout` (step limit) | hider +0.1 per step, seeker -10 |

  (If both starve on the same step the hider wins.) `info[agent]["hider_lost"]` is True for the first two outcomes.
- **Partial observability:** each agent only sees a square window around itself (Chebyshev radius `view_range`, default 3) and the
  other agent only if it is inside that window.

## Files

| File | What it is |
|---|---|
| `gridworld.py` | the environment: `HideSeekEnv`, `GridConfig` |
| `visuals.py` | pygame renderer (grass world, walls/ice, food, H / S tokens, fog) |
| `play.py` | terminal prompts + playable game; `make_agents` chooses the computer opponents |
| `agents/AgentBase.py` | `AgentBase`: the methods every agent has, observation/action helpers; `save` / `load` / `load_agent` |
| `agents/AgentData.py` | `AgentData`: the fixed format an agent is saved in (common settings, hyperparameters, other data) |
| `agents/BaselineAgents.py` | `RandomAgent` (either role), `AStarHider` and `AStarSeeker` (plan with A* on the full map) |
| `training.py`, `train.py` | training / evaluation loop and its command line |
| `plots.py` | plots a training run's history: rolling-average reward and an action heatmap |
| `agents/hiders/`, `agents/seekers/` | one file per algorithm, per role |

## Adding and training an agent

Each algorithm is one new file in `agents/hiders/` or `agents/seekers/` (template in that folder's `__init__.py`):
subclass `AgentBase`, set `algo` and `role`, pass hyperparameters to `super().__init__` (so `load()` can rebuild the agent) and also assign them as typed attributes yourself (`self.gamma: float = gamma`), and implement `choose_action` (plus `update(obs, action, reward, next_obs, done)` / `end_episode` for learning). No other file needs editing.

    python train.py agents/seekers/dqn_seeker.py --opponent astar --param gamma=0.95
        # saves models/seeker_dqn.pkl, models/seeker_dqn_best.pkl, models/seeker_dqn_history.json
    python train.py agents/hiders/qlearning_hider.py --opponent models/seeker_dqn.pkl
    python train.py --resume models/seeker_dqn.pkl --episodes 2000
    python plots.py models/seeker_dqn_history.json          # --save run.png to write an image
    python play.py                       # trained models appear in the opponent menu

## Environment API

    from gridworld import *
    env = HideSeekEnv(GridConfig(size=30, seed=0))
    obs, infos = env.reset()
    while env.agents:                                   # becomes [] when the episode ends
        actions = {"hider": hider.choose_action(obs["hider"]), "seeker": seeker.choose_action(obs["seeker"])}
        obs, rewards, terminations, truncations, infos = env.step(actions)

- Actions: `LEFT=0, RIGHT=1, UP=2, DOWN=3, WAIT=4, EAT=5, SPECIAL=6`
- `obs[agent]` is a dict: `view` (window of cell types, -1 = outside the map), `other` (1 where the other agent is visible), `energy`,
  `stalled`, `facing`, `special` (has the ability), `can_trap`.
- `HideSeekEnv.obs_key(obs)` turns an observation into a hashable tuple for Q-tables / MC returns.
  The full 7x7 window is a very large state space, so train on small grids or compress the state.
- `infos[agent]` has `outcome`, `caught`, `hider_lost`, `note` (feedback text), and the true positions (for display/debugging; learning agents use only their observation).
- `env.render()` draws with pygame (`render_mode="human"` or `"rgb_array"`); `env.render_ascii()` prints a text map.
