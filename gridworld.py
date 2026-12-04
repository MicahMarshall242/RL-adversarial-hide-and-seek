"""
Adversarial Hide & Seek gridworld (plain Python + numpy; pygame only for the window).

    env = HideSeekEnv(GridConfig(size=12, seed=0))
    obs, infos = env.reset()
    while env.agents:                       # empty once the episode ends
        obs, rewards, terminations, truncations, infos = env.step({"hider": a1, "seeker": a2})

obs[agent] is a dict (egocentric window + own status); dicts are keyed by "hider" / "seeker".
Run `python play.py` to set hyperparameters in the terminal and play.

Cell types : OPEN, WALL, TRAP, ICE, FOOD
Energy     : -1 every `energy_interval` ACTIVE steps per agent (timer resets after each loss). Waiting or being
             frozen in a trap does not advance the timer, so a still agent keeps its energy. Special moves cost extra.
             An agent whose energy reaches 0 starves and the episode ends: a starved hider loses (like being
             caught), a starved seeker loses (like a time-out). info[...]['outcome'] says which happened.
Actions    : LEFT, RIGHT, UP, DOWN, WAIT, EAT, TRAP, LEAP
             TRAP = place a trap on your own cell, LEAP = jump up to 3 cells in your facing direction.
             BOTH agents can do BOTH; each costs `special_cost` energy. An agent either has the special abilities
             this episode or not (chance `special_prob[agent]`), and then it has both.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- constants
OPEN, WALL, TRAP, ICE, FOOD = range(5)
CELL_NAMES = ["open", "wall", "trap", "ice", "food"]
LEFT, RIGHT, UP, DOWN, WAIT, EAT, TRAP_ACT, LEAP = range(8)
ACTION_NAMES = ["left", "right", "up", "down", "wait", "eat", "trap", "leap"]
N_ACTIONS = 8
DIRS = {LEFT: (0, -1), RIGHT: (0, 1), UP: (-1, 0), DOWN: (1, 0)}  # (d_row, d_col)
PERP = {LEFT: (UP, DOWN), RIGHT: (UP, DOWN), UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT)}
HIDER, SEEKER = "hider", "seeker"


# ----------------------------------------------------------------------------- config
@dataclass
class GridConfig:
    # map
    size: int = 12                  # n x n grid
    wall_density: float = 0.15      # fraction of all cells that are walls (0..1)
    wall_glob: float = 0.5          # 0 = scattered single cells, 1 = a few big blobs
    ice_density: float = 0.10       # fraction of all cells that are ice
    ice_glob: float = 0.5
    # food
    n_food: int = 8                 # food supply
    food_respawn: int = 25          # steps until an eaten cell regrows
    food_scale: float = 10.0        # eating restores max(1, round(food_scale / (1 + energy))): lower energy -> bigger gain
    # energy
    max_energy: int = 10
    energy_interval: int = 10       # active (non-WAIT, not frozen) steps until the agent loses 1 energy; timer resets on each loss
    special_cost: int = 2
    # dynamics
    trap_stall: int = 3             # steps an agent is frozen after entering a trap
    trap_consumed: bool = True      # trap disappears once triggered
    ice_slip: float = 0.3           # P(slip) when moving off an ice cell
    leap_dist: int = 3
    special_prob: dict = field(default_factory=lambda: {HIDER: 1.0, SEEKER: 1.0})  # P(agent has SPECIAL this episode)
    # observability
    view_range: dict = field(default_factory=lambda: {HIDER: 3, SEEKER: 3})  # Chebyshev radius
    # episode
    max_steps: int = 1000
    min_spawn_dist: int | None = None  # min Manhattan distance between agents at reset (None -> size // 2)
    # rewards
    catch_reward: float = 10.0      # seeker +, hider -
    timeout_penalty: float = 10.0   # seeker - if hider survives to max_steps
    survive_reward: float = 0.1     # hider + per step survived
    eat_scale: float = 1.0          # eat reward = eat_scale / (1 + energy)
    empty_eat_penalty: float = 0.1  # eating on a non-food cell
    shaping: float = 0.0            # training aid (0 = off): seeker gets shaping * (distance closed to the hider) on steps
                                    # where the hider is inside the seeker's view window
    seed: int | None = None


# ----------------------------------------------------------------------------- union-find
class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


# ----------------------------------------------------------------------------- environment
class HideSeekEnv:
    metadata = {"name": "hide_seek_v0", "render_modes": ["human", "rgb_array", "ansi"]}

    def __init__(self, config: GridConfig | None = None, render_mode: str | None = None):
        self.cfg = config or GridConfig()
        self.render_mode = render_mode
        self.auto_render = True            # play.py turns this off and draws each frame itself
        self.possible_agents = [HIDER, SEEKER]
        self.agents: list[str] = []
        self.rng = np.random.default_rng(self.cfg.seed)
        self.grid: np.ndarray | None = None
        self.state: dict = {}
        self.t = 0
        self.notes: dict = {}
        self._renderer = None
        self.map_id = 0

    # ------------------------------------------------------------------ map generation
    def _noise(self, glob: float) -> np.ndarray:
        """Smooth value noise in [0,1]; glob in [0,1] controls blob size."""
        n = self.cfg.size
        k = max(2, int(round(n * (1.0 - glob))) + 1)       # coarse lattice resolution
        coarse = self.rng.random((k, k))
        xs, ks = np.linspace(0, k - 1, n), np.arange(k)
        tmp = np.array([np.interp(xs, ks, coarse[:, j]) for j in range(k)]).T   # (n, k)
        return np.array([np.interp(xs, ks, tmp[i]) for i in range(n)])          # (n, n)

    def _components(self, grid: np.ndarray, blocked: tuple = (WALL,)) -> list[list[tuple[int, int]]]:
        """Connected regions of cells whose type is not in `blocked` (union-find)."""
        n = self.cfg.size
        uf = UnionFind(n * n)
        for r in range(n):
            for c in range(n):
                if grid[r, c] in blocked:
                    continue
                if c + 1 < n and grid[r, c + 1] not in blocked:
                    uf.union(r * n + c, r * n + c + 1)
                if r + 1 < n and grid[r + 1, c] not in blocked:
                    uf.union(r * n + c, (r + 1) * n + c)
        groups: dict[int, list] = {}
        for r in range(n):
            for c in range(n):
                if grid[r, c] not in blocked:
                    groups.setdefault(uf.find(r * n + c), []).append((r, c))
        return list(groups.values())

    def can_place_trap(self, pos: tuple) -> bool:
        """A trap may go on an open cell only if (a) at least one neighbouring cell stays free (not wall/trap)
        and (b) the trap does not split the free space, so there is always a way to walk around it."""
        n, g = self.cfg.size, self.grid
        r, c = pos
        if g[r, c] != OPEN:
            return False
        free_nb = sum(1 for dr, dc in DIRS.values()
                      if 0 <= r + dr < n and 0 <= c + dc < n and g[r + dr, c + dc] not in (WALL, TRAP))
        if free_nb == 0:
            return False
        ring = [(r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        if all(0 <= a < n and 0 <= b < n and g[a, b] not in (WALL, TRAP) for a, b in ring):
            return True                       # fast path: surrounded by free cells, nothing can be split
        blocked = (WALL, TRAP)
        before = len(self._components(g, blocked))
        trial = g.copy()
        trial[r, c] = TRAP
        return len(self._components(trial, blocked)) <= before

    @staticmethod
    def _carve(grid: np.ndarray, a: tuple, b: tuple):
        r, c = a
        while r != b[0]:
            r += 1 if b[0] > r else -1
            grid[r, c] = OPEN if grid[r, c] == WALL else grid[r, c]
        while c != b[1]:
            c += 1 if b[1] > c else -1
            grid[r, c] = OPEN if grid[r, c] == WALL else grid[r, c]

    def _generate_map(self) -> np.ndarray:
        n, cfg = self.cfg.size, self.cfg
        grid = np.zeros((n, n), dtype=np.int8)
        # walls: top-m cells of a smooth noise field (exact density, blobby)
        m = int(round(cfg.wall_density * n * n))
        m = max(0, min(m, n * n - max(4, cfg.n_food + 2)))   # always leave room for agents and food
        order = np.argsort(-self._noise(cfg.wall_glob).ravel())
        grid.ravel()[order[:m]] = WALL
        # connectivity: union-find; carve a corridor from the smallest region to the rest
        while True:
            comps = self._components(grid)
            if len(comps) <= 1:
                break
            comps.sort(key=len)
            small = np.array(comps[0])
            rest = np.array([cell for comp in comps[1:] for cell in comp])
            d = np.abs(small[:, None, :] - rest[None, :, :]).sum(-1)
            i, j = np.unravel_index(d.argmin(), d.shape)
            self._carve(grid, tuple(int(x) for x in small[i]), tuple(int(x) for x in rest[j]))
        # ice: top-m cells of an independent noise field among non-walls
        m_ice = min(int(round(cfg.ice_density * n * n)), int((grid != WALL).sum()))
        score = self._noise(cfg.ice_glob)
        score[grid == WALL] = -1.0
        order = np.argsort(-score.ravel())
        grid.ravel()[order[:m_ice]] = ICE
        return grid

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg = self.cfg
        self.grid = self._generate_map()
        self.base_grid = self.grid.copy()
        self.map_id += 1                          # tells the renderer to redraw the terrain
        self.agents = list(self.possible_agents)
        self.t = 0

        open_cells = [tuple(int(x) for x in p) for p in np.argwhere(self.grid != WALL)]  # walkable (open or ice)
        h = open_cells[self.rng.integers(len(open_cells))]
        min_d = cfg.min_spawn_dist if cfg.min_spawn_dist is not None else cfg.size // 2
        far = [p for p in open_cells if abs(p[0] - h[0]) + abs(p[1] - h[1]) >= min_d]
        if not far:
            far = [max(open_cells, key=lambda p: abs(p[0] - h[0]) + abs(p[1] - h[1]))]
        s = far[self.rng.integers(len(far))]

        self.state = {}
        for name, pos in ((HIDER, h), (SEEKER, s)):
            self.state[name] = {
                "pos": pos,
                "energy": cfg.max_energy,
                "tick": 0,
                "stall": 0,
                "facing": int(self.rng.integers(4)),
                "has_special": bool(self.rng.random() < cfg.special_prob[name]),
            }
        # food
        spots = [p for p in open_cells if p not in (h, s)]
        self.food_timers: dict = {}
        k = min(cfg.n_food, len(spots))
        for idx in self.rng.choice(len(spots), size=k, replace=False):
            self.grid[spots[idx]] = FOOD
        return ({a: self._obs(a) for a in self.agents}, {a: self._info(a) for a in self.agents})

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _other(name: str) -> str:
        return SEEKER if name == HIDER else HIDER

    def _move(self, name: str, d: int, dist: int) -> bool:
        """Move up to `dist` cells in direction d; stop at walls/edges. True if it hits the other agent."""
        n = self.cfg.size
        st, other = self.state[name], self.state[self._other(name)]
        dr, dc = DIRS[d]
        r, c = st["pos"]
        for _ in range(dist):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < n) or self.grid[nr, nc] == WALL:
                break
            r, c = nr, nc
            if (r, c) == other["pos"]:
                st["pos"] = (r, c)
                return True
        st["pos"] = (r, c)
        return False

    def _land(self, name: str):
        st = self.state[name]
        if self.grid[st["pos"]] == TRAP:
            st["stall"] = self.cfg.trap_stall
            if self.cfg.trap_consumed:
                self.grid[st["pos"]] = OPEN

    def _dist(self) -> int:
        """Manhattan distance between the two agents."""
        (hr, hc), (sr, sc) = self.state[HIDER]["pos"], self.state[SEEKER]["pos"]
        return abs(hr - sr) + abs(hc - sc)

    def _act(self, name: str, action: int) -> tuple[float, bool]:
        """Apply one agent's action. Returns (reward, caught_other_or_got_caught)."""
        cfg, st = self.cfg, self.state[name]
        if st["stall"] > 0:                      # frozen by a trap: action ignored
            st["stall"] -= 1
            return 0.0, False
        reward = 0.0
        if action in DIRS:
            st["facing"] = action
            d, dist = action, 1
            if self.grid[st["pos"]] == ICE and self.rng.random() < cfg.ice_slip:
                k = int(self.rng.integers(3))    # slip: forward (extra cell) or to either side
                if k == 0:
                    dist = 2
                else:
                    d = PERP[action][k - 1]
            if self._move(name, d, dist):
                return reward, True
            self._land(name)
        elif action == EAT:
            if self.grid[st["pos"]] == FOOD:
                reward += cfg.eat_scale / (1 + st["energy"])
                gain = max(1, int(round(cfg.food_scale / (1 + st["energy"]))))
                st["energy"] = min(cfg.max_energy, st["energy"] + gain)
                self.grid[st["pos"]] = self.base_grid[st["pos"]]      # OPEN, or ICE if food grew on ice
                self.food_timers[st["pos"]] = cfg.food_respawn
            else:
                reward -= cfg.empty_eat_penalty
        elif action in (TRAP_ACT, LEAP):
            what = "trap" if action == TRAP_ACT else "leap"
            if not st["has_special"]:
                self.notes[name] = f"No {what} ability this episode."
            elif st["energy"] < cfg.special_cost:
                self.notes[name] = f"Not enough energy for a {what} (costs {cfg.special_cost})."
            elif action == TRAP_ACT:             # place a trap on the current (open) cell
                if self.grid[st["pos"]] != OPEN:
                    self.notes[name] = "Traps go on bare grass only (not on food, ice or an existing trap)."
                elif self.can_place_trap(st["pos"]):
                    self.grid[st["pos"]] = TRAP
                    st["energy"] -= cfg.special_cost
                    self.notes[name] = "Trap set! Step off it - you would be stalled too."
                else:
                    self.notes[name] = "Can't place a trap here: it needs a free cell to walk around it."
            else:                                # leap in the facing direction
                st["energy"] -= cfg.special_cost
                before = st["pos"]
                if self._move(name, st["facing"], cfg.leap_dist):
                    return reward, True
                moved = abs(st["pos"][0] - before[0]) + abs(st["pos"][1] - before[1])
                self.notes[name] = f"Leaped {moved} cell{'s' if moved != 1 else ''}!" if moved else "Leap blocked by a wall."
                self._land(name)
        return reward, False                     # WAIT / invalid special = no-op

    # ------------------------------------------------------------------ step
    def step(self, actions: dict):
        assert self.agents, "call reset() before step()"
        cfg = self.cfg
        rewards = {a: 0.0 for a in self.possible_agents}
        self.notes = {}
        caught = False
        dist_before = self._dist()
        active = {HIDER: False, SEEKER: False}   # did the agent act this step? (WAIT / trap-frozen steps don't count)
        for name in (HIDER, SEEKER):             # fixed resolution order
            a = int(actions.get(name, WAIT))
            active[name] = a != WAIT and self.state[name]["stall"] == 0
            r, caught = self._act(name, a)
            rewards[name] += r
            if caught:
                break

        if cfg.shaping and not caught:           # reward the seeker for closing in while it can see the hider
            (hr, hc), (sr, sc) = self.state[HIDER]["pos"], self.state[SEEKER]["pos"]
            if max(abs(hr - sr), abs(hc - sc)) <= cfg.view_range[SEEKER]:
                rewards[SEEKER] += cfg.shaping * (dist_before - self._dist())

        # energy clock; an agent at 0 energy starves and the episode ends
        starved = []
        for name in self.possible_agents:
            st = self.state[name]
            if active[name]:                     # each agent's own countdown, advanced only by its own actions
                st["tick"] += 1
            if st["tick"] >= cfg.energy_interval:
                st["tick"] = 0
                st["energy"] = max(0, st["energy"] - 1)
            if st["energy"] == 0 and not caught:
                starved.append(name)

        # food regrowth
        for pos in list(self.food_timers):
            self.food_timers[pos] -= 1
            if self.food_timers[pos] <= 0:
                del self.food_timers[pos]
                if self.grid[pos] == self.base_grid[pos]:
                    self.grid[pos] = FOOD

        self.t += 1
        hider_starved = HIDER in starved and SEEKER not in starved      # if both starve at once, the hider wins
        seeker_starved = SEEKER in starved
        timeout = (not caught) and (not starved) and self.t >= cfg.max_steps
        if caught or hider_starved:
            outcome = "caught" if caught else "hider_starved"
            rewards[SEEKER] += cfg.catch_reward
            rewards[HIDER] -= cfg.catch_reward
        else:
            outcome = "seeker_starved" if seeker_starved else ("timeout" if timeout else "running")
            rewards[HIDER] += cfg.survive_reward
            if timeout or seeker_starved:
                rewards[SEEKER] -= cfg.timeout_penalty
        terminated = caught or bool(starved)

        terminations = {a: terminated for a in self.possible_agents}
        truncations = {a: timeout for a in self.possible_agents}
        obs = {a: self._obs(a) for a in self.possible_agents}
        infos = {a: self._info(a) for a in self.possible_agents}
        for a in self.possible_agents:
            infos[a]["caught"] = caught
            infos[a]["outcome"] = outcome
            infos[a]["hider_lost"] = caught or hider_starved
        if terminated or timeout:
            self.agents = []
        if self.render_mode == "human" and self.auto_render:
            self.render()
        return obs, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------ observations
    def _obs(self, name: str) -> dict:
        R, n = self.cfg.view_range[name], self.cfg.size
        st, other = self.state[name], self.state[self._other(name)]
        size = 2 * R + 1
        view = np.full((size, size), -1, dtype=np.int8)      # -1 = outside the map
        seen = np.zeros((size, size), dtype=np.int8)         # 1 where the other agent is visible
        r0, c0 = st["pos"]
        for i in range(-R, R + 1):
            for j in range(-R, R + 1):
                rr, cc = r0 + i, c0 + j
                if 0 <= rr < n and 0 <= cc < n:
                    view[i + R, j + R] = self.grid[rr, cc]
                    if (rr, cc) == other["pos"]:
                        seen[i + R, j + R] = 1
        ready = st["has_special"] and st["stall"] == 0 and st["energy"] >= self.cfg.special_cost
        can_trap = ready and self.grid[st["pos"]] == OPEN and self.can_place_trap(st["pos"])
        can_leap = ready
        return {"view": view, "other": seen, "energy": st["energy"],
                "stalled": st["stall"], "facing": st["facing"], "special": int(st["has_special"]),
                "can_trap": int(can_trap), "can_leap": int(can_leap)}

    @staticmethod
    def obs_key(obs: dict) -> tuple:
        """Hashable key for tabular methods (Q-table / MC returns). Egocentric, so no absolute position."""
        return (tuple(obs["view"].ravel().tolist()), tuple(obs["other"].ravel().tolist()),
                int(obs["energy"]), int(obs["stalled"] > 0), int(obs["facing"]), int(obs["special"]),
                int(obs["can_trap"]), int(obs["can_leap"]))

    def _info(self, name: str) -> dict:
        st = self.state[name]   # full state exposed for scripted (A*) opponents / debugging only
        return {"pos": st["pos"], "energy": st["energy"], "other_pos": self.state[self._other(name)]["pos"],
                "note": self.notes.get(name, "")}

    # ------------------------------------------------------------------ rendering
    def render_ascii(self, fog_for: str | None = None) -> str:
        """Text map: # wall, ~ ice, T trap, F food, H hider, S seeker. With fog_for, unseen cells show '?'."""
        ch = {OPEN: ".", WALL: "#", TRAP: "T", ICE: "~", FOOD: "F"}
        rows = [[ch[int(v)] for v in row] for row in self.grid]
        if fog_for:
            R, (fr, fc) = self.cfg.view_range[fog_for], self.state[fog_for]["pos"]
            vis = lambda r, c: max(abs(r - fr), abs(c - fc)) <= R
            rows = [[rows[r][c] if vis(r, c) else "?" for c in range(self.cfg.size)] for r in range(self.cfg.size)]
        for name, sym in ((HIDER, "H"), (SEEKER, "S")):
            r, c = self.state[name]["pos"]
            if not fog_for or name == fog_for or vis(r, c):
                rows[r][c] = sym
        return "\n".join("".join(r) for r in rows)

    def render(self, fog_for: str | None = None, caption: str | None = None):
        """ansi/None -> text map. human -> pygame window. rgb_array -> image array.
        fog_for="hider"/"seeker" hides everything that agent cannot currently see."""
        if self.render_mode in (None, "ansi"):
            return self.render_ascii(fog_for)
        if self._renderer is None:
            from visuals import Renderer
            self._renderer = Renderer(self, self.render_mode)
        return self._renderer.draw(self, fog_for, caption)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None