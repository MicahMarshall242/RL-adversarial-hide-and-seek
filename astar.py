"""
A* hider agent (the opponent the seeker is trained against).

Unlike the other agents this one is an ORACLE: they read the full map and both positions straight from the
environment, so it is a strong, full-information opponent for the learned seeker.
Same interface as every agent:  act(obs) -> int,  reset().
"""
from __future__ import annotations

import heapq

import numpy as np

from gridworld import DIRS, EAT, FOOD, HIDER, ICE, SEEKER, TRAP, TRAP_ACT, WAIT, WALL

MOVES = list(DIRS)          # the 4 move actions


def astar(grid, start, goal, avoid_traps=True, ice_cost=1.5):
    """Shortest path start -> goal over `grid` (list of cells, excluding start), or None. Ice costs more (slips)."""
    n = grid.shape[0]
    blocked = (WALL, TRAP) if avoid_traps else (WALL,)
    h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    heap, best, came = [(h(start), 0.0, start)], {start: 0.0}, {}
    while heap:
        _, g, cur = heapq.heappop(heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1][1:]
        if g > best[cur]:
            continue
        for dr, dc in DIRS.values():
            nb = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nb[0] < n and 0 <= nb[1] < n):
                continue
            if grid[nb] in blocked and nb != goal:
                continue
            ng = g + (ice_cost if grid[nb] == ICE else 1.0)
            if ng < best.get(nb, 1e9):
                best[nb], came[nb] = ng, cur
                heapq.heappush(heap, (ng + h(nb), ng, nb))
    return None


def _bfs_dist(grid, src):
    n = grid.shape[0]
    dist = np.full((n, n), 10 ** 6, dtype=np.int32)
    dist[src] = 0
    q = [src]
    for cur in q:
        for dr, dc in DIRS.values():
            nb = (cur[0] + dr, cur[1] + dc)
            if 0 <= nb[0] < n and 0 <= nb[1] < n and grid[nb] != WALL and dist[nb] > dist[cur] + 1:
                dist[nb] = dist[cur] + 1
                q.append(nb)
    return dist


def _step_action(cur, nxt):
    d = (nxt[0] - cur[0], nxt[1] - cur[1])
    for a, v in DIRS.items():
        if v == d:
            return a
    return WAIT


class _AStarBase:
    def __init__(self, env, name, seed=None):
        self.env, self.name = env, name
        self.other = SEEKER if name == HIDER else HIDER
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def _me(self):
        return self.env.state[self.name]

    def _opp(self):
        return self.env.state[self.other]

    def _go(self, target):
        me = tuple(self._me()["pos"])
        path = astar(self.env.grid, me, tuple(target)) if me != tuple(target) else []
        return _step_action(me, path[0]) if path else WAIT

    def _nearest_food(self):
        me = tuple(self._me()["pos"])
        foods = [tuple(p) for p in np.argwhere(self.env.grid == FOOD)]
        if not foods:
            return None
        d = _bfs_dist(self.env.grid, me)
        return min(foods, key=lambda p: d[p])


class AStarHider(_AStarBase):
    """Oracle hider. Stays put (waiting is free) while the seeker is far away. When the seeker gets within
    `flee_dist` path-steps it A*-runs to the safest reachable cell: one it can get to before the seeker, as far
    from the seeker as possible, avoiding dead ends. Eats when hungry; drops a trap when the seeker is close."""

    def __init__(self, env, seed=None, refuel_at=5, horizon=15, flee_dist=10):
        super().__init__(env, HIDER, seed)
        self.refuel_at, self.horizon, self.flee_dist = refuel_at, horizon, flee_dist

    def act(self, obs) -> int:
        me, opp, cfg, g = self._me(), self._opp(), self.env.cfg, self.env.grid
        if me["stall"] > 0:
            return WAIT
        n = g.shape[0]
        pos, sp = tuple(me["pos"]), tuple(opp["pos"])
        d_me, d_sk = _bfs_dist(g, pos), _bfs_dist(g, sp)
        danger = d_sk[pos]

        if me["energy"] <= self.refuel_at:                                   # hungry
            if g[pos] == FOOD:
                return EAT
            food = self._nearest_food()
            if food is not None and (d_me[food] < d_sk[food] or me["energy"] <= 3):
                return self._go(food)
        if danger > self.flee_dist:
            return WAIT                                                      # seeker is far: don't waste energy
        if 2 <= danger <= 4 and obs["can_trap"] and me["energy"] >= cfg.special_cost + 1:
            return TRAP_ACT

        r0, r1 = max(0, pos[0] - self.horizon), min(n, pos[0] + self.horizon + 1)
        c0, c1 = max(0, pos[1] - self.horizon), min(n, pos[1] + self.horizon + 1)
        dm, ds, gg = d_me[r0:r1, c0:c1], d_sk[r0:r1, c0:c1], g[r0:r1, c0:c1]
        free = (gg != WALL) & (gg != TRAP) & (dm < 10 ** 6)
        # exits: walkable neighbours of each cell (dead ends are bad places to hide)
        pad = np.pad(free, 1)
        exits = pad[:-2, 1:-1].astype(int) + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        score = np.minimum(ds, 40).astype(np.float32) - 0.25 * dm - 4.0 * (exits <= 1)
        score[~free | (dm >= ds)] = -1e9                                     # only cells I reach before the seeker
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] > -1e8 and (r0 + i, c0 + j) != pos:
            return self._go((r0 + i, c0 + j))
        # cornered: take the neighbouring step that gets furthest from the seeker
        best, best_d = WAIT, d_sk[pos]
        for a, (dr, dc) in DIRS.items():
            nb = (pos[0] + dr, pos[1] + dc)
            if 0 <= nb[0] < n and 0 <= nb[1] < n and g[nb] not in (WALL, TRAP) and d_sk[nb] > best_d:
                best, best_d = a, d_sk[nb]
        return best