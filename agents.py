"""
Simple agents that only use their own observation (partial observability respected).
Every agent has:   act(obs) -> int (0..6)   and   reset()
"""
from __future__ import annotations

import numpy as np

from gridworld import (DIRS, DOWN, EAT, FOOD, ICE, LEAP, LEFT, OPEN, RIGHT, TRAP, TRAP_ACT, UP, WAIT, WALL)

MOVES = [LEFT, RIGHT, UP, DOWN]


def _center(obs) -> int:
    return obs["view"].shape[0] // 2


def _passable(obs, i: int, j: int) -> bool:
    v = obs["view"]
    return 0 <= i < v.shape[0] and 0 <= j < v.shape[1] and v[i, j] not in (-1, WALL)


def _other_offset(obs):
    """(d_row, d_col) of the other agent relative to me, or None if not in view."""
    hit = np.argwhere(obs["other"] == 1)
    if len(hit) == 0:
        return None
    R = _center(obs)
    return int(hit[0][0]) - R, int(hit[0][1]) - R


def _cells(obs, kind: int):
    R = _center(obs)
    return [(int(i) - R, int(j) - R) for i, j in np.argwhere(obs["view"] == kind)]


def _nearest(obs, kind: int):
    cells = _cells(obs, kind)
    return min(cells, key=lambda d: abs(d[0]) + abs(d[1])) if cells else None


def _options(obs, avoid=(TRAP,)):
    """Move actions whose target cell is in view and passable, with their offsets."""
    R, out = _center(obs), []
    for a in MOVES:
        dr, dc = DIRS[a]
        if _passable(obs, R + dr, R + dc) and obs["view"][R + dr, R + dc] not in avoid:
            out.append((a, dr, dc))
    return out


def _toward(obs, target, rng):
    best, best_d = [], 10 ** 9
    for a, dr, dc in _options(obs):
        d = abs(target[0] - dr) + abs(target[1] - dc)
        if d < best_d:
            best, best_d = [a], d
        elif d == best_d:
            best.append(a)
    return int(rng.choice(best)) if best else None


class _MapMemory:
    """Dead-reckoned map built only from the agent's own observations (no absolute position is given).
    Coordinates are relative to the agent's start cell. Drift from ice slips / leaps is corrected by
    re-aligning the current view with the remembered walls."""

    def __init__(self, leap_dist=3, special_cost=2):
        self.leap_dist, self.special_cost = leap_dist, special_cost
        self.reset()

    def reset(self):
        self.pos, self.t = (0, 0), 0
        self.new_cells, self.just_spotted = 0, False   # for training bonuses: cells discovered this step / hider (re)spotted
        self.known, self.seen_at = {}, {}          # cell -> terrain value, cell -> last time it was in view
        self.prev = None                           # (action, stalled, energy, has_special) of the last act()
        self.hider = None                          # (cell, time) where the other agent was last seen

    def _passable(self, cell):
        return self.known.get(cell, WALL) not in (WALL, TRAP)

    def _mismatch(self, pos, obs):
        v, R, bad = obs["view"], _center(obs), 0
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                k = self.known.get((pos[0] + i - R, pos[1] + j - R))
                if k is not None and (k == WALL) != (v[i, j] in (-1, WALL)):
                    bad += 1
        return bad

    def update(self, obs):
        self.t += 1
        if self.prev is not None:
            a, stalled, energy, special = self.prev
            r, c = self.pos
            if stalled > 0:
                pass
            elif a in DIRS:
                dr, dc = DIRS[a]
                if self._passable((r + dr, c + dc)) or (r + dr, c + dc) not in self.known:
                    self.pos = (r + dr, c + dc)
            elif a == LEAP and special and energy >= self.special_cost and obs["facing"] in DIRS:
                dr, dc = DIRS[obs["facing"]]
                for _ in range(self.leap_dist):
                    if self._passable((self.pos[0] + dr, self.pos[1] + dc)) or (self.pos[0] + dr, self.pos[1] + dc) not in self.known:
                        self.pos = (self.pos[0] + dr, self.pos[1] + dc)
                    else:
                        break
            if self.known and self._mismatch(self.pos, obs) > 0:       # realign after an unexpected slip
                best = min(((abs(dr) + abs(dc), self._mismatch((self.pos[0] + dr, self.pos[1] + dc), obs), dr, dc)
                            for dr in range(-3, 4) for dc in range(-3, 4)), key=lambda x: (x[1], x[0]))
                self.pos = (self.pos[0] + best[2], self.pos[1] + best[3])
        v, R = obs["view"], _center(obs)
        before = len(self.known)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                cell = (self.pos[0] + i - R, self.pos[1] + j - R)
                self.known[cell] = WALL if v[i, j] == -1 else int(v[i, j])
                self.seen_at[cell] = self.t
        self.new_cells = len(self.known) - before if self.t > 1 else 0
        off = _other_offset(obs)
        self.just_spotted = off is not None and (self.hider is None or self.t - self.hider[1] > 1)
        if off is not None:
            self.hider = ((self.pos[0] + off[0], self.pos[1] + off[1]), self.t)

    def remember_action(self, obs, action):
        self.prev = (action, int(obs["stalled"]), int(obs["energy"]), int(obs["special"]))

    def _bfs(self, goals=None):
        """BFS over remembered passable cells. Returns (dist, parent)."""
        dist, parent, q = {self.pos: 0}, {}, [self.pos]
        for cur in q:
            for dr, dc in DIRS.values():
                nb = (cur[0] + dr, cur[1] + dc)
                if nb not in dist and self._passable(nb):
                    dist[nb], parent[nb] = dist[cur] + 1, cur
                    q.append(nb)
        return dist, parent

    def first_step(self, parent, goal):
        if goal == self.pos or goal not in parent:
            return None
        cur = goal
        while parent[cur] != self.pos:
            cur = parent[cur]
        d = (cur[0] - self.pos[0], cur[1] - self.pos[1])
        return next((a for a, v in DIRS.items() if v == d), None)

    def step_to(self, goal):
        _, parent = self._bfs()
        return self.first_step(parent, goal)

    def step_to_nearest(self, kind):
        dist, parent = self._bfs()
        cells = [c for c in dist if self.known.get(c) == kind]
        return self.first_step(parent, min(cells, key=dist.get)) if cells else None

    def explore_step(self):
        """Go to the nearest unexplored frontier; once everything is known, to the stalest area of the map."""
        dist, parent = self._bfs()
        best, best_val = None, -1e18
        for cell, d in dist.items():
            if d == 0:
                continue
            frontier = any((cell[0] + dr, cell[1] + dc) not in self.known for dr, dc in DIRS.values())
            val = (1000.0 if frontier else self.t - self.seen_at.get(cell, 0)) - d
            if val > best_val:
                best, best_val = cell, val
        return self.first_step(parent, best) if best else None


class RandomAgent:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs) -> int:
        return int(self.rng.integers(7))


class _Scripted:
    def __init__(self, seed=None, max_energy=10, special_cost=2, leap_dist=3):
        self.rng = np.random.default_rng(seed)
        self.max_energy, self.special_cost, self.leap_dist = max_energy, special_cost, leap_dist
        self.reset()

    def reset(self):
        self.last = None

    def _wander(self, obs):
        opts = _options(obs)
        if not opts:
            return WAIT
        if self.last is not None and self.rng.random() < 0.7:
            for a, _, _ in opts:
                if a == self.last:
                    return a
        return int(opts[int(self.rng.integers(len(opts)))][0])

    def _refuel(self, obs, threshold):
        R = _center(obs)
        if obs["energy"] <= threshold:
            if obs["view"][R, R] == FOOD:
                return EAT
            food = _nearest(obs, FOOD)
            if food is not None:
                return _toward(obs, food, self.rng)
        return None

    def act(self, obs) -> int:
        a = self._decide(obs)
        self.last = a if a in DIRS else self.last
        return a


class ScriptedSeeker(_Scripted):
    """Chases the hider when visible (leaps when lined up). Otherwise it heads for where it last saw the hider,
    refuels from remembered food when low, and systematically explores the map (frontier search, then the
    stalest area) using a map it builds from its own observations."""

    def reset(self):
        super().reset()
        self.mem = _MapMemory(self.leap_dist, self.special_cost)

    def act(self, obs) -> int:
        self.mem.update(obs)
        a = self._decide(obs)
        self.mem.remember_action(obs, a)
        self.last = a if a in DIRS else self.last
        return a

    def _decide(self, obs):
        if obs["stalled"] > 0:
            return WAIT
        mem, R = self.mem, _center(obs)
        off = _other_offset(obs)
        if off is not None:
            dr, dc = off
            f = obs["facing"]
            ahead = {UP: (dr < 0 and dc == 0, -dr), DOWN: (dr > 0 and dc == 0, dr),
                     LEFT: (dc < 0 and dr == 0, -dc), RIGHT: (dc > 0 and dr == 0, dc)}[f]
            if ahead[0] and 2 <= ahead[1] <= self.leap_dist and obs["can_leap"]:
                return LEAP
            a = mem.step_to(mem.hider[0])
            if a is None:
                a = _toward(obs, off, self.rng)
            if a is not None:
                return a
        if obs["energy"] <= 4:                                      # low on energy: go to remembered food
            if obs["view"][R, R] == FOOD:
                return EAT
            a = mem.step_to_nearest(FOOD)
            if a is not None:
                return a
        if mem.hider is not None and self.mem.t - mem.hider[1] <= 25 and mem.hider[0] != mem.pos:
            a = mem.step_to(mem.hider[0])                           # check the spot where it was last seen
            if a is not None:
                return a
        a = mem.explore_step()
        return a if a is not None else self._wander(obs)


class ScriptedHider(_Scripted):
    """Flees the seeker when visible (drops a trap if it has room), refuels when low, otherwise lurks."""

    def _decide(self, obs):
        if obs["stalled"] > 0:
            return WAIT
        R = _center(obs)
        off = _other_offset(obs)
        if off is not None:
            dist = abs(off[0]) + abs(off[1])
            if dist >= 2 and obs["can_trap"] and obs["energy"] >= self.special_cost + 1:
                return TRAP_ACT
            best, best_d = [], -1
            for a, dr, dc in _options(obs):
                d = abs(off[0] - dr) + abs(off[1] - dc)
                if d > best_d:
                    best, best_d = [a], d
                elif d == best_d:
                    best.append(a)
            if best and best_d >= dist:
                return int(self.rng.choice(best))
        fuel = self._refuel(obs, 6 if off is None else 2)
        if fuel is not None:
            return fuel
        return WAIT if self.rng.random() < 0.6 else self._wander(obs)