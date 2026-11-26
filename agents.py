"""
Simple agents that only use their own observation (partial observability respected).
Every agent has:   act(obs) -> int (0..6)   and   reset()
"""
from __future__ import annotations

import numpy as np

from gridworld import (DIRS, DOWN, EAT, FOOD, ICE, LEFT, OPEN, RIGHT, SPECIAL, TRAP, UP, WAIT, WALL)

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
    """Chases the hider when visible (leaps when lined up), refuels when low, otherwise patrols randomly."""

    def _decide(self, obs):
        if obs["stalled"] > 0:
            return WAIT
        off = _other_offset(obs)
        if off is not None:
            dr, dc = off
            f = obs["facing"]
            ahead = {UP: (dr < 0 and dc == 0, -dr), DOWN: (dr > 0 and dc == 0, dr),
                     LEFT: (dc < 0 and dr == 0, -dc), RIGHT: (dc > 0 and dr == 0, dc)}[f]
            if ahead[0] and 2 <= ahead[1] <= self.leap_dist and obs["special"] and obs["energy"] >= self.special_cost:
                return SPECIAL
            a = _toward(obs, off, self.rng)
            if a is not None:
                return a
        fuel = self._refuel(obs, 3)
        if fuel is not None:
            return fuel
        return self._wander(obs)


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
                return SPECIAL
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