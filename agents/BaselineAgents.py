"""
Baseline agents built on AgentBase: non-learning opponents to train against and to compare scores with.

    RandomAgent(role, seed, config)   either role   picks a legal action uniformly at random
    AStarHider(env, seed)             hider only    plans its escape with A* on the full map
    AStarSeeker(env, seed)            seeker only   chases the hider with A* on the full map, leaps when lined up

AStarHider and AStarSeeker see everything: they read the whole map and both positions straight from the environment instead of
using its observation, which is why they are constructed with the env they play in. Learning agents must only use
their observation.
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import ClassVar

import numpy as np
import numpy.typing as npt

from agents.AgentBase import AgentBase
from gridworld import (DIRS, EAT, FOOD, HIDER, ICE, SEEKER, SPECIAL, TRAP, WAIT, WALL, Cell, Grid, HideSeekEnv,
                       Observation)

# Step counts from one cell to every cell of the map.
DistanceMap = npt.NDArray[np.int32]

# Distance given to cells that cannot be reached at all.
UNREACHABLE: int = 10 ** 6


# =============================================================================
# RandomAgent
# =============================================================================
class RandomAgent(AgentBase):
    """Picks uniformly among the actions that can have an effect this step (works for either role)."""

    algo = "random"        # no fixed role: RandomAgent(role="hider") or RandomAgent(role="seeker")

    def choose_action(self, obs: Observation) -> int:
        return int(self.rng.choice(self.legal_actions(obs)))


# =============================================================================
# Path-finding helpers (work on the full map, env.grid)
# =============================================================================
def astar_path(grid: Grid, start: Cell, goal: Cell, avoid_traps: bool = True,
               ice_cost: float = 1.5) -> list[Cell] | None:
    """Cheapest path from `start` to `goal` as a list of cells (start excluded), or None if unreachable.
    Walls are never entered; traps are avoided unless they are the goal; ice costs extra because you slip."""
    num_rows, num_cols = grid.shape
    blocked_cells = (WALL, TRAP) if avoid_traps else (WALL,)

    def heuristic(cell: Cell) -> int:
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    frontier: list[tuple[float, float, Cell]] = [(heuristic(start), 0.0, start)]   # (estimated total, cost so far, cell)
    cost_so_far: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    while frontier:
        _, cost, current = heapq.heappop(frontier)
        if current == goal:
            # Walk back from the goal to rebuild the path.
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1][1:]
        if cost > cost_so_far[current]:
            continue                                     # stale queue entry: a cheaper route was found later

        for row_step, col_step in DIRS.values():
            neighbor: Cell = (current[0] + row_step, current[1] + col_step)
            if not (0 <= neighbor[0] < num_rows and 0 <= neighbor[1] < num_cols):
                continue
            if grid[neighbor] in blocked_cells and neighbor != goal:
                continue
            new_cost = cost + (ice_cost if grid[neighbor] == ICE else 1.0)
            if new_cost < cost_so_far.get(neighbor, float("inf")):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(frontier, (new_cost + heuristic(neighbor), new_cost, neighbor))
    return None


def bfs_distances(grid: Grid, source: Cell) -> DistanceMap:
    """Number of steps from `source` to every cell (walls block; UNREACHABLE where there is no route)."""
    num_rows, num_cols = grid.shape
    distances: DistanceMap = np.full((num_rows, num_cols), UNREACHABLE, dtype=np.int32)
    distances[source] = 0
    queue: deque[Cell] = deque([source])
    while queue:
        current = queue.popleft()
        for row_step, col_step in DIRS.values():
            neighbor: Cell = (current[0] + row_step, current[1] + col_step)
            if (0 <= neighbor[0] < num_rows and 0 <= neighbor[1] < num_cols and grid[neighbor] != WALL
                    and distances[neighbor] > distances[current] + 1):
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances


def move_action_between(current: Cell, next_cell: Cell) -> int:
    """The move action that goes from `current` to the adjacent `next_cell` (WAIT if they aren't adjacent)."""
    step = (next_cell[0] - current[0], next_cell[1] - current[1])
    for action, direction in DIRS.items():
        if direction == step:
            return action
    return WAIT


def nearest_food(grid: Grid, my_distances: DistanceMap) -> Cell | None:
    """The food cell with the fewest steps from me (None if there is no food on the map)."""
    food_cells: list[Cell] = [(int(cell[0]), int(cell[1])) for cell in np.argwhere(grid == FOOD)]
    if not food_cells:
        return None
    return min(food_cells, key=lambda cell: int(my_distances[cell]))


# =============================================================================
# AStarHider
# =============================================================================
class AStarHider(AgentBase):
    """Full-information hider. Stays put (waiting is free) while the seeker is far away. When the seeker gets within
    `flee_dist` steps it A*-runs to the safest reachable cell: one it reaches before the seeker, as far from the
    seeker as possible, avoiding dead ends. Eats when hungry; uses SPECIAL (trap) when the seeker is close."""

    algo = "astar"
    role = HIDER

    # Scoring of hiding spots (see _safest_cell).
    SEEKER_DISTANCE_CAP: ClassVar[int] = 40     # beyond this, being further from the seeker doesn't count for more
    TRAVEL_PENALTY: ClassVar[float] = 0.25      # per step the hider must walk to get there
    DEAD_END_PENALTY: ClassVar[float] = 4.0     # for cells with at most one walkable neighbour
    # The seeker distances (in steps) at which a trap is placed.
    TRAP_DISTANCE_RANGE: ClassVar[tuple[int, int]] = (2, 4)

    def __init__(self, env: HideSeekEnv, seed: int | None = None, refuel_at: int = 5, starving_at: int = 3,
                 horizon: int = 15, flee_dist: int = 10) -> None:
        super().__init__(role=HIDER, seed=seed, config=env.cfg)
        self.env: HideSeekEnv = env         # the game it plays in (read directly: it sees the full map)
        self.refuel_at: int = refuel_at     # go looking for food at or below this energy
        self.starving_at: int = starving_at  # at or below this, go for food even if the seeker gets there first
        self.horizon: int = horizon         # hiding spots are searched within this many rows/cols
        self.flee_dist: int = flee_dist     # start fleeing when the seeker is this many steps away or closer

    def choose_action(self, obs: Observation) -> int:
        if self.is_stalled(obs):
            return WAIT                                      # frozen by a trap: nothing has an effect

        # --- Full-information view of the game ---
        grid = self.env.grid
        hider_row, hider_col = self.env.state[HIDER]["pos"]
        seeker_row, seeker_col = self.env.state[SEEKER]["pos"]
        my_position: Cell = (int(hider_row), int(hider_col))
        seeker_position: Cell = (int(seeker_row), int(seeker_col))
        my_distances = bfs_distances(grid, my_position)
        seeker_distances = bfs_distances(grid, seeker_position)
        seeker_distance = int(seeker_distances[my_position])
        energy = obs["energy"]

        # --- 1. Hungry: eat, or head for food the seeker can't reach first (any food if starving) ---
        if energy <= self.refuel_at:
            if grid[my_position] == FOOD:
                return EAT
            food = nearest_food(grid, my_distances)
            if food is not None and (my_distances[food] < seeker_distances[food] or energy <= self.starving_at):
                return self._step_toward_cell(grid, my_position, food)

        # --- 2. Seeker far away: wait, which costs no energy ---
        if seeker_distance > self.flee_dist:
            return WAIT

        # --- 3. Seeker close: drop a trap in its way (keeping 1 energy in reserve) ---
        closest_trap_distance, furthest_trap_distance = self.TRAP_DISTANCE_RANGE
        if (closest_trap_distance <= seeker_distance <= furthest_trap_distance
                and self.can_use_special(obs) and energy >= self.special_cost + 1):
            return SPECIAL

        # --- 4. Run to the safest reachable hiding spot ---
        hiding_spot = self._safest_cell(grid, my_position, my_distances, seeker_distances)
        if hiding_spot is not None:
            return self._step_toward_cell(grid, my_position, hiding_spot)

        # --- 5. Cornered: take the neighbouring step that gets furthest from the seeker ---
        return self._step_away_from_seeker(grid, my_position, seeker_distances)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def _step_toward_cell(grid: Grid, my_position: Cell, target: Cell) -> int:
        """First move of the A* path to `target` (WAIT if already there or unreachable)."""
        if my_position == target:
            return WAIT
        path = astar_path(grid, my_position, target)
        return move_action_between(my_position, path[0]) if path else WAIT

    def _safest_cell(self, grid: Grid, my_position: Cell, my_distances: DistanceMap,
                     seeker_distances: DistanceMap) -> Cell | None:
        """Best hiding spot within `horizon`: far from the seeker, close to me, not a dead end, and reachable by
        me strictly before the seeker. None if there is no such cell or I'm already standing on it."""
        num_rows, num_cols = grid.shape
        my_row, my_col = my_position
        top, bottom = max(0, my_row - self.horizon), min(num_rows, my_row + self.horizon + 1)
        left, right = max(0, my_col - self.horizon), min(num_cols, my_col + self.horizon + 1)

        terrain = grid[top:bottom, left:right]
        my_window = my_distances[top:bottom, left:right]
        seeker_window = seeker_distances[top:bottom, left:right]
        walkable = (terrain != WALL) & (terrain != TRAP) & (my_window < UNREACHABLE)

        # Count each cell's walkable neighbours; cells with <= 1 exit are dead ends (bad places to hide).
        padded = np.pad(walkable, 1)
        exit_count = (padded[:-2, 1:-1].astype(int) + padded[2:, 1:-1]
                      + padded[1:-1, :-2] + padded[1:-1, 2:])

        score = (np.minimum(seeker_window, self.SEEKER_DISTANCE_CAP).astype(np.float64)
                 - self.TRAVEL_PENALTY * my_window
                 - self.DEAD_END_PENALTY * (exit_count <= 1))
        score[~walkable | (my_window >= seeker_window)] = -np.inf     # only cells I reach before the seeker

        best_row, best_col = np.unravel_index(int(np.argmax(score)), score.shape)
        if not np.isfinite(score[best_row, best_col]):
            return None
        best_cell: Cell = (top + int(best_row), left + int(best_col))
        return None if best_cell == my_position else best_cell

    @staticmethod
    def _step_away_from_seeker(grid: Grid, my_position: Cell, seeker_distances: DistanceMap) -> int:
        num_rows, num_cols = grid.shape
        best_action, best_distance = WAIT, int(seeker_distances[my_position])
        for action, (row_step, col_step) in DIRS.items():
            neighbor: Cell = (my_position[0] + row_step, my_position[1] + col_step)
            if (0 <= neighbor[0] < num_rows and 0 <= neighbor[1] < num_cols
                    and grid[neighbor] not in (WALL, TRAP) and seeker_distances[neighbor] > best_distance):
                best_action, best_distance = action, int(seeker_distances[neighbor])
        return best_action


# =============================================================================
# AStarSeeker
# =============================================================================
class AStarSeeker(AgentBase):
    """Full-information seeker. Chases the hider along the A* path, leaps (SPECIAL) when the hider is straight ahead
    within leap range, and goes to eat when hungry unless the hider is within leap range."""

    algo = "astar"
    role = SEEKER

    def __init__(self, env: HideSeekEnv, seed: int | None = None, refuel_at: int = 4, starving_at: int = 2) -> None:
        super().__init__(role=SEEKER, seed=seed, config=env.cfg)
        self.env: HideSeekEnv = env         # the game it plays in (read directly: it sees the full map)
        self.refuel_at: int = refuel_at     # go for food at or below this energy, unless the hider is about to be caught
        self.starving_at: int = starving_at  # at or below this, go for food no matter where the hider is

    def choose_action(self, obs: Observation) -> int:
        if self.is_stalled(obs):
            return WAIT                                      # frozen by a trap: nothing has an effect

        # --- Full-information view of the game ---
        grid = self.env.grid
        seeker_row, seeker_col = self.env.state[SEEKER]["pos"]
        hider_row, hider_col = self.env.state[HIDER]["pos"]
        my_position: Cell = (int(seeker_row), int(seeker_col))
        hider_position: Cell = (int(hider_row), int(hider_col))
        my_distances = bfs_distances(grid, my_position)
        hider_distance = int(my_distances[hider_position])
        energy = obs["energy"]

        # --- 1. Hider straight ahead within leap range: leap (keeping 1 energy in reserve) ---
        if (self.can_use_special(obs) and energy >= self.special_cost + 1
                and self._leap_hits(grid, my_position, obs["facing"], hider_position)):
            return SPECIAL

        # --- 2. Hungry: eat, or head for the nearest food (unless the hider is almost caught) ---
        hider_almost_caught = hider_distance <= self.config.leap_dist
        if energy <= self.starving_at or (energy <= self.refuel_at and not hider_almost_caught):
            if grid[my_position] == FOOD:
                return EAT
            food = nearest_food(grid, my_distances)
            if food is not None:
                return self._step_toward_cell(grid, my_position, food)

        # --- 3. Chase: first step of the A* path to the hider ---
        return self._step_toward_cell(grid, my_position, hider_position)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def _step_toward_cell(grid: Grid, my_position: Cell, target: Cell) -> int:
        """First move of the A* path to `target`, going over traps only if there is no other way
        (WAIT if already there or unreachable)."""
        if my_position == target:
            return WAIT
        path = astar_path(grid, my_position, target) or astar_path(grid, my_position, target, avoid_traps=False)
        return move_action_between(my_position, path[0]) if path else WAIT

    def _leap_hits(self, grid: Grid, my_position: Cell, facing: int, hider_position: Cell) -> bool:
        """Would a leap in the `facing` direction pass through the hider's cell? Like the environment, the leap
        stops at walls and the edge of the map. The hider moves before the seeker in each step, so it may still
        step out of the way."""
        num_rows, num_cols = grid.shape
        row_step, col_step = DIRS[facing]
        row, col = my_position
        for _ in range(self.config.leap_dist):
            row, col = row + row_step, col + col_step
            if not (0 <= row < num_rows and 0 <= col < num_cols) or grid[row, col] == WALL:
                return False
            if (row, col) == hider_position:
                return True
        return False
