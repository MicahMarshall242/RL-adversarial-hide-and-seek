"""
Adversarial Hide & Seek gridworld (plain Python + numpy; pygame only for the window).

Usage:

    env = HideSeekEnv(GridConfig(size=12, seed=0))
    observations, infos = env.reset()
    while env.agents:                       # empty once the episode ends
        observations, rewards, terminations, truncations, infos = env.step(
            {"hider": hider_action, "seeker": seeker_action})

observations[agent] is a dict (egocentric window + own status); dicts are keyed by "hider" / "seeker".
Run `python play.py` to set hyperparameters in the terminal and play.

Cell types : OPEN, WALL, TRAP, ICE, FOOD
Energy     : -1 every `energy_interval` ACTIVE steps per agent (timer resets after each loss). Waiting or being
             frozen in a trap does not advance the timer, so a still agent keeps its energy. Special moves cost extra.
             An agent whose energy reaches 0 starves and the episode ends: a starved hider loses (like being
             caught), a starved seeker loses (like a time-out). info[...]['outcome'] says which happened.
Actions    : LEFT, RIGHT, UP, DOWN, WAIT, EAT, SPECIAL
             SPECIAL = place a trap (hider) / leap 3 cells in facing direction (seeker)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:                       # only for type checkers: visuals imports pygame, which is optional
    from visuals import Renderer

# =============================================================================
# Constants
# =============================================================================

# Cell types stored in the grid (each cell holds one of these integers).
OPEN, WALL, TRAP, ICE, FOOD = range(5)
CELL_NAMES = ["open", "wall", "trap", "ice", "food"]

# Action ids an agent can choose each step.
LEFT, RIGHT, UP, DOWN, WAIT, EAT, SPECIAL = range(7)
ACTION_NAMES = ["left", "right", "up", "down", "wait", "eat", "special"]

# Movement action -> (row offset, column offset).
DIRS = {LEFT: (0, -1), RIGHT: (0, 1), UP: (-1, 0), DOWN: (1, 0)}

# Movement action -> the two directions perpendicular to it (used when slipping on ice).
PERP = {LEFT: (UP, DOWN), RIGHT: (UP, DOWN), UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT)}

# Agent names; also the keys of every per-agent dict (actions, rewards, observations, ...).
HIDER, SEEKER = "hider", "seeker"


# =============================================================================
# Types
# =============================================================================
Cell = tuple[int, int]                  # (row, col) on the map
Grid = npt.NDArray[np.int8]             # size x size array of cell types


class Observation(TypedDict):
    """What one agent sees each step (egocentric: centred on the agent)."""
    view: npt.NDArray[np.int8]          # (2R+1)x(2R+1) cell types; -1 = outside the map
    other: npt.NDArray[np.int8]         # same shape; 1 where the opponent is visible
    energy: int
    stalled: int                        # steps still frozen by a trap
    facing: int                         # direction of the last move (LEFT/RIGHT/UP/DOWN)
    special: int                        # 1 if the agent has its special ability this episode
    can_trap: int                       # 1 if the hider could place a trap right now (always 0 for the seeker)


# Hashable form of an Observation, for Q-tables (see HideSeekEnv.obs_key).
ObservationKey = tuple[tuple[int, ...], tuple[int, ...], int, int, int, int, int]


class AgentState(TypedDict):
    """The environment's full state for one agent (env.state[name])."""
    pos: Cell
    energy: int
    tick: int                           # active steps since the last energy loss
    stall: int                          # remaining frozen steps (from a trap)
    facing: int
    has_special: bool


class StepInfo(TypedDict):
    """Per-agent info from reset() / step(). The last three keys are only present after step()."""
    pos: Cell
    energy: int
    other_pos: Cell
    note: str
    caught: NotRequired[bool]
    outcome: NotRequired[str]           # "running", "caught", "hider_starved", "seeker_starved" or "timeout"
    hider_lost: NotRequired[bool]


# What step() returns: observations, rewards, terminations, truncations, infos (each keyed by agent name).
StepResult = tuple[dict[str, Observation], dict[str, float], dict[str, bool], dict[str, bool], dict[str, StepInfo]]


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class GridConfig:
    # --- map layout ---
    size: int = 20                  # grid is size x size cells
    wall_density: float = 0.15      # fraction of all cells that are walls (0..1)
    wall_glob: float = 0.5          # 0 = scattered single cells, 1 = a few big blobs
    ice_density: float = 0.10       # fraction of all cells that are ice
    ice_glob: float = 0.5           # same clumping control as wall_glob, but for ice

    # --- food ---
    food_ratio: float = 0.05        # fraction of all cells that start with food (at least 1), so bigger maps get more
    food_respawn: int = 25          # steps until an eaten cell regrows; eating refills energy to max_energy

    # --- energy ---
    max_energy: int = 10
    energy_interval: int = 10        # active (non-WAIT, not frozen) steps until the agent loses 1 energy; timer resets on each loss
    special_cost: int = 2           # energy spent on a trap (hider) or leap (seeker)

    # --- movement dynamics ---
    trap_stall: int = 3             # steps an agent is frozen after entering a trap
    trap_consumed: bool = True      # trap disappears once triggered
    ice_slip: float = 0.3           # P(slip) when moving off an ice cell
    leap_dist: int = 3              # how many cells the seeker's leap covers
    special_prob: dict[str, float] = field(default_factory=lambda: {HIDER: 1.0, SEEKER: 1.0})  # P(agent has SPECIAL this episode)

    # --- observability ---
    view_range: dict[str, int] = field(default_factory=lambda: {HIDER: 3, SEEKER: 3})  # Chebyshev radius of each agent's view

    # --- episode ---
    max_steps: int = 1000
    min_spawn_dist: int | None = None  # min Manhattan distance between agents at reset (None -> size // 2)

    # --- rewards ---
    catch_reward: float = 10.0      # seeker +, hider -
    timeout_penalty: float = 10.0   # seeker - if hider survives to max_steps
    survive_reward: float = 0.1     # hider + per step survived
    eat_scale: float = 1.0          # eat reward = eat_scale / (1 + energy)
    empty_eat_penalty: float = 0.1  # eating on a non-food cell
    seed: int | None = None

    def num_food(self) -> int:
        """How many food cells are placed at reset: food_ratio of all cells, at least 1."""
        return max(1, int(round(self.food_ratio * self.size * self.size)))


# =============================================================================
# Union-Find (disjoint sets) — used to find connected regions of walkable cells
# =============================================================================
class UnionFind:
    def __init__(self, num_elements: int) -> None:
        # Every element starts as its own set (its own parent / root).
        self.parent: list[int] = list(range(num_elements))

    def find(self, element: int) -> int:
        """Return the root of the set containing `element` (with path halving for speed)."""
        while self.parent[element] != element:
            self.parent[element] = self.parent[self.parent[element]]
            element = self.parent[element]
        return element

    def union(self, element_a: int, element_b: int) -> None:
        """Merge the sets containing the two elements."""
        root_a, root_b = self.find(element_a), self.find(element_b)
        if root_a != root_b:
            self.parent[root_a] = root_b


# =============================================================================
# Environment
# =============================================================================
class HideSeekEnv:
    metadata: ClassVar[dict[str, object]] = {"name": "hide_seek_v0", "render_modes": ["human", "rgb_array", "ansi"]}

    def __init__(self, config: GridConfig | None = None, render_mode: str | None = None) -> None:
        self.cfg: GridConfig = config or GridConfig()
        self.render_mode: str | None = render_mode
        self.auto_render: bool = True      # play.py turns this off and draws each frame itself
        self.show_both_energy: bool = False  # renderer: show both energy bars even with fog (play.py watch mode)
        self.possible_agents: list[str] = [HIDER, SEEKER]
        self.agents: list[str] = []        # agents still in the episode (empty = episode over)
        self.rng: np.random.Generator = np.random.default_rng(self.cfg.seed)
        # Map arrays are empty until reset() builds the first map.
        self.grid: Grid = np.zeros((0, 0), dtype=np.int8)       # current cell types (food eaten, traps placed)
        self.base_grid: Grid = np.zeros((0, 0), dtype=np.int8)  # terrain under food, so eaten cells revert
        self.food_timers: dict[Cell, int] = {}                   # eaten cell -> steps until it regrows
        self.state: dict[str, AgentState] = {}  # per-agent state: pos, energy, tick, stall, facing, has_special
        self.t: int = 0                    # current step number
        self.notes: dict[str, str] = {}    # per-agent human-readable messages for this step
        self._renderer: Renderer | None = None
        self.map_id: int = 0               # bumped on every reset so the renderer redraws terrain

    # -------------------------------------------------------------------------
    # Map generation
    # -------------------------------------------------------------------------
    def _smooth_noise(self, glob: float) -> npt.NDArray[np.float64]:
        """Smooth value noise in [0,1] over the whole grid; `glob` in [0,1] controls blob size.

        A small coarse lattice of random values is bilinearly stretched to grid size.
        Fewer lattice points (higher glob) -> larger, smoother blobs.
        """
        grid_size = self.cfg.size
        lattice_size = max(2, int(round(grid_size * (1.0 - glob))) + 1)
        coarse_lattice = self.rng.random((lattice_size, lattice_size))

        sample_points = np.linspace(0, lattice_size - 1, grid_size)
        lattice_indices = np.arange(lattice_size)

        # Pass 1: stretch each lattice column to full height -> shape (grid_size, lattice_size)
        stretched_columns = np.array([
            np.interp(sample_points, lattice_indices, coarse_lattice[:, lattice_col])
            for lattice_col in range(lattice_size)
        ]).T
        # Pass 2: stretch each resulting row to full width -> shape (grid_size, grid_size)
        return np.array([
            np.interp(sample_points, lattice_indices, stretched_columns[row])
            for row in range(grid_size)
        ])

    def _connected_regions(self, grid: Grid, blocked: tuple[int, ...] = (WALL,)) -> list[list[Cell]]:
        """Group every cell whose type is not in `blocked` into 4-connected regions (via union-find).

        Returns a list of regions, each a list of (row, col) cells.
        """
        grid_size = self.cfg.size
        union_find = UnionFind(grid_size * grid_size)

        def cell_id(row: int, col: int) -> int:
            return row * grid_size + col   # flatten (row, col) to a single index

        # Link each free cell to its free right and down neighbours (covers all adjacencies once).
        for row in range(grid_size):
            for col in range(grid_size):
                if grid[row, col] in blocked:
                    continue
                if col + 1 < grid_size and grid[row, col + 1] not in blocked:
                    union_find.union(cell_id(row, col), cell_id(row, col + 1))
                if row + 1 < grid_size and grid[row + 1, col] not in blocked:
                    union_find.union(cell_id(row, col), cell_id(row + 1, col))

        # Collect cells by the root of their set.
        regions_by_root: dict[int, list[Cell]] = {}
        for row in range(grid_size):
            for col in range(grid_size):
                if grid[row, col] not in blocked:
                    root = union_find.find(cell_id(row, col))
                    regions_by_root.setdefault(root, []).append((row, col))
        return list(regions_by_root.values())

    def can_place_trap(self, pos: Cell) -> bool:
        """A trap may go on an open cell only if (a) at least one neighbouring cell stays free (not wall/trap)
        and (b) the trap does not split the free space, so there is always a way to walk around it."""
        grid_size, grid = self.cfg.size, self.grid
        row, col = pos

        def in_bounds(r: int, c: int) -> bool:
            return 0 <= r < grid_size and 0 <= c < grid_size

        # Traps only go on bare open cells.
        if grid[row, col] != OPEN:
            return False

        # (a) Need at least one free orthogonal neighbour.
        free_neighbour_count = sum(
            1 for d_row, d_col in DIRS.values()
            if in_bounds(row + d_row, col + d_col) and grid[row + d_row, col + d_col] not in (WALL, TRAP)
        )
        if free_neighbour_count == 0:
            return False

        # Fast path: if all 8 surrounding cells are free, a single trap can't disconnect anything.
        surrounding_cells = [(row + d_row, col + d_col)
                             for d_row in (-1, 0, 1) for d_col in (-1, 0, 1)
                             if (d_row, d_col) != (0, 0)]
        if all(in_bounds(r, c) and grid[r, c] not in (WALL, TRAP) for r, c in surrounding_cells):
            return True

        # (b) Slow path: compare region count before and after placing the trap.
        blocked = (WALL, TRAP)
        regions_before = len(self._connected_regions(grid, blocked))
        trial_grid = grid.copy()
        trial_grid[row, col] = TRAP
        return len(self._connected_regions(trial_grid, blocked)) <= regions_before

    @staticmethod
    def _carve_corridor(grid: Grid, start: Cell, end: Cell) -> None:
        """Turn walls into open cells along an L-shaped path: first vertically, then horizontally."""
        row, col = start
        end_row, end_col = end
        while row != end_row:
            row += 1 if end_row > row else -1
            grid[row, col] = OPEN if grid[row, col] == WALL else grid[row, col]
        while col != end_col:
            col += 1 if end_col > col else -1
            grid[row, col] = OPEN if grid[row, col] == WALL else grid[row, col]

    def _generate_map(self) -> Grid:
        """Build a fresh terrain grid: walls, then guaranteed connectivity, then ice."""
        grid_size, cfg = self.cfg.size, self.cfg
        grid = np.zeros((grid_size, grid_size), dtype=np.int8)
        total_cells = grid_size * grid_size

        # --- Walls: take the highest-scoring cells of a smooth noise field (exact density, blobby) ---
        num_walls = int(round(cfg.wall_density * total_cells))
        num_walls = max(0, min(num_walls, total_cells - max(4, cfg.num_food() + 2)))  # always leave room for agents and food
        cells_by_score = np.argsort(-self._smooth_noise(cfg.wall_glob).ravel())
        grid.ravel()[cells_by_score[:num_walls]] = WALL

        # --- Connectivity: repeatedly join the smallest region to its nearest other region ---
        while True:
            regions = self._connected_regions(grid)
            if len(regions) <= 1:
                break
            regions.sort(key=len)
            smallest_region = np.array(regions[0])
            other_cells = np.array([cell for region in regions[1:] for cell in region])
            # Manhattan distance between every (smallest-region cell, other cell) pair.
            pair_distances = np.abs(smallest_region[:, None, :] - other_cells[None, :, :]).sum(-1)
            small_idx, other_idx = np.unravel_index(pair_distances.argmin(), pair_distances.shape)
            small_cell, other_cell = smallest_region[small_idx], other_cells[other_idx]
            self._carve_corridor(grid, (int(small_cell[0]), int(small_cell[1])),
                                 (int(other_cell[0]), int(other_cell[1])))

        # --- Ice: highest-scoring non-wall cells of an independent noise field ---
        num_ice = min(int(round(cfg.ice_density * total_cells)), int((grid != WALL).sum()))
        ice_score = self._smooth_noise(cfg.ice_glob)
        ice_score[grid == WALL] = -1.0            # walls never become ice
        cells_by_score = np.argsort(-ice_score.ravel())
        grid.ravel()[cells_by_score[:num_ice]] = ICE
        return grid

    # -------------------------------------------------------------------------
    # Reset
    # -------------------------------------------------------------------------
    def reset(self, seed: int | None = None,
              options: dict[str, object] | None = None) -> tuple[dict[str, Observation], dict[str, StepInfo]]:
        """Start a new episode on a new map. Returns (observations, infos)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg = self.cfg

        # New terrain. base_grid remembers the terrain under food so eaten cells revert correctly.
        self.grid = self._generate_map()
        self.base_grid = self.grid.copy()
        self.map_id += 1                          # tells the renderer to redraw the terrain
        self.agents = list(self.possible_agents)
        self.t = 0

        # --- Spawn positions: hider anywhere walkable, seeker at least min_spawn_dist away ---
        walkable_cells: list[Cell] = [(int(cell[0]), int(cell[1]))
                                      for cell in np.argwhere(self.grid != WALL)]  # open or ice
        hider_pos = walkable_cells[self.rng.integers(len(walkable_cells))]

        def distance_to_hider(cell: Cell) -> int:
            return abs(cell[0] - hider_pos[0]) + abs(cell[1] - hider_pos[1])

        min_distance = cfg.min_spawn_dist if cfg.min_spawn_dist is not None else cfg.size // 2
        far_cells = [cell for cell in walkable_cells if distance_to_hider(cell) >= min_distance]
        if not far_cells:                         # map too small/cramped: fall back to the farthest cell
            far_cells = [max(walkable_cells, key=distance_to_hider)]
        seeker_pos = far_cells[self.rng.integers(len(far_cells))]

        # --- Per-agent state ---
        self.state = {}
        for name, start_pos in ((HIDER, hider_pos), (SEEKER, seeker_pos)):
            self.state[name] = {
                "pos": start_pos,
                "energy": cfg.max_energy,
                "tick": 0,                        # active steps since last energy loss
                "stall": 0,                       # remaining frozen steps (from a trap)
                "facing": int(self.rng.integers(4)),
                "has_special": bool(self.rng.random() < cfg.special_prob[name]),
            }

        # --- Food: scatter on walkable cells not occupied by an agent ---
        food_candidates = [cell for cell in walkable_cells if cell not in (hider_pos, seeker_pos)]
        self.food_timers = {}                     # eaten cell -> steps until it regrows
        num_food = min(cfg.num_food(), len(food_candidates))
        for candidate_idx in self.rng.choice(len(food_candidates), size=num_food, replace=False):
            self.grid[food_candidates[candidate_idx]] = FOOD

        observations = {agent: self._build_observation(agent) for agent in self.agents}
        infos = {agent: self._build_info(agent) for agent in self.agents}
        return observations, infos

    # -------------------------------------------------------------------------
    # Action helpers
    # -------------------------------------------------------------------------
    @staticmethod
    def _opponent_of(name: str) -> str:
        return SEEKER if name == HIDER else HIDER

    def _move_agent(self, name: str, direction: int, distance: int) -> bool:
        """Move up to `distance` cells in `direction`; stop at walls/edges.
        Returns True if the agent runs into the other agent (a catch)."""
        grid_size = self.cfg.size
        agent_state = self.state[name]
        opponent_state = self.state[self._opponent_of(name)]
        d_row, d_col = DIRS[direction]
        row, col = agent_state["pos"]

        for _ in range(distance):
            next_row, next_col = row + d_row, col + d_col
            off_map = not (0 <= next_row < grid_size and 0 <= next_col < grid_size)
            if off_map or self.grid[next_row, next_col] == WALL:
                break
            row, col = next_row, next_col
            if (row, col) == opponent_state["pos"]:   # bumped into the opponent: stop here, it's a catch
                agent_state["pos"] = (row, col)
                return True

        agent_state["pos"] = (row, col)
        return False

    def _apply_landing_effects(self, name: str) -> None:
        """After moving, check the destination cell: stepping on a trap freezes the agent."""
        agent_state = self.state[name]
        if self.grid[agent_state["pos"]] == TRAP:
            agent_state["stall"] = self.cfg.trap_stall
            if self.cfg.trap_consumed:
                self.grid[agent_state["pos"]] = OPEN

    def _apply_action(self, name: str, action: int) -> tuple[float, bool]:
        """Apply one agent's action. Returns (reward, caught_other_or_got_caught)."""
        cfg, agent_state = self.cfg, self.state[name]

        # Frozen by a trap: action ignored, just count down the stall.
        if agent_state["stall"] > 0:
            agent_state["stall"] -= 1
            return 0.0, False

        reward = 0.0

        # --- Movement (LEFT/RIGHT/UP/DOWN) ---
        if action in DIRS:
            agent_state["facing"] = action
            direction, distance = action, 1
            # Moving off ice may slip: overshoot one extra cell, or veer to either side.
            if self.grid[agent_state["pos"]] == ICE and self.rng.random() < cfg.ice_slip:
                slip_kind = int(self.rng.integers(3))   # 0 = forward, 1/2 = perpendicular sides
                if slip_kind == 0:
                    distance = 2
                else:
                    direction = PERP[action][slip_kind - 1]
            if self._move_agent(name, direction, distance):
                return reward, True
            self._apply_landing_effects(name)

        # --- Eat ---
        elif action == EAT:
            if self.grid[agent_state["pos"]] == FOOD:
                energy = agent_state["energy"]
                reward += cfg.eat_scale / (1 + energy)            # hungrier -> bigger reward
                agent_state["energy"] = cfg.max_energy                 # food always refills energy completely
                self.grid[agent_state["pos"]] = self.base_grid[agent_state["pos"]]  # OPEN, or ICE if food grew on ice
                self.food_timers[agent_state["pos"]] = cfg.food_respawn
            else:
                reward -= cfg.empty_eat_penalty

        # --- Special: hider places a trap, seeker leaps ---
        elif action == SPECIAL:
            ability_name = "trap" if name == HIDER else "leap"
            if not agent_state["has_special"]:
                self.notes[name] = f"No {ability_name} ability this episode."
            elif agent_state["energy"] < cfg.special_cost:
                self.notes[name] = f"Not enough energy for a {ability_name} (costs {cfg.special_cost})."

            elif name == HIDER:                  # place a trap on the current (open) cell
                if self.grid[agent_state["pos"]] != OPEN:
                    self.notes[name] = "Traps go on bare grass only (not on food, ice or an existing trap)."
                elif self.can_place_trap(agent_state["pos"]):
                    self.grid[agent_state["pos"]] = TRAP
                    agent_state["energy"] -= cfg.special_cost
                    self.notes[name] = "Trap set! Step off it - you would be stalled too."
                else:
                    self.notes[name] = "Can't place a trap here: it needs a free cell to walk around it."

            else:                                # seeker: leap in facing direction
                agent_state["energy"] -= cfg.special_cost
                pos_before_leap = agent_state["pos"]
                if self._move_agent(name, agent_state["facing"], cfg.leap_dist):
                    return reward, True
                cells_moved = (abs(agent_state["pos"][0] - pos_before_leap[0])
                               + abs(agent_state["pos"][1] - pos_before_leap[1]))
                if cells_moved:
                    self.notes[name] = f"Leaped {cells_moved} cell{'s' if cells_moved != 1 else ''}!"
                else:
                    self.notes[name] = "Leap blocked by a wall."
                self._apply_landing_effects(name)

        return reward, False                     # WAIT / invalid special = no-op

    # -------------------------------------------------------------------------
    # Step
    # -------------------------------------------------------------------------
    def step(self, actions: dict[str, int]) -> StepResult:
        """Advance one time step. Returns (observations, rewards, terminations, truncations, infos)."""
        assert self.agents, "call reset() before step()"
        cfg = self.cfg
        rewards = {agent: 0.0 for agent in self.possible_agents}
        self.notes = {}
        caught = False

        # --- 1. Resolve actions in a fixed order (hider first, then seeker) ---
        was_active = {HIDER: False, SEEKER: False}   # did the agent act this step? (WAIT / trap-frozen steps don't count)
        for name in (HIDER, SEEKER):
            action = int(actions.get(name, WAIT))
            was_active[name] = action != WAIT and self.state[name]["stall"] == 0
            action_reward, caught = self._apply_action(name, action)
            rewards[name] += action_reward
            if caught:
                break                                # a catch ends resolution immediately

        # --- 2. Energy clock; an agent at 0 energy starves and the episode ends ---
        starved_agents: list[str] = []
        for name in self.possible_agents:
            agent_state = self.state[name]
            if was_active[name]:                     # each agent's own countdown, advanced only by its own actions
                agent_state["tick"] += 1
            if agent_state["tick"] >= cfg.energy_interval:
                agent_state["tick"] = 0
                agent_state["energy"] = max(0, agent_state["energy"] - 1)
            if agent_state["energy"] == 0 and not caught:
                starved_agents.append(name)

        # --- 3. Food regrowth ---
        for food_pos in list(self.food_timers):
            self.food_timers[food_pos] -= 1
            if self.food_timers[food_pos] <= 0:
                del self.food_timers[food_pos]
                # Only regrow if the cell is back to its original terrain (e.g. no trap on it now).
                if self.grid[food_pos] == self.base_grid[food_pos]:
                    self.grid[food_pos] = FOOD

        # --- 4. Determine the outcome and terminal rewards ---
        self.t += 1
        hider_starved = HIDER in starved_agents and SEEKER not in starved_agents  # if both starve at once, the hider wins
        seeker_starved = SEEKER in starved_agents
        timed_out = (not caught) and (not starved_agents) and self.t >= cfg.max_steps

        if caught or hider_starved:                  # seeker wins
            outcome = "caught" if caught else "hider_starved"
            rewards[SEEKER] += cfg.catch_reward
            rewards[HIDER] -= cfg.catch_reward
        else:                                        # hider survives this step
            outcome = "seeker_starved" if seeker_starved else ("timeout" if timed_out else "running")
            rewards[HIDER] += cfg.survive_reward
            if timed_out or seeker_starved:
                rewards[SEEKER] -= cfg.timeout_penalty
        terminated = caught or bool(starved_agents)

        # --- 5. Package the per-agent return values ---
        terminations = {agent: terminated for agent in self.possible_agents}
        truncations = {agent: timed_out for agent in self.possible_agents}
        observations = {agent: self._build_observation(agent) for agent in self.possible_agents}
        infos = {agent: self._build_info(agent) for agent in self.possible_agents}
        for agent in self.possible_agents:
            infos[agent]["caught"] = caught
            infos[agent]["outcome"] = outcome
            infos[agent]["hider_lost"] = caught or hider_starved

        if terminated or timed_out:
            self.agents = []                         # signals the episode is over
        if self.render_mode == "human" and self.auto_render:
            self.render()
        return observations, rewards, terminations, truncations, infos

    # -------------------------------------------------------------------------
    # Observations
    # -------------------------------------------------------------------------
    def _build_observation(self, name: str) -> Observation:
        """Egocentric observation: a (2R+1)x(2R+1) window centred on the agent, plus its own status."""
        view_radius, grid_size = self.cfg.view_range[name], self.cfg.size
        agent_state = self.state[name]
        opponent_state = self.state[self._opponent_of(name)]
        window_size = 2 * view_radius + 1

        terrain_view = np.full((window_size, window_size), -1, dtype=np.int8)   # -1 = outside the map
        opponent_view = np.zeros((window_size, window_size), dtype=np.int8)     # 1 where the other agent is visible

        center_row, center_col = agent_state["pos"]
        for row_offset in range(-view_radius, view_radius + 1):
            for col_offset in range(-view_radius, view_radius + 1):
                map_row, map_col = center_row + row_offset, center_col + col_offset
                if 0 <= map_row < grid_size and 0 <= map_col < grid_size:
                    window_row, window_col = row_offset + view_radius, col_offset + view_radius
                    terrain_view[window_row, window_col] = self.grid[map_row, map_col]
                    if (map_row, map_col) == opponent_state["pos"]:
                        opponent_view[window_row, window_col] = 1

        # Whether a trap could be placed right now (only meaningful for the hider).
        can_trap = (name == HIDER and agent_state["has_special"] and agent_state["stall"] == 0
                    and agent_state["energy"] >= self.cfg.special_cost
                    and self.can_place_trap(agent_state["pos"]))

        return {"view": terrain_view, "other": opponent_view, "energy": agent_state["energy"],
                "stalled": agent_state["stall"], "facing": agent_state["facing"],
                "special": int(agent_state["has_special"]), "can_trap": int(can_trap)}

    @staticmethod
    def obs_key(obs: Observation) -> ObservationKey:
        """Hashable key for tabular methods (Q-table / MC returns). Egocentric, so no absolute position."""
        return (tuple(obs["view"].ravel().tolist()), tuple(obs["other"].ravel().tolist()),
                int(obs["energy"]), int(obs["stalled"] > 0), int(obs["facing"]), int(obs["special"]),
                int(obs["can_trap"]))

    def _build_info(self, name: str) -> StepInfo:
        """Per-agent info returned by step(): feedback note and true positions/energy (for display and debugging;
        learning agents should only use their observation)."""
        agent_state = self.state[name]
        return {"pos": agent_state["pos"], "energy": agent_state["energy"],
                "other_pos": self.state[self._opponent_of(name)]["pos"],
                "note": self.notes.get(name, "")}

    # -------------------------------------------------------------------------
    # Rendering
    # -------------------------------------------------------------------------
    def render_ascii(self, fog_for: str | None = None) -> str:
        """Text map: # wall, ~ ice, T trap, F food, H hider, S seeker. With fog_for, unseen cells show '?'."""
        cell_symbols = {OPEN: ".", WALL: "#", TRAP: "T", ICE: "~", FOOD: "F"}
        text_rows: list[list[str]] = [[cell_symbols[int(cell)] for cell in grid_row] for grid_row in self.grid]

        # Fog of war: hide cells outside the chosen agent's view square.
        if fog_for:
            view_radius = self.cfg.view_range[fog_for]
            viewer_row, viewer_col = self.state[fog_for]["pos"]

            def is_visible(row: int, col: int) -> bool:
                return max(abs(row - viewer_row), abs(col - viewer_col)) <= view_radius

            text_rows = [[text_rows[row][col] if is_visible(row, col) else "?"
                          for col in range(self.cfg.size)]
                         for row in range(self.cfg.size)]

        # Draw agents on top (the other agent only if it is visible to the fogged viewer).
        for name, symbol in ((HIDER, "H"), (SEEKER, "S")):
            row, col = self.state[name]["pos"]
            if not fog_for or name == fog_for or is_visible(row, col):
                text_rows[row][col] = symbol
        return "\n".join("".join(text_row) for text_row in text_rows)

    def render(self, fog_for: str | None = None, caption: str | None = None) -> str | npt.NDArray[np.uint8] | None:
        """ansi/None -> text map. human -> pygame window. rgb_array -> image array.
        fog_for="hider"/"seeker" hides everything that agent cannot currently see."""
        if self.render_mode in (None, "ansi"):
            return self.render_ascii(fog_for)
        if self._renderer is None:
            from visuals import Renderer           # imported lazily so pygame is only needed for windows
            self._renderer = Renderer(self, self.render_mode)
        return self._renderer.draw(self, fog_for, caption)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
