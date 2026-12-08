"""
Q-learning seeker: a table of action values, learned by temporal-difference updates.

    Q(s, a)  <-  Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a')  -  Q(s, a) ]

It is "off-policy": it explores with epsilon-greedy, but the update target always uses the best next action.
The table is a dict (a hash table) keyed by (HideSeekEnv.obs_key(obs), chase hint, explore hint, food hint); each
value holds one Q-value per action. Only the environment's own rewards are used.

This file also holds SeekerMemory, a small map the seeker builds from its own observations. It supplies the three
hints in the key (which way to the hider's last seen spot, the nearest unexplored area and the nearest food) and
the check for when a leap can reach the hider. The DQN and Double DQN seekers import it too.

    python train.py agents/seekers/qlearning_seeker.py --opponent astar --episodes 5000 --env size=20
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from agents.AgentBase import NUM_ACTIONS, OUTSIDE_MAP, AgentBase
from gridworld import (DIRS, FOOD, ICE, OPEN, PERP, SEEKER, SPECIAL, TRAP, WALL, Cell, GridConfig, HideSeekEnv,
                       Observation, ObservationKey)

Offset = tuple[int, int]         # (row, column) relative to the seeker
NO_HINT = 4                      # a hint is a move action (0-3) or NO_HINT
PASSABLE = (OPEN, ICE, FOOD)     # cells the memory plans paths through (traps are avoided)
MAX_SEARCH_CELLS = 3000          # a hint search looks at no more cells than this (keeps big maps fast)


# =============================================================================
# Memory: a map built only from what the seeker has seen (shared with the DQN seekers)
# =============================================================================
@dataclass(frozen=True)
class Look:
    """What the seeker knows this step."""
    offset: Offset | None            # hider's position relative to me if it is in view, else None
    chase: int                       # first move toward where the hider was last seen
    explore: int                     # first move toward the nearest unexplored area
    food: int                        # first move toward the nearest food (only searched when energy is low)
    low_energy: bool
    on_food: bool
    aligned: bool                    # hider is straight ahead within leap range and I can leap


class SeekerMemory:
    """Per-episode map in the seeker's own coordinates: it starts at (0, 0) and counts its own moves.
    Ice slips make the position drift a little, which is fine because the hints only need to be roughly right."""

    def __init__(self, leap_dist: int, low_energy_at: int) -> None:
        self.leap_dist: int = leap_dist
        self.low_energy_at: int = low_energy_at
        self.reset()

    def reset(self) -> None:
        self.pos: Cell = (0, 0)
        self.known: dict[Cell, int] = {}          # cell -> terrain last seen there (OUTSIDE_MAP = off the map)
        self.last_seen: Cell | None = None        # where the hider was last seen
        self.ice_move: tuple[Cell, Cell, int] | None = None   # (start, expected end, move) of a move made off ice

    # --- Reading an observation ---
    def look(self, obs: Observation, can_leap: bool) -> Look:
        """Add the current window to the map and work out the hints. Safe to call twice on the same observation."""
        if self.ice_move is not None:
            self._correct_ice_slip(obs)
        hider_offset = self._record_window(obs)
        low_energy = obs["energy"] <= self.low_energy_at
        explore_hint, food_hint, chase_hint = self._hints(search_food=low_energy)

        return Look(
            offset=hider_offset,
            chase=chase_hint,
            explore=explore_hint,
            food=food_hint,
            low_energy=low_energy,
            on_food=AgentBase.standing_on(obs) == FOOD,
            aligned=can_leap and self._hider_straight_ahead(hider_offset, obs["facing"]),
        )

    def _hider_straight_ahead(self, hider_offset: Offset | None, facing: int) -> bool:
        """True if the hider is in a straight line in front of me, within leap range."""
        if hider_offset is None or facing not in DIRS:
            return False
        step_row, step_col = DIRS[facing]
        cells_ahead = [(n * step_row, n * step_col) for n in range(1, self.leap_dist + 1)]
        return hider_offset in cells_ahead

    def _record_window(self, obs: Observation) -> Offset | None:
        """Store every cell in view and update where the hider was last seen. Returns the hider's offset if visible."""
        view = obs["view"]
        radius = view.shape[0] // 2
        for window_row, cells in enumerate(view.tolist()):
            for window_col, cell_type in enumerate(cells):
                map_row = self.pos[0] + window_row - radius
                map_col = self.pos[1] + window_col - radius
                self.known[(map_row, map_col)] = cell_type

        hider_cells = np.argwhere(obs["other"])
        if len(hider_cells):
            offset = (int(hider_cells[0][0]) - radius, int(hider_cells[0][1]) - radius)
            self.last_seen = (self.pos[0] + offset[0], self.pos[1] + offset[1])
            return offset

        if self.last_seen is not None:        # the remembered spot is in view and empty: the hider moved on
            if max(abs(self.last_seen[0] - self.pos[0]), abs(self.last_seen[1] - self.pos[1])) <= radius:
                self.last_seen = None
        return None

    # --- Tracking my own movement ---
    def advance(self, action: int, obs: Observation) -> None:
        """Update my position for the action just chosen (call once per step)."""
        if obs["stalled"] > 0:                # frozen in a trap: the action is ignored
            return
        if action in DIRS:
            direction, max_cells = action, 1
        elif action == SPECIAL and obs["facing"] in DIRS:
            direction, max_cells = obs["facing"], self.leap_dist     # a leap: up to leap_dist cells, stops at walls
        else:
            return

        d_row, d_col = DIRS[direction]
        cells_moved = 0
        for k in range(1, max_cells + 1):
            if AgentBase.cell_at_offset(obs, k * d_row, k * d_col) in (OUTSIDE_MAP, WALL):
                break
            cells_moved = k
        start = self.pos
        if cells_moved:
            self.pos = (self.pos[0] + cells_moved * d_row, self.pos[1] + cells_moved * d_col)
        if action in DIRS and AgentBase.standing_on(obs) == ICE:
            self.ice_move = (start, self.pos, action)       # moving off ice can slip: check at the next observation

    def _correct_ice_slip(self, obs: Observation) -> None:
        """A move off ice can slip: one extra cell forward, or one cell sideways instead. Pick the position, out of
        those possibilities, whose surroundings best match the map built so far (on a tie, keep the expected one)."""
        start, expected, action = self.ice_move
        self.ice_move = None
        d_row, d_col = DIRS[action]
        candidates = [expected, (start[0] + 2 * d_row, start[1] + 2 * d_col), start]
        for sideways in PERP[action]:
            side_row, side_col = DIRS[sideways]
            candidates.append((start[0] + side_row, start[1] + side_col))
        self.pos = min(candidates, key=lambda cell: self._mismatches(obs, cell))

    def _mismatches(self, obs: Observation, position: Cell) -> int:
        """How many cells of the current window disagree with the map, if I were standing at `position`."""
        view = obs["view"]
        radius = view.shape[0] // 2
        count = 0
        for window_row, cells in enumerate(view.tolist()):
            for window_col, cell_type in enumerate(cells):
                remembered = self.known.get((position[0] + window_row - radius, position[1] + window_col - radius))
                if remembered is not None and remembered != cell_type:
                    count += 1
        return count

    # --- Hints: breadth-first search over the known map ---
    def _is_frontier(self, cell: Cell) -> bool:
        """A walkable cell next to a cell never seen: walking there reveals new map."""
        return any((cell[0] + d_row, cell[1] + d_col) not in self.known for d_row, d_col in DIRS.values())

    def _hints(self, search_food: bool) -> tuple[int, int, int]:
        """(explore, food, chase): the first move of the shortest known path to the nearest unexplored area,
        the nearest food and the hider's last seen cell. NO_HINT where there is no path."""
        explore = food = chase = NO_HINT
        first_move: dict[Cell, int] = {self.pos: NO_HINT}     # cell -> first move of the path from here to it
        queue: deque[Cell] = deque([self.pos])
        searched = 0
        while queue and searched < MAX_SEARCH_CELLS:
            cell = queue.popleft()
            searched += 1
            move = first_move[cell]
            if cell != self.pos:
                if explore == NO_HINT and self._is_frontier(cell):
                    explore = move
                if search_food and food == NO_HINT and self.known[cell] == FOOD:
                    food = move
                if chase == NO_HINT and cell == self.last_seen:
                    chase = move
                found_all = (explore != NO_HINT and (food != NO_HINT or not search_food)
                             and (chase != NO_HINT or self.last_seen is None))
                if found_all:
                    break
            for action, (d_row, d_col) in DIRS.items():
                neighbour = (cell[0] + d_row, cell[1] + d_col)
                if neighbour not in first_move and self.known.get(neighbour) in PASSABLE:
                    first_move[neighbour] = action if cell == self.pos else move
                    queue.append(neighbour)
        return explore, food, chase


def allowed_actions(agent: AgentBase, obs: Observation, look: Look, restrict_leap: bool) -> list[int]:
    """The actions a learning seeker chooses from: moves (not onto a visible trap), EAT on food, and a leap.
    A leap costs energy, so with restrict_leap it is only allowed when the hider is lined up ahead.
    WAIT is left out (it is free, so an untrained seeker would just stand still), except when frozen in a trap."""
    actions = agent.legal_actions(obs, allow_wait=False, allow_special=look.aligned or not restrict_leap)
    safe = [a for a in actions if a not in DIRS or AgentBase.cell_at_offset(obs, *DIRS[a]) != TRAP]
    return safe or actions


# =============================================================================
# The Q-learning seeker
# =============================================================================
State = tuple[ObservationKey, int, int, int]     # (obs_key, chase hint, explore hint, food hint)


class QLearningSeeker(AgentBase):
    algo = "qlearning"
    role = SEEKER

    def __init__(
        self,
        role: str | None = None,
        seed: int | None = None,
        config: GridConfig | None = None,
        # --- learning ---
        gamma: float = 0.9,             # discount factor: how much future reward counts
        alpha: float = 0.1,             # learning rate: how far each update moves a Q-value
        # --- exploration ---
        epsilon: float = 1.0,           # starting chance of a random action
        epsilon_min: float = 0.05,      # the chance never drops below this
        epsilon_decay: float = 0.999,   # epsilon is multiplied by this after every episode
        # --- training-only bonus reward ---
        chase_bonus: float = 0.3,       # for each cell closer to the hider while it stays in view (0 = off)
        # --- action rules ---
        restrict_leap: bool = True,     # only allow a leap when the hider is lined up ahead
    ) -> None:
        # Record the settings so load() can rebuild the agent, then keep them as attributes.
        super().__init__(
            role, seed, config,
            gamma=gamma, alpha=alpha,
            epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay,
            chase_bonus=chase_bonus, restrict_leap=restrict_leap,
        )
        self.gamma: float = gamma
        self.alpha: float = alpha
        self.epsilon: float = epsilon
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay
        self.chase_bonus: float = chase_bonus
        self.restrict_leap: bool = restrict_leap

        self.memory: SeekerMemory = SeekerMemory(self.config.leap_dist, low_energy_at=max(2, self.max_energy // 3))
        self.q_table: dict[State, npt.NDArray[np.float64]] = {}     # state -> one value per action
        self.last_state: State | None = None                        # the state the last action was chosen in
        self.last_hider_offset: tuple[int, int] | None = None       # hider's offset before the last action

    def reset(self) -> None:
        self.memory.reset()
        self.last_state = None
        self.last_hider_offset = None

    @staticmethod
    def state_of(obs: Observation, look: Look) -> State:
        """The table key: the environment's own key for the observation, plus the three map hints."""
        return (HideSeekEnv.obs_key(obs), look.chase, look.explore, look.food)

    def q_values(self, state: State) -> npt.NDArray[np.float64]:
        return self.q_table.get(state, np.zeros(NUM_ACTIONS))     # unseen states start at 0

    # --- Acting ---
    def choose_action(self, obs: Observation) -> int:
        look = self.memory.look(obs, self.can_use_special(obs))
        state = self.state_of(obs, look)
        legal = allowed_actions(self, obs, look, self.restrict_leap)

        if self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.choice(legal))                  # explore
        else:
            values = self.q_values(state)[legal]                   # exploit, breaking ties at random
            action = int(self.rng.choice(np.array(legal)[values == values.max()]))

        self.last_state = state
        self.last_hider_offset = look.offset
        self.memory.advance(action, obs)
        return action

    # --- Learning ---
    def update(self, obs: Observation, action: int, reward: float, next_obs: Observation, done: bool) -> None:
        next_look = self.memory.look(next_obs, self.can_use_special(next_obs))
        reward += self.chase_bonus_for(next_look)

        # Q-learning target: reward + gamma * (value of the best allowed action in the next state).
        next_legal = allowed_actions(self, next_obs, next_look, self.restrict_leap)
        best_next = 0.0 if done else float(self.q_values(self.state_of(next_obs, next_look))[next_legal].max())
        target = reward + self.gamma * best_next

        values = self.q_table.setdefault(self.last_state, np.zeros(NUM_ACTIONS))
        values[action] += self.alpha * (target - values[action])

    def chase_bonus_for(self, next_look: Look) -> float:
        """Training-only extra reward: a bonus for each cell closer to the hider while it stays in view (negative if
        the gap grows, so moving back and forth earns nothing overall). update() is never called when playing."""
        if next_look.offset is None or self.last_hider_offset is None:
            return 0.0
        distance_before = abs(self.last_hider_offset[0]) + abs(self.last_hider_offset[1])
        distance_after = abs(next_look.offset[0]) + abs(next_look.offset[1])
        return self.chase_bonus * (distance_before - distance_after)

    def end_episode(self) -> None:
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)