"""A* search implemented from scratch: classic 2D A* and Space-Time A* for moving obstacles."""
import heapq
import itertools
import math
from dataclasses import dataclass

from .grid import MOVES
from .heuristics import make_heuristic

ACTIONS = MOVES + [(0, 0)]  # four moves + WAIT


@dataclass
class StaticResult:
    path: list
    cost: float
    expanded: int


@dataclass
class PathResult:
    path: list         # path[i] is the cell occupied at tick (t0 + i); includes the dwell ('hold') ticks
    cost: float
    expanded: int
    generated: int
    end_time: int


def astar_2d(grid, start, goal, heuristic):
    """Classic A* on the static grid: f(n) = g(n) + h(n), g = number of steps."""
    if not (grid.is_free(*start) and grid.is_free(*goal)):
        return None
    h0 = heuristic(start, goal)
    if math.isinf(h0):
        return None
    counter = itertools.count()
    open_heap = [(h0, next(counter), start)]
    g = {start: 0}
    parent = {}
    closed = set()
    expanded = 0
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            path = [cur]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            return StaticResult(path, g[goal], expanded)
        for nb in grid.neighbours(cur):
            ng = g[cur] + 1
            if nb in closed or ng >= g.get(nb, math.inf):
                continue
            g[nb] = ng
            parent[nb] = cur
            heapq.heappush(open_heap, (ng + heuristic(nb, goal), next(counter), nb))
    return None


def space_time_astar(grid, start, goal, t0, reservations, heuristic, hold=0, park=False,
                     max_time=250, max_expansions=150000, congestion_weight=0.3):
    """A* over states (row, col, t) so robots can WAIT and dodge moving obstacles.

    * successors   : 4 moves + wait, each costs 1 (+ congestion penalty near reserved cells)
    * hard rules   : no vertex conflict, no head-on swap, no entering a human's safety buffer
    * heuristic    : h(cell, goal) ignoring time (admissible: penalties/waits only add cost)
    * goal test    : at the goal AND the cell stays free for `hold` ticks (loading/unloading),
                     or for ever if `park` (final parking spot)
    """
    h0 = heuristic(start, goal)
    if math.isinf(h0):
        return None
    counter = itertools.count()
    start_state = (start, t0)
    open_heap = [(h0, h0, next(counter), 0.0, start_state)]
    best_g = {start_state: 0.0}
    parent = {}
    closed = set()
    expanded = generated = 0
    while open_heap:
        _, _, _, g, state = heapq.heappop(open_heap)
        if state in closed:
            continue
        closed.add(state)
        expanded += 1
        cell, t = state
        if cell == goal and reservations.free_for(goal, t, t + hold, park):
            path = [cell]
            s = state
            while s in parent:
                s = parent[s]
                path.append(s[0])
            path.reverse()
            path.extend([goal] * hold)
            return PathResult(path, g, expanded, generated, t + hold)
        if expanded > max_expansions:
            return None
        if t - t0 >= max_time:
            continue
        for dr, dc in ACTIONS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not grid.is_free(*nxt):
                continue
            nt = t + 1
            if reservations.vertex_blocked(nxt, nt):
                continue
            if nxt != cell and reservations.edge_blocked(cell, nxt, t):
                continue
            ns = (nxt, nt)
            if ns in closed:
                continue
            ng = g + 1.0 + congestion_weight * reservations.proximity(nxt, nt)
            if ng >= best_g.get(ns, math.inf):
                continue
            best_g[ns] = ng
            parent[ns] = state
            generated += 1
            hh = heuristic(nxt, goal)
            heapq.heappush(open_heap, (ng + hh, hh, next(counter), ng, ns))
    return None


class WarehousePlanner:
    """Facade used by the agents: owns the grid, the chosen heuristic and search statistics."""

    def __init__(self, grid, heuristic="static_bfs", congestion_weight=0.3, max_time=250):
        self.grid = grid
        self.heuristic_name = heuristic
        self.heuristic = make_heuristic(heuristic, grid)
        self.congestion_weight = congestion_weight
        self.max_time = max_time
        self._cost_cache = {}
        self.total_expanded = 0
        self.search_calls = 0

    def static_cost(self, a, b):
        """Cheap A* cost estimate (no moving obstacles) used by delegators to compare workers."""
        if (a, b) not in self._cost_cache:
            res = astar_2d(self.grid, a, b, self.heuristic)
            self._cost_cache[(a, b)] = res.cost if res else math.inf
        return self._cost_cache[(a, b)]

    def plan(self, start, goal, t0, reservations, hold=0, park=False):
        self.search_calls += 1
        res = space_time_astar(self.grid, start, goal, t0, reservations, self.heuristic,
                               hold=hold, park=park, max_time=self.max_time,
                               congestion_weight=self.congestion_weight)
        if res:
            self.total_expanded += res.expanded
        return res
