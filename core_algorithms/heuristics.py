"""Heuristic functions h(cell, goal) for A*. All of them are admissible (never overestimate)."""
import math
from collections import deque

from .grid import MOVES

HEURISTIC_NAMES = ["zero", "euclidean", "manhattan", "static_bfs"]


def zero_heuristic(cell, goal):
    """h = 0  ->  A* degenerates to Dijkstra / uniform-cost search (baseline)."""
    return 0.0


def euclidean(cell, goal):
    return math.hypot(cell[0] - goal[0], cell[1] - goal[1])


def manhattan(cell, goal):
    """Exact distance on an empty 4-connected grid; admissible and consistent here."""
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


class StaticDistanceHeuristic:
    """CUSTOM HEURISTIC: exact shortest-path distance on the static map (shelves only).

    A backward BFS from the goal gives the true distance ignoring other robots/humans.
    Moving obstacles can only make the real cost larger, so the heuristic stays admissible
    and consistent, but it is far better informed than Manhattan because it 'sees' shelves.
    """

    def __init__(self, grid):
        self.grid = grid
        self._cache = {}

    def _bfs(self, goal):
        dist = {goal: 0}
        queue = deque([goal])
        while queue:
            cur = queue.popleft()
            for nb in self.grid.neighbours(cur):
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        return dist

    def __call__(self, cell, goal):
        if goal not in self._cache:
            self._cache[goal] = self._bfs(goal)
        return self._cache[goal].get(cell, math.inf)


def make_heuristic(name, grid):
    table = {
        "zero": zero_heuristic,
        "euclidean": euclidean,
        "manhattan": manhattan,
        "static_bfs": StaticDistanceHeuristic(grid),
    }
    if name not in table:
        raise ValueError(f"Unknown heuristic '{name}'. Choose from {HEURISTIC_NAMES}.")
    return table[name]
