"""Warehouse grid model: static map, shelves, drop-off bays and human patrol generation."""
from pathlib import Path

import numpy as np

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right (4-connected)


class WarehouseGrid:
    """2D occupancy grid. '#' = shelf (blocked), '.' = free aisle, 'D' = drop-off bay."""

    def __init__(self, rows):
        if not rows:
            raise ValueError("The warehouse map is empty.")
        if len({len(r) for r in rows}) != 1:
            raise ValueError("All map rows must have the same length.")
        self.rows = list(rows)
        self.height = len(rows)
        self.width = len(rows[0])
        self.shelves = {(r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "#"}
        self.dropoffs = sorted(
            [(r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "D"],
            key=lambda cell: cell[1],
        )
        if not self.dropoffs:
            raise ValueError("The map needs at least one drop-off bay ('D').")

    @classmethod
    def from_file(cls, path):
        lines = [ln.rstrip("\n") for ln in Path(path).read_text().splitlines() if ln.strip()]
        return cls(lines)

    def in_bounds(self, r, c):
        return 0 <= r < self.height and 0 <= c < self.width

    def is_free(self, r, c):
        """True if (r, c) is inside the map and not a shelf."""
        return self.in_bounds(r, c) and (r, c) not in self.shelves

    def neighbours(self, cell):
        r, c = cell
        return [(r + dr, c + dc) for dr, dc in MOVES if self.is_free(r + dr, c + dc)]

    def to_array(self):
        arr = np.zeros((self.height, self.width), dtype=int)
        for r, c in self.shelves:
            arr[r, c] = 1
        return arr


def generate_patrol(waypoints, horizon, ticks_per_cell=2):
    """Predictable back-and-forth patrol of a human walker (one cell per `ticks_per_cell` ticks).

    Returns a list with one (row, col) per tick for `horizon` ticks. Because the route is
    known in advance, the planner can treat it as a *moving obstacle* with a time schedule.
    """

    def line(a, b):
        r, c = a
        out = []
        while c != b[1]:
            c += 1 if b[1] > c else -1
            out.append((r, c))
        while r != b[0]:
            r += 1 if b[0] > r else -1
            out.append((r, c))
        return out

    path = [tuple(waypoints[0])]
    for a, b in zip(waypoints, waypoints[1:]):
        path += line(tuple(a), tuple(b))
    loop = path + path[-2:0:-1]
    traj = []
    while len(traj) < horizon:
        for cell in loop:
            traj.extend([cell] * ticks_per_cell)
    return traj[:horizon]
