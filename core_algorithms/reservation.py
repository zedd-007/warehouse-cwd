"""Space-time reservation table: how robots 'see' each other's FUTURE positions (moving obstacles)."""
from .grid import MOVES


class ReservationTable:
    """Stores which cell is occupied at which tick.

    * vertex  : {(cell, t): owner}     - cell is occupied at tick t
    * edges   : {(a, b, t)}            - an agent moves a -> b between tick t and t+1
    * parked  : {cell: (t_from, owner)} - an agent that finished its mission rests there forever
    """

    def __init__(self):
        self.vertex = {}
        self.edges = set()
        self.parked = {}
        self.last_time = {}

    def _reserve(self, cell, t, owner):
        self.vertex[(cell, t)] = owner
        if self.last_time.get(cell, -1) < t:
            self.last_time[cell] = t

    def reserve_trajectory(self, owner, trajectory, park=True):
        """Reserve a robot's complete plan (index in the list == tick)."""
        for t, cell in enumerate(trajectory):
            self._reserve(cell, t, owner)
            if t + 1 < len(trajectory) and trajectory[t + 1] != cell:
                self.edges.add((cell, trajectory[t + 1], t))
        if park:
            self.parked[trajectory[-1]] = (len(trajectory) - 1, owner)

    def reserve_human(self, owner, trajectory, margin=1):
        """Reserve a human's cell AND the 4 neighbours at every tick (hard safety buffer)."""
        for t, (r, c) in enumerate(trajectory):
            self._reserve((r, c), t, owner)
            if margin >= 1:
                for dr, dc in MOVES:
                    self._reserve((r + dr, c + dc), t, owner)

    # ----- queries used by A* -----
    def vertex_blocked(self, cell, t):
        if (cell, t) in self.vertex:
            return True
        p = self.parked.get(cell)
        return p is not None and t >= p[0]

    def edge_blocked(self, a, b, t):
        """Head-on swap: somebody moves b -> a during the same tick."""
        return (b, a, t) in self.edges

    def free_for(self, cell, t_start, t_end, park=False):
        """Can an agent stand on `cell` during [t_start, t_end] (or forever if park)?"""
        p = self.parked.get(cell)
        if p is not None and (park or p[0] <= t_end):
            return False
        if park:
            return self.last_time.get(cell, -1) < t_start
        return all((cell, t) not in self.vertex for t in range(t_start, t_end + 1))

    def proximity(self, cell, t):
        """How many reserved cells touch `cell` at tick t (used as a soft congestion penalty)."""
        r, c = cell
        return sum(((r + dr, c + dc), t) in self.vertex for dr, dc in MOVES)


def find_conflicts(robot_trajs, human_trajs=None, safety_margin=1):
    """Independent safety audit of final plans (does not trust the planner)."""
    human_trajs = human_trajs or {}
    ids = list(robot_trajs)
    T = max(len(tr) for tr in robot_trajs.values())

    def at(traj, t):
        return traj[min(t, len(traj) - 1)]

    vertex = swap = human = 0
    min_h = None
    for t in range(T):
        for i, a in enumerate(ids):
            pa = at(robot_trajs[a], t)
            for b in ids[i + 1:]:
                pb = at(robot_trajs[b], t)
                if pa == pb:
                    vertex += 1
                elif pa == at(robot_trajs[b], t + 1) and pb == at(robot_trajs[a], t + 1):
                    swap += 1
            for htraj in human_trajs.values():
                ph = at(htraj, t)
                d = abs(pa[0] - ph[0]) + abs(pa[1] - ph[1])
                min_h = d if min_h is None else min(min_h, d)
                if d <= safety_margin:
                    human += 1
    return {
        "vertex_conflicts": vertex,
        "swap_conflicts": swap,
        "human_proximity_violations": human,
        "min_human_distance": min_h,
    }
