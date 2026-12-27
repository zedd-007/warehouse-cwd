"""DELEGATOR agent: splits its tasks between its two workers using A* cost estimates."""


class Delegator:
    def __init__(self, name, dropoff, workers, planner):
        self.name = name
        self.dropoff = tuple(dropoff)
        self.workers = workers
        self.planner = planner
        for w in self.workers:
            w.dropoff = self.dropoff

    def allocate(self, tasks):
        """Greedy cost-based allocation + utilisation guarantee.

        Highest-priority tasks first; each task goes to the worker whose accumulated workload
        (A* cost of its previous tasks) plus the A* cost to reach this pick cell is smallest.
        UTILISATION GUARANTEE: if there are at least as many tasks as workers, no worker may be
        left idle - the last task of the busiest worker is handed to an idle one.
        """
        for w in self.workers:
            w.tasks = []
        load = {w.worker_id: 0.0 for w in self.workers}
        last = {w.worker_id: w.home for w in self.workers}
        for task in sorted(tasks, key=lambda t: (-t.priority, int(t.task_id[1:]))):
            best = min(self.workers, key=lambda w: (
                load[w.worker_id] + self.planner.static_cost(last[w.worker_id], task.pick_cell), w.worker_id))
            to_pick = self.planner.static_cost(last[best.worker_id], task.pick_cell)
            to_drop = self.planner.static_cost(task.pick_cell, self.dropoff)
            load[best.worker_id] += to_pick + to_drop
            last[best.worker_id] = self.dropoff
            task.delegator, task.worker = self.name, best.worker_id
            best.tasks.append(task)

        if len(tasks) >= len(self.workers):
            for idle in [w for w in self.workers if not w.tasks]:
                donor = max(self.workers, key=lambda w: len(w.tasks))
                if len(donor.tasks) > 1:
                    moved = donor.tasks.pop()
                    moved.worker = idle.worker_id
                    idle.tasks.append(moved)
        return {w.worker_id: list(w.tasks) for w in self.workers}
