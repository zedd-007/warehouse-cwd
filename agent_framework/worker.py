"""WORKER agent: one robotic forklift that executes its task list using A* paths."""
import time

from .models import WorkerPlan


class Worker:
    def __init__(self, worker_id, home, delegator_name):
        self.worker_id = worker_id
        self.home = tuple(home)
        self.delegator_name = delegator_name
        self.dropoff = None   # set by its Delegator
        self.tasks = []       # set by its Delegator

    def plan_mission(self, planner, reservations, pick_time=2, drop_time=2):
        """Plan: home -> (pick -> drop-off)* -> home, one Space-Time A* search per leg.

        The plan is only built from the reservations of higher-priority agents; the caller
        reserves it afterwards so lower-priority agents avoid it (prioritised planning).
        """
        started = time.perf_counter()
        pos, t = self.home, 0
        trajectory = [pos]
        events, failed, expanded = [], [], 0

        for task in self.tasks:
            leg1 = planner.plan(pos, task.pick_cell, t, reservations, hold=pick_time)
            leg2 = None
            if leg1 is not None:
                leg2 = planner.plan(task.pick_cell, self.dropoff, leg1.end_time, reservations, hold=drop_time)
            if leg1 is None or leg2 is None:
                failed.append(task.task_id)     # robot simply stays put and tries its next task
                continue
            trajectory.extend(leg1.path[1:])
            t = leg1.end_time
            events.append({"t": t, "type": "pickup", "task_id": task.task_id, "item": task.item})
            trajectory.extend(leg2.path[1:])
            t = leg2.end_time
            events.append({"t": t, "type": "dropoff", "task_id": task.task_id, "item": task.item})
            pos = self.dropoff
            expanded += leg1.expanded + leg2.expanded

        back = planner.plan(pos, self.home, t, reservations, park=True)
        returned = back is not None
        if returned:
            trajectory.extend(back.path[1:])
            expanded += back.expanded

        return WorkerPlan(self.worker_id, trajectory, events, failed, returned, expanded,
                          time.perf_counter() - started)
