"""Plain data containers shared by all agents."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Task:
    task_id: str
    item: str
    pick_cell: tuple
    priority: int = 1
    delegator: Optional[str] = None
    worker: Optional[str] = None


@dataclass
class WorkerPlan:
    worker_id: str
    trajectory: list                      # trajectory[t] = (row, col) at tick t
    events: list = field(default_factory=list)   # {"t", "type": pickup|dropoff, "task_id", "item"}
    failed: list = field(default_factory=list)   # task ids that could not be planned
    returned_home: bool = True
    expanded: int = 0
    planning_seconds: float = 0.0


@dataclass
class MissionResult:
    request: str
    tasks: list
    plans: dict
    human_trajs: dict
    audit_log: list
    metrics: dict
    rejected_items: list = field(default_factory=list)
    summary: str = ""
    # --- added for the dynamic environment / inventory ---
    mission_name: str = ""
    item_cells: dict = field(default_factory=dict)        # items on the grid during this mission -> cell
    inventory_before: dict = field(default_factory=dict)  # stock when the mission started
    inventory_after: dict = field(default_factory=dict)   # stock after complete_mission()
    new_items: set = field(default_factory=set)           # items that just arrived (highlighted NEW)
    delivered: dict = field(default_factory=dict)         # item -> units delivered

    @property
    def trajectories(self):
        return {wid: p.trajectory for wid, p in self.plans.items()}

    @property
    def makespan(self):
        return max(len(p.trajectory) for p in self.plans.values()) - 1
