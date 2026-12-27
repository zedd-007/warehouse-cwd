"""Quantitative experiments used in the report (heuristics, strategies, scalability)."""
import random
import time

import pandas as pd

from agent_framework.models import Task
from core_algorithms.astar import astar_2d
from core_algorithms.heuristics import HEURISTIC_NAMES, make_heuristic
from core_algorithms.reservation import find_conflicts


def benchmark_heuristics(grid, n_pairs=150, seed=7):
    """Single-robot A* on random start/goal pairs for every heuristic."""
    rng = random.Random(seed)
    free = [(r, c) for r in range(grid.height) for c in range(grid.width) if grid.is_free(r, c)]
    pairs = [tuple(rng.sample(free, 2)) for _ in range(n_pairs)]
    exact = make_heuristic("static_bfs", grid)
    optimum = {p: astar_2d(grid, p[0], p[1], exact).cost for p in pairs}
    rows = []
    for name in HEURISTIC_NAMES:
        h = make_heuristic(name, grid)
        expanded, ms, optimal = [], [], 0
        for p in pairs:
            t0 = time.perf_counter()
            res = astar_2d(grid, p[0], p[1], h)
            ms.append((time.perf_counter() - t0) * 1000)
            expanded.append(res.expanded)
            optimal += res.cost == optimum[p]
        rows.append({"heuristic": name, "mean_nodes_expanded": round(sum(expanded) / n_pairs, 1),
                     "mean_time_ms": round(sum(ms) / n_pairs, 3), "optimal_paths_%": round(100 * optimal / n_pairs, 1)})
    return pd.DataFrame(rows).set_index("heuristic")


def compare_strategies(coordinator, result):
    """Independent A* per robot (naive) vs Space-Time A* with reservations (ours)."""
    naive = coordinator.plan_naive()
    naive_tr = {k: p.trajectory for k, p in naive.items()}
    rows = {
        "Independent A* (naive)": {**find_conflicts(naive_tr, coordinator.human_trajs),
                                   "makespan": max(len(t) for t in naive_tr.values()) - 1},
        "Space-Time A* (ours)": {**find_conflicts(result.trajectories, coordinator.human_trajs),
                                 "makespan": result.makespan},
    }
    return pd.DataFrame(rows).T


def benchmark_scalability(coordinator, sizes=(4, 8, 12, 16, 20, 24), seed=3):
    """Random missions of growing size (LLM bypassed so timing measures the classical engine only)."""
    rng = random.Random(seed)
    items = list(coordinator.catalog)
    rows = []
    for n in sizes:
        coordinator.reset_audit()
        tasks = [Task(f"T{i + 1}", it, coordinator.pick_cells[it], rng.randint(1, 3))
                 for i, it in enumerate(rng.choices(items, k=n))]
        t0 = time.perf_counter()
        res = coordinator.dispatch(tasks, use_llm=False)
        dt = time.perf_counter() - t0
        m = res.metrics
        rows.append({"tasks": n, "completed": m["completed"], "makespan": m["makespan_ticks"],
                     "planning_s": round(dt, 3), "nodes_expanded": m["nodes_expanded"],
                     "collisions": m["vertex_conflicts"] + m["swap_conflicts"],
                     "human_violations": m["human_proximity_violations"]})
    return pd.DataFrame(rows)
