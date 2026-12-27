"""Loads map / catalogue / config from data/ and wires up Coordinator -> Delegators -> Workers."""
import json
from pathlib import Path

from core_algorithms import WarehouseGrid, WarehousePlanner, generate_patrol

from .coordinator import Coordinator
from .delegator import Delegator
from .environment import WarehouseEnvironment
from .worker import Worker


def build_system(data_dir, llm=None, initial_stock=None, inbound=None, heuristic="static_bfs",
                 congestion_weight=0.3, with_humans=True):
    """initial_stock: {item: units} on the shelves at the start.
    inbound: {mission_number: {item: units}} - NEW objects that appear after that mission completes."""
    data_dir = Path(data_dir)
    grid = WarehouseGrid.from_file(data_dir / "warehouse_map.txt")
    catalog = json.loads((data_dir / "items.json").read_text())
    cfg = json.loads((data_dir / "config.json").read_text())

    for item, info in catalog.items():
        if not grid.is_free(*info["cell"]):
            raise ValueError(f"Item '{item}' is located on a blocked/outside cell {info['cell']}.")
    if initial_stock is None:
        initial_stock = {k: 500 for k in catalog}

    env = WarehouseEnvironment(catalog, initial_stock, inbound)
    planner = WarehousePlanner(grid, heuristic, congestion_weight)
    workers = [Worker(r["id"], r["home"], r["delegator"]) for r in cfg["robots"]]
    delegators = []
    for d in cfg["delegators"]:
        dropoff = tuple(d["dropoff"])
        if dropoff not in grid.dropoffs:
            raise ValueError(f"Drop-off {dropoff} of {d['name']} is not a 'D' cell in the map.")
        mine = [w for w in workers if w.delegator_name == d["name"]]
        delegators.append(Delegator(d["name"], dropoff, mine, planner))

    humans = {}
    if with_humans:
        for h in cfg.get("humans", []):
            humans[h["id"]] = generate_patrol([tuple(p) for p in h["waypoints"]], cfg["horizon"],
                                              h.get("ticks_per_cell", 2))
    return Coordinator(llm, delegators, planner, env, grid, humans,
                       cfg.get("pick_time", 2), cfg.get("drop_time", 2))
