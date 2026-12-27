"""Matplotlib visualisation: live robot animation + live inventory panel inside Jupyter, charts."""
import time
from collections import Counter

import matplotlib.pyplot as plt
from IPython.display import HTML, clear_output, display
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle, RegularPolygon

from core_algorithms.grid import MOVES

COLOURS = {"W1": "#1f77b4", "W2": "#17becf", "W3": "#ff7f0e", "W4": "#2ca02c"}
HUMAN_COLOURS = {"S1": "#e91e63", "S2": "#7b1fa2"}   # S1 horizontal supervisor, S2 vertical supervisor
_FALLBACK = plt.cm.tab10.colors


def _colour(wid):
    return COLOURS.get(wid, _FALLBACK[hash(wid) % 10])


def _hcolour(hid):
    return HUMAN_COLOURS.get(hid, "#e91e63")


def _at(traj, t):
    return traj[min(t, len(traj) - 1)]


def _figure(figsize=(11, 6.6)):
    """Grid on the left, live inventory panel on the right."""
    return plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [3.1, 1.0]})


# ----------------------------------------------------------------------------- building blocks
def draw_base(ax, grid):
    H, W = grid.height, grid.width
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(W))
    ax.set_yticks(range(H))
    ax.set_xticks([x - 0.5 for x in range(W + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(H + 1)], minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.5)
    ax.tick_params(which="both", length=0, labelsize=6)
    for r, c in grid.shelves:
        ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, facecolor="#5a5a5a", edgecolor="#333"))
    for r, c in grid.dropoffs:
        ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, facecolor="#a5d6a7", edgecolor="#2e7d32", lw=2))
        ax.text(c, r, "DROP", ha="center", va="center", fontsize=5.5, color="#1b5e20", weight="bold")


def _draw_items(ax, item_cells, qty, pending, new_items):
    """Stars with the remaining quantity under each. Gold = still has pending tasks, green label = NEW."""
    for item, (r, c) in item_cells.items():
        active = pending.get(item, 0) > 0
        ax.plot(c, r, marker="*", ms=11 if active else 7, color="#fbc02d" if active else "#cfd8dc",
                mec="#f57f17" if active else "#90a4ae", zorder=3)
        new = item in new_items
        ax.text(c, r + 0.5, f"{item}\n{qty.get(item, 0):,}", fontsize=4.8, ha="center", va="top", zorder=3,
                bbox=dict(facecolor="#c8e6c9" if new else "white", edgecolor="#2e7d32" if new else "none",
                          alpha=0.9, pad=0.3))


def _draw_humans(ax, human_trajs, t):
    for hid, htraj in human_trajs.items():
        col = _hcolour(hid)
        r, c = _at(htraj, t)
        for dr, dc in [(0, 0)] + MOVES:
            ax.add_patch(Rectangle((c + dc - .5, r + dr - .5), 1, 1, facecolor=col, alpha=0.15, zorder=2))
        ax.add_patch(RegularPolygon((c, r), 3, radius=0.42, facecolor=col, edgecolor="k", zorder=5))
        ax.text(c, r + 0.1, hid, fontsize=6, color="white", ha="center", va="center", zorder=6, weight="bold")


def draw_inventory(ax, items, qty, taken, new_items, title="Inventory (live)"):
    ax.clear()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 0.995, title, fontsize=9, weight="bold", va="top")
    ax.text(0.0, 0.955, "item", fontsize=6.5, color="#555", va="top")
    ax.text(0.70, 0.955, "in stock", fontsize=6.5, color="#555", ha="right", va="top")
    ax.text(1.0, 0.955, "taken", fontsize=6.5, color="#555", ha="right", va="top")
    dy = min(0.043, 0.92 / max(len(items), 1))
    for i, item in enumerate(items):
        y = 0.92 - i * dy
        new = item in new_items
        ax.text(0.0, y, item + ("  NEW" if new else ""), fontsize=6.8, va="top", weight="bold" if new else "normal",
                color="#2e7d32" if new else "k")
        ax.text(0.70, y, f"{qty.get(item, 0):,}", fontsize=6.8, ha="right", va="top")
        if taken.get(item, 0):
            ax.text(1.0, y, f"-{taken[item]}", fontsize=6.8, ha="right", va="top", color="#c62828")


def _state(result, t):
    picked, dropped = Counter(), 0
    for p in result.plans.values():
        for e in p.events:
            if e["t"] <= t:
                if e["type"] == "pickup":
                    picked[e["item"]] += 1
                else:
                    dropped += 1
    pending = Counter(task.item for task in result.tasks)
    pending.subtract(picked)
    qty = {i: result.inventory_before.get(i, 0) - picked[i] for i in result.item_cells}
    return picked, pending, qty, dropped


def _carrying(plan, t):
    state = None
    for e in plan.events:
        if e["t"] <= t:
            state = e["item"] if e["type"] == "pickup" else None
    return state


# ----------------------------------------------------------------------------- main frame
def draw_frame(ax, grid, result, t, ax_inv=None, trail=6):
    """Warehouse at tick t: shelves, items with LIVE stock, both supervisors (+buffers), robots."""
    ax.clear()
    draw_base(ax, grid)
    picked, pending, qty, delivered = _state(result, t)
    _draw_items(ax, result.item_cells, qty, pending, result.new_items)
    _draw_humans(ax, result.human_trajs, t)
    for wid, plan in result.plans.items():
        col = _colour(wid)
        r, c = _at(plan.trajectory, t)
        past = [_at(plan.trajectory, max(t - k, 0)) for k in range(trail, -1, -1)]
        ax.plot([p[1] for p in past], [p[0] for p in past], color=col, alpha=0.5, lw=3, zorder=4)
        ax.add_patch(Circle((c, r), 0.34, facecolor=col, edgecolor="k", zorder=5))
        ax.text(c, r, wid, color="white", fontsize=6.5, weight="bold", ha="center", va="center", zorder=6)
        if _carrying(plan, t):
            ax.add_patch(Rectangle((c - .17, r - .55), .34, .22, facecolor="#8d6e63", edgecolor="k", zorder=6))
    ax.set_title(f"{result.mission_name}   |   tick {t}/{result.makespan}   |   delivered {delivered}/{len(result.tasks)}",
                 fontsize=9)
    if ax_inv is not None:
        draw_inventory(ax_inv, list(result.item_cells), qty, picked, result.new_items)


def play_live(grid, result, step=1, delay=0.1, figsize=(11, 6.6)):
    """Redraws the same output cell every tick -> robots, supervisors and stock move live."""
    fig, (ax, ax_inv) = _figure(figsize)
    for t in range(0, result.makespan + 1, step):
        draw_frame(ax, grid, result, t, ax_inv)
        fig.tight_layout()
        clear_output(wait=True)
        display(fig)
        time.sleep(delay)
    plt.close(fig)


def animation_html(grid, result, step=3, interval=150, figsize=(11, 6.6)):
    """Replayable animation with a slider (no ffmpeg needed). Use a larger step to keep it light."""
    fig, (ax, ax_inv) = _figure(figsize)
    anim = FuncAnimation(fig, lambda t: draw_frame(ax, grid, result, t, ax_inv),
                         frames=range(0, result.makespan + 1, step), interval=interval)
    html = anim.to_jshtml()
    plt.close(fig)
    return HTML(html)


# ----------------------------------------------------------------------------- environment views
def plot_environment(grid, coordinator, title="Warehouse environment", figsize=(11, 6.6)):
    """Current state of the world: items on the grid with stock, NEW arrivals, homes, both patrols."""
    env = coordinator.env
    fig, (ax, ax_inv) = _figure(figsize)
    draw_base(ax, grid)
    cells = coordinator.pick_cells
    _draw_items(ax, cells, env.stock, {i: 1 for i in cells}, env.new_items)
    for w in coordinator.workers:
        r, c = w.home
        ax.add_patch(Circle((c, r), 0.34, facecolor=_colour(w.worker_id), edgecolor="k", zorder=5))
        ax.text(c, r, w.worker_id, color="white", fontsize=6.5, weight="bold", ha="center", va="center", zorder=6)
    for hid, traj in coordinator.human_trajs.items():
        pts = list(dict.fromkeys(traj[:400]))
        ax.plot([p[1] for p in pts], [p[0] for p in pts], "--", color=_hcolour(hid), lw=1.4, zorder=2)
        ax.text(pts[0][1], pts[0][0] - 0.55, f"{hid} patrol", color=_hcolour(hid), fontsize=6.5, weight="bold")
    ax.set_title(title, fontsize=9)
    draw_inventory(ax_inv, list(cells), env.stock, {}, env.new_items, "Inventory (now)")
    fig.tight_layout()
    plt.show()


def plot_paths(grid, result, figsize=(7.5, 7.5)):
    fig, ax = plt.subplots(figsize=figsize)
    draw_base(ax, grid)
    for i, (wid, plan) in enumerate(result.plans.items()):
        off = (i - 1.5) * 0.08
        ax.plot([p[1] + off for p in plan.trajectory], [p[0] + off for p in plan.trajectory],
                color=_colour(wid), lw=1.6, alpha=0.8, label=wid)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=8)
    ax.set_title(f"{result.mission_name}: full A* trajectories of the four workers")
    plt.show()


def plot_timeline(result, figsize=(10, 2.8)):
    """Gantt-style view: coloured = moving, grey = waiting/dwelling, markers = pick-up / drop-off."""
    fig, ax = plt.subplots(figsize=figsize)
    for i, (wid, plan) in enumerate(result.plans.items()):
        for t in range(len(plan.trajectory) - 1):
            moving = plan.trajectory[t] != plan.trajectory[t + 1]
            ax.broken_barh([(t, 1)], (i - 0.35, 0.7), facecolors=_colour(wid) if moving else "#cccccc")
        for e in plan.events:
            ax.plot(e["t"], i, marker="v" if e["type"] == "pickup" else "s", color="k", ms=4)
    ax.set_yticks(range(len(result.plans)))
    ax.set_yticklabels(list(result.plans))
    ax.set_xlabel("tick")
    ax.set_title(f"{result.mission_name}: worker timeline (▼ pick-up, ■ drop-off, grey = waiting)")
    plt.tight_layout()
    plt.show()


def plot_units_picked(env, figsize=(8, 5)):
    """Stacked bars: units delivered per item in each mission (stock numbers are large, picks are small)."""
    import pandas as pd
    df = pd.DataFrame({f"Mission {i}": c for i, c in enumerate(env.picked_by_mission, 1)}).fillna(0)
    ax = df.plot.barh(stacked=True, figsize=figsize, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][:len(df.columns)])
    ax.set_xlabel("units delivered")
    ax.set_title("Units removed from inventory per mission")
    plt.tight_layout()
    plt.show()


def plot_worker_load(results, figsize=(8, 3.2)):
    """Tasks completed per worker in every mission - shows all four workers are used."""
    import pandas as pd
    df = pd.DataFrame({r.mission_name: r.metrics["tasks_per_worker"] for r in results})
    ax = df.plot.bar(figsize=figsize, rot=0)
    ax.set_ylabel("tasks completed")
    ax.set_title("Workload per worker and mission")
    plt.tight_layout()
    plt.show()


def plot_heuristic_benchmark(df, figsize=(9, 3.2)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    df["mean_nodes_expanded"].plot.bar(ax=axes[0], color="#1f77b4", rot=0)
    axes[0].set_title("Mean nodes expanded")
    df["mean_time_ms"].plot.bar(ax=axes[1], color="#ff7f0e", rot=0)
    axes[1].set_title("Mean runtime (ms)")
    plt.tight_layout()
    plt.show()


def plot_strategy_comparison(df, figsize=(7, 3.2)):
    ax = df[["vertex_conflicts", "swap_conflicts", "human_proximity_violations"]].plot.bar(
        figsize=figsize, rot=0, color=["#d62728", "#9467bd", "#e91e63"])
    ax.set_title("Safety violations: independent A* vs Space-Time A*")
    ax.set_ylabel("count")
    plt.tight_layout()
    plt.show()


def plot_scalability(df, figsize=(9, 3.2)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].plot(df["tasks"], df["planning_s"], marker="o")
    axes[0].set_xlabel("tasks")
    axes[0].set_ylabel("planning time (s)")
    axes[0].set_title("Planning time")
    axes[1].plot(df["tasks"], df["makespan"], marker="o", color="#2ca02c")
    axes[1].set_xlabel("tasks")
    axes[1].set_ylabel("makespan (ticks)")
    axes[1].set_title("Mission length")
    plt.tight_layout()
    plt.show()
