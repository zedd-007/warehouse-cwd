"""COORDINATOR agent: LLM-facing brain. The LLM only formulates/assigns; A* does the reasoning."""
import json
import re
import time
from collections import Counter

from core_algorithms.reservation import ReservationTable, find_conflicts

from .llm_client import LLMError
from .models import MissionResult, Task
from .prompts import SUMMARY_SYSTEM, assign_system_prompt, parse_system_prompt

RECOVERABLE = (LLMError, ValueError, TypeError, KeyError, AttributeError)


class Coordinator:
    MAX_QTY = 10      # units per order line
    MAX_TASKS = 30    # tasks per mission

    def __init__(self, llm, delegators, planner, env, grid, human_trajs=None, pick_time=2, drop_time=2):
        self.llm = llm
        self.delegators = delegators
        self.workers = [w for d in delegators for w in d.workers]
        self.planner = planner
        self.env = env                      # dynamic inventory / inbound deliveries
        self.grid = grid
        self.human_trajs = human_trajs or {}
        self.pick_time, self.drop_time = pick_time, drop_time
        self.audit, self.rejected = [], []

    # ------------------------------------------------------------------ dynamic catalogue
    @property
    def catalog(self):
        """Only items that are on the shelves RIGHT NOW (grows when an inbound delivery arrives)."""
        return self.env.active_catalog()

    @property
    def pick_cells(self):
        return {k: tuple(v["cell"]) for k, v in self.catalog.items()}

    def _alias_map(self):
        out = {}
        for item, info in self.catalog.items():
            for a in [item, item.replace("_", " ")] + list(info.get("aliases", [])):
                out[a.lower()] = item
        return out

    # ------------------------------------------------------------------ audit trail
    def reset_audit(self):
        self.audit, self.rejected = [], []

    def _log(self, step, source, detail):
        self.audit.append({"step": step, "source": source, "detail": detail})

    # ------------------------------------------------------------------ 1. LLM: parse request
    def resolve_item(self, name):
        return self._alias_map().get(str(name).strip().lower().replace("-", " ").replace("_", " "))

    @staticmethod
    def _clamp(value, lo, hi):
        try:
            v = int(float(value))
        except (TypeError, ValueError):
            v = lo
        return max(lo, min(hi, v))

    def _limit(self, item, qty, pri):
        """Guardrails on quantity: per-line cap and the units really in stock."""
        raw = qty
        qty = self._clamp(qty, 1, self.MAX_QTY)
        if self._clamp(raw, 1, 10 ** 9) > self.MAX_QTY:
            self._log("guardrail", "validator", f"{item}: quantity {raw} capped at {self.MAX_QTY} per order line")
        avail = self.env.available(item)
        if avail <= 0:
            self.rejected.append(f"{item} (out of stock)")
            return None
        if qty > avail:
            self._log("guardrail", "validator", f"{item}: only {avail} in stock, quantity clipped")
            qty = avail
        return item, qty, self._clamp(pri, 1, 3)

    def _validate_orders(self, data):
        orders = data.get("orders") if isinstance(data, dict) else None
        if not isinstance(orders, list):
            raise ValueError("LLM output has no 'orders' list.")
        valid = []
        for o in orders:
            if not isinstance(o, dict):
                continue
            item = self.resolve_item(o.get("item", ""))
            if item is None:      # guardrail against hallucinated or not-yet-arrived stock
                self.rejected.append(f"{o.get('item')} (not in the current catalogue)")
                continue
            lim = self._limit(item, o.get("quantity", 1), o.get("priority", 1))
            if lim:
                valid.append(lim)
        if not valid:
            raise ValueError("No valid catalogue items in LLM output.")
        return valid

    def _keyword_parse(self, text):
        """Deterministic fallback parser (used if Ollama is down or returns garbage)."""
        orders, alias_map = [], self._alias_map()
        for clause in re.split(r"[,.;]|\band\b|\bthen\b|\bplus\b", text.lower()):
            urgent = any(w in clause for w in ("urgent", "asap", "rush", "immediately", "priority"))
            qty = re.search(r"\b(\d+)\b", clause)
            found = {item for alias, item in alias_map.items() if re.search(rf"\b{re.escape(alias)}\b", clause)}
            for item in found:
                lim = self._limit(item, qty.group(1) if qty else 1, 3 if urgent else 1)
                if lim:
                    orders.append(lim)
        return orders

    def parse_request(self, request):
        self.reset_audit()
        try:
            if self.llm is None:
                raise LLMError("No LLM configured.")
            stock = self.env.snapshot()
            data = self.llm.chat_json(parse_system_prompt(self.catalog, stock), request)
            orders = self._validate_orders(data)
            self._log("parse_request", f"LLM ({self.llm.model})", f"{len(orders)} order line(s) validated")
        except RECOVERABLE as exc:
            orders = self._keyword_parse(request)
            self._log("parse_request", "FALLBACK keyword parser", f"LLM unusable ({exc}); "
                      f"{len(orders)} order line(s) found")
        if self.rejected:
            self._log("guardrail", "validator", f"Rejected: {self.rejected}")
        tasks, n, cells = [], 1, self.pick_cells
        for item, qty, pri in sorted(orders, key=lambda o: -o[2]):
            for _ in range(qty):
                if n > self.MAX_TASKS:
                    self._log("guardrail", "validator", f"Task cap of {self.MAX_TASKS} reached; extra tasks dropped")
                    return tasks
                tasks.append(Task(f"T{n}", item, cells[item], pri))
                n += 1
        return tasks

    # ------------------------------------------------------------------ 2. LLM: assign to delegators
    def _nearest_delegator(self, task):
        return min(self.delegators, key=lambda d: abs(task.pick_cell[1] - d.dropoff[1])).name

    def _zone_assignment(self, tasks):
        names = [d.name for d in self.delegators]
        load = {n: 0 for n in names}
        out = {}
        for t in sorted(tasks, key=lambda t: (-t.priority, int(t.task_id[1:]))):
            n = self._nearest_delegator(t)
            other = min(names, key=lambda x: load[x])
            if load[n] - load[other] >= 2:
                n = other
            out[t.task_id] = n
            load[n] += 1
        return out

    def _validate_assignment(self, data, tasks):
        names = [d.name for d in self.delegators]
        a = data["assignments"]
        if not isinstance(a, dict) or set(a) != {t.task_id for t in tasks}:
            raise ValueError("Assignment does not cover exactly the task ids.")
        if any(v not in names for v in a.values()):
            raise ValueError("Assignment names an unknown delegator.")
        loads = [list(a.values()).count(n) for n in names]
        need = min(len(d.workers) for d in self.delegators)
        if len(tasks) >= need * len(names) and min(loads) < need:
            raise ValueError(f"A delegator would have fewer tasks than workers {loads}.")
        if max(loads) - min(loads) > max(2, len(tasks) // 4):
            raise ValueError(f"Assignment too unbalanced {loads}.")
        return dict(a)

    def assign_to_delegators(self, tasks, use_llm=True):
        if not tasks:
            return {}
        if use_llm and self.llm is not None:
            try:
                payload = {"tasks": [{"id": t.task_id, "item": t.item, "pick_row_col": list(t.pick_cell),
                                      "priority": t.priority, "nearest_delegator": self._nearest_delegator(t)}
                                     for t in tasks]}
                data = self.llm.chat_json(assign_system_prompt(self.delegators), json.dumps(payload))
                result = self._validate_assignment(data, tasks)
                loads = {d.name: list(result.values()).count(d.name) for d in self.delegators}
                self._log("assign", f"LLM ({self.llm.model})", f"accepted, loads {loads}")
                return result
            except RECOVERABLE as exc:
                self._log("assign", "FALLBACK zone rule", f"LLM assignment rejected ({exc})")
        result = self._zone_assignment(tasks)
        if not (use_llm and self.llm is not None):
            self._log("assign", "zone rule", f"{ {d.name: list(result.values()).count(d.name) for d in self.delegators} }")
        return result

    # ------------------------------------------------------------------ 3. classical planning
    def _plan_once(self, order):
        reservations = ReservationTable()
        for hid, traj in self.human_trajs.items():
            reservations.reserve_human(hid, traj, margin=1)
        plans = {}
        for w in order:
            plan = w.plan_mission(self.planner, reservations, self.pick_time, self.drop_time)
            reservations.reserve_trajectory(w.worker_id, plan.trajectory, park=True)
            plans[w.worker_id] = plan
        return plans

    def plan_with_retries(self, max_attempts=5):
        """Prioritised planning; if a robot gets boxed in, retry with another priority order."""
        def key(w):
            top = max((t.priority for t in w.tasks), default=0)
            return (1 if w.tasks else 0, -top, w.worker_id)
        base = sorted(self.workers, key=key)
        candidates = [base, list(reversed(base))] + [base[i:] + base[:i] for i in range(1, len(base))]
        best, tried = None, 0
        for order in candidates[:max_attempts]:
            tried += 1
            plans = self._plan_once(order)
            failures = sum(len(p.failed) + (0 if p.returned_home else 1) for p in plans.values())
            makespan = max(len(p.trajectory) for p in plans.values())
            if best is None or (failures, makespan) < best[0]:
                best = ((failures, makespan), plans, order)
            if failures == 0:
                break
        self._log("planning", "Space-Time A*", f"{tried} priority order(s) tried; priority order used: "
                  f"{[w.worker_id for w in best[2]]}; unresolved failures: {best[0][0]}")
        return best[1]

    def plan_naive(self):
        """BASELINE for the report: every robot plans alone (no knowledge of other robots/humans)."""
        return {w.worker_id: w.plan_mission(self.planner, ReservationTable(), self.pick_time, self.drop_time)
                for w in self.workers}

    # ------------------------------------------------------------------ 4. orchestration
    def dispatch(self, tasks, use_llm=True, request="", mission_name=""):
        started = time.perf_counter()
        for w in self.workers:
            w.tasks = []
        assignment = self.assign_to_delegators(tasks, use_llm)
        for d in self.delegators:
            mine = [t for t in tasks if assignment.get(t.task_id) == d.name]
            d.allocate(mine)
            self._log("delegate", d.name, "; ".join(f"{w.worker_id}: {len(w.tasks)} task(s)" for w in d.workers))
        expanded_before = self.planner.total_expanded
        plans = self.plan_with_retries()
        metrics = self._metrics(plans, tasks, time.perf_counter() - started,
                                self.planner.total_expanded - expanded_before)
        delivered = Counter(e["item"] for p in plans.values() for e in p.events if e["type"] == "dropoff")
        return MissionResult(request, tasks, plans, self.human_trajs, list(self.audit), metrics,
                             list(self.rejected), mission_name=mission_name,
                             item_cells=dict(self.pick_cells), inventory_before=self.env.snapshot(),
                             new_items=set(self.env.new_items), delivered=dict(delivered))

    def complete_mission(self, result):
        """Mission finished: remove delivered units from stock, then apply the inbound delivery
        (NEW objects appear on the grid). Returns the arrivals {item: units}."""
        self.env.commit(result.delivered)
        result.inventory_after = self.env.snapshot()
        arrivals = self.env.apply_inbound()
        self.reset_audit()
        return arrivals

    def _metrics(self, plans, tasks, seconds, expanded):
        moves = waits = dwell = 0
        moves_by = {}
        for wid, p in plans.items():
            m = 0
            for a, b in zip(p.trajectory, p.trajectory[1:]):
                m += a != b
                waits += a == b
            moves += m
            moves_by[wid] = m
            dwell += sum(self.pick_time if e["type"] == "pickup" else self.drop_time for e in p.events)
        failed = {tid for p in plans.values() for tid in p.failed}
        trajs = {k: p.trajectory for k, p in plans.items()}
        conflicts = find_conflicts(trajs, self.human_trajs)
        makespan = max(len(t) for t in trajs.values()) - 1
        completed = len(tasks) - len(failed)
        done_by = {wid: sum(e["type"] == "dropoff" for e in p.events) for wid, p in plans.items()}
        return {"tasks_total": len(tasks), "completed": completed, "failed": sorted(failed),
                "workers_used": sum(1 for n in done_by.values() if n > 0),
                "tasks_per_worker": done_by,
                "worker_utilisation_%": {w: round(100 * m / makespan) if makespan else 0 for w, m in moves_by.items()},
                "makespan_ticks": makespan, "total_moves": int(moves),
                "idle_wait_ticks": int(waits - dwell), "nodes_expanded": expanded,
                "planning_seconds": round(seconds, 3),
                "throughput_per_100_ticks": round(100 * completed / makespan, 2) if makespan else 0.0,
                **conflicts}

    def summarise(self, result):
        facts = {k: v for k, v in result.metrics.items() if k != "min_human_distance"}
        facts["mission"] = result.mission_name
        facts["min_human_distance_cells"] = result.metrics["min_human_distance"]
        facts["units_delivered"] = result.delivered
        facts["rejected_items"] = result.rejected_items
        facts["fallback_used"] = any("FALLBACK" in a["source"] for a in result.audit_log)
        try:
            if self.llm is None:
                raise LLMError("No LLM configured.")
            return self.llm.chat_text(SUMMARY_SYSTEM, json.dumps(facts))
        except RECOVERABLE:
            m = result.metrics
            return (f"{m['completed']}/{m['tasks_total']} tasks delivered in {m['makespan_ticks']} ticks using "
                    f"{m['workers_used']} workers, with {m['vertex_conflicts'] + m['swap_conflicts']} robot collisions and "
                    f"{m['human_proximity_violations']} supervisor-safety violations. (Template summary - LLM unavailable.)")

    def run(self, request, mission_name=""):
        tasks = self.parse_request(request)
        result = self.dispatch(tasks, use_llm=True, request=request, mission_name=mission_name)
        result.summary = self.summarise(result)
        return result
