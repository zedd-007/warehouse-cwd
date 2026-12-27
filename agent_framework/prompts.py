"""All prompts live here so they can be inspected, versioned and discussed in the report."""


def parse_system_prompt(catalog, stock):
    lines = "\n".join(
        f'- {item}: {info.get("description", "")} (aliases: {", ".join(info.get("aliases", []))}; '
        f'units in stock: {stock.get(item, 0)})'
        for item, info in catalog.items()
    )
    return f"""You are the Coordinator of a robotic warehouse. Convert the customer's request into structured pick orders.

Only use items from this CURRENT catalogue (use the exact item id):
{lines}

Rules:
- Output ONLY a JSON object, no commentary.
- Schema: {{"orders": [{{"item": "<catalogue id>", "quantity": <integer 1-10>, "priority": <integer 1-3>}}]}}
- One order line per item. quantity = number of units requested (default 1).
- priority 3 = urgent / rush / ASAP, 2 = important, 1 = normal (default).
- Never invent items. If an item is not in the catalogue above, do NOT include it.
- If nothing can be fulfilled return {{"orders": []}}."""


def assign_system_prompt(delegators):
    desc = "\n".join(
        f"- {d.name}: drop-off bay at row {d.dropoff[0]}, col {d.dropoff[1]}; "
        f"manages workers {', '.join(w.worker_id for w in d.workers)}"
        for d in delegators
    )
    return f"""You are the Coordinator of a robotic warehouse with these delegators:
{desc}

Assign EVERY task to exactly one delegator. Prefer the delegator listed as 'nearest_delegator' for the task,
but keep the workload balanced so that BOTH delegators (and therefore all workers) stay busy:
each delegator must receive at least 2 tasks and the two loads may differ by at most max(2, 25% of all tasks).
Output ONLY JSON: {{"assignments": {{"T1": "<delegator name>", "T2": "<delegator name>"}}}}
Cover every task id exactly once and use only the delegator names above."""


SUMMARY_SYSTEM = (
    "You are a warehouse operations reporter. Write 3 to 4 plain-English sentences summarising the mission "
    "using ONLY the facts in the JSON the user sends. Do not invent numbers, items or events. "
    "'idle_wait_ticks' is the sum over all robots of ticks spent waiting (not loading) during the mission."
)
