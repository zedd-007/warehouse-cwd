# What changed compared with version 1

| File | Status | Change |
|---|---|---|
| data/warehouse_map.txt | CHANGED | 13x10 -> 15x15 grid (81 shelf cells, 2 drop-off bays in row 14) |
| data/items.json | CHANGED | 10 -> 20 items (10 start items + 5 arriving after mission 1 + 5 after mission 2); cells re-placed for the 15x15 map. No quantities here any more |
| data/config.json | CHANGED | new robot homes / drop-offs; 2 supervisors: S1 patrols row 6 (x-axis), S2 patrols column 8 (y-axis); horizon 600 -> 1500 ticks |
| agent_framework/environment.py | NEW | WarehouseEnvironment: inventory, stock check, commit after a mission, inbound deliveries (new objects), inventory_table() |
| agent_framework/coordinator.py | CHANGED | works on the live catalogue/stock, quantity+stock guardrails (max 10 per line, 30 tasks), balance rule that keeps every delegator/worker busy, complete_mission() (inventory update + inbound delivery), new metrics workers_used / tasks_per_worker / worker_utilisation_% |
| agent_framework/delegator.py | CHANGED | utilisation guarantee: no worker is left idle when there are enough tasks |
| agent_framework/prompts.py | CHANGED | parse prompt shows units in stock and allows quantity 1-10; assignment prompt demands every delegator is used |
| agent_framework/models.py | CHANGED | MissionResult carries mission name, items on the grid, inventory before/after, NEW items, delivered units |
| agent_framework/builder.py | CHANGED | build_system(data_dir, llm, initial_stock, inbound, ...) creates the environment |
| agent_framework/__init__.py | CHANGED | exports WarehouseEnvironment |
| utils/visualiser.py | CHANGED | live inventory panel, stock numbers on the grid, NEW-item highlight, two coloured supervisors with buffers, mission title, plot_environment, plot_units_picked, plot_worker_load |
| utils/experiments.py | CHANGED | scalability sizes 4-24 tasks |
| project_demonstration.ipynb | REWRITTEN | settings cell at the top (stock, deliveries, 3 requests), 3 missions with live animation, inventory/environment update after each, cross-mission analysis, evaluation, robustness |
| core_algorithms/* (grid, heuristics, reservation, astar) | UNCHANGED | the classical A* engine did not need to change |
| agent_framework/llm_client.py, worker.py | UNCHANGED | |
| requirements.txt, .env.example | UNCHANGED | |
