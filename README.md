# Robotic Warehouse Picker Coordinator (CWD multi-agent system) - dynamic multi-mission version

1. Install Ollama (https://ollama.com), then:  `ollama pull llama3`
2. `pip install -r requirements.txt`
3. `copy .env.example .env`  (Windows)  or  `cp .env.example .env`  (no API key needed - Llama 3 is local)
4. `jupyter notebook project_demonstration.ipynb` and run all cells (Kernel > Restart & Run All)

The first code cell of the notebook is the place to edit: INITIAL_STOCK (quantities), INBOUND_DELIVERIES
(new objects that arrive after mission 1 / 2) and MISSIONS (the three requests).

Folders: core_algorithms/ (A*, heuristics, reservation table) - agent_framework/ (Coordinator, Delegators,
Workers, environment/inventory, Ollama client, prompts) - data/ (map, catalogue, config) - utils/ (plots + experiments)
See CHANGES.md for what changed compared with the first version.
