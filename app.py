"""Web API around the existing agents. Uses Ollama if reachable, else the keyword parser."""
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent_framework import OllamaClient, build_system

START = {"pallets": 800, "batteries": 650, "boxes": 1200, "tools": 500, "tyres": 700,
         "paint": 900, "crates": 1000, "bolts": 1500, "cables": 600, "drums": 450}
DELIVERIES = [{"helmets": 900, "gloves": 1100, "filters": 800, "pumps": 400, "valves": 700},
              {"lamps": 600, "fans": 350, "sensors": 950, "motors": 300, "hoses": 750}]
app = FastAPI()


class Mission(BaseModel):
    request: str = Field(min_length=1, max_length=400)
    stage: int = Field(0, ge=0, le=2)  # number of inbound deliveries that have arrived


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/api/mission")
def mission(m: Mission):
    stock = dict(START)
    for delivery in DELIVERIES[:m.stage]:
        stock.update(delivery)
    llm = OllamaClient(retries=0)
    if not llm.is_available():
        llm = None
    c = build_system("data", llm, stock)
    r = c.run(m.request)
    end = r.makespan + 1
    return {"parser": llm.model if llm else "keyword parser",
            "map": c.grid.rows, "items": r.item_cells,
            "robots": r.trajectories,
            "humans": {k: v[:end] for k, v in r.human_trajs.items()},
            "summary": r.summary, "metrics": r.metrics,
            "rejected": r.rejected_items, "delivered": r.delivered}
