import asyncio, json
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import sim as S, train
sim = None
async def _loop():
    while True:
        await asyncio.to_thread(sim.tick); await asyncio.sleep(.5)
@asynccontextmanager
async def life(app):
    global sim; await asyncio.to_thread(train.ensure_market); sim = await asyncio.to_thread(S.Sim); task = asyncio.create_task(_loop()); yield; task.cancel(); sim.save()
app = FastAPI(title="NEXUS AI", lifespan=life)
class Ctl(BaseModel):
    paused: Optional[bool] = None; speed: Optional[int] = None; scenario: Optional[str] = None; ai: Optional[bool] = None; reset: bool = False
@app.get("/api/state")
def state(): return sim.state()
@app.get("/api/metrics")
def metrics():
    f = train.MD / "metrics.json"; return json.load(open(f)) if f.exists() else {}
@app.get("/api/market")
def market(): return metrics().get("market", {})
@app.post("/api/control")
def control(c: Ctl):
    if c.reset: sim.reset()
    if c.paused is not None: sim.paused = c.paused
    if c.speed in (1, 5, 10, 50): sim.speed = c.speed
    if c.scenario in S.SCN: sim.scn = c.scenario; sim.log("Scenario: " + c.scenario)
    if c.ai is not None: sim.ai = c.ai; sim.log("AI replenishment " + ("ON" if c.ai else "OFF (reactive)"))
    return sim.state()
@app.post("/api/retrain")
async def retrain():
    m = await asyncio.to_thread(train.train_all); sim.load_models(); sim.log("Models retrained and reloaded"); return m
@app.websocket("/ws")
async def ws(w: WebSocket):
    await w.accept()
    try:
        while True: await w.send_text(json.dumps(sim.state())); await asyncio.sleep(.5)
    except (WebSocketDisconnect, RuntimeError): pass
app.mount("/", StaticFiles(directory=str(S.data.ROOT / "static"), html=True))
