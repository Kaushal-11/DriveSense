"""DriveSense API.

  POST /ask      multipart: image (a camera frame or 3x2 grid) + question -> VLM answer   (needs a GPU)
  POST /command  JSON {"text": "Mir ist kalt"} -> validated VSS calls + new state
  GET  /state    current mock vehicle state
  POST /reset    restore the default state
  /graphql       memory API (memories, signalsHistory, recommend, recall, writeMemory, forgetMemory, deleteDriver)

Environment:
  LLM_BASE_URL, LLM_MODEL       OpenAI-compatible server for /command (vLLM or Ollama)
  VLM_ADAPTER                   path or HF repo id of the LoRA adapter for /ask (optional)
  VLM_ENABLED=0                 skip loading the VLM (e.g. on a laptop without GPU)
  DRIVESENSE_DSN                Postgres for the memory API (without it: in-memory, from results/memory/)

Run:  uvicorn app.api:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import io
import os
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from api.graphql_schema import graphql_router
from vehicle.agent import OpenAIBackend, VehicleAgent

app = FastAPI(title="DriveSense", version="0.2.0")
app.include_router(graphql_router, prefix="/graphql")
_agent = VehicleAgent(OpenAIBackend(
    os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
    os.environ.get("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507"),
    os.environ.get("LLM_API_KEY", "EMPTY"),
))


@lru_cache(maxsize=1)
def get_vlm():
    from vlm.infer import DriveVLM

    return DriveVLM(adapter=os.environ.get("VLM_ADAPTER") or None)


class Command(BaseModel):
    text: str


@app.post("/ask")
async def ask(image: UploadFile = File(...), question: str = Form(...)):
    if os.environ.get("VLM_ENABLED", "1") == "0":
        raise HTTPException(503, "VLM disabled on this server (VLM_ENABLED=0)")
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    answer = get_vlm().answer([img], [question])[0]
    return {"question": question, "answer": answer}


@app.post("/command")
def command(cmd: Command):
    before = dict(_agent.vehicle.state)
    res = _agent.handle(cmd.text)
    changed = {k: {"from": before[k], "to": v} for k, v in _agent.vehicle.state.items() if before[k] != v}
    return {**res.to_dict(), "changed": changed}


@app.get("/state")
def state():
    return _agent.vehicle.state


@app.post("/reset")
def reset():
    _agent.vehicle.reset()
    return {"ok": True}
