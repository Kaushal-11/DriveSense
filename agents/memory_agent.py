"""A2A memory agent: answers "what do we know about this driver?" for other agents.

Skills (see agents/cards/memory_agent.json):
  recall    memories relevant to a request + settings the driver usually wants right now
  remember  store a preference the driver stated, with the sentence as evidence
  forget    delete one memory, or everything about a driver

The memories come from memory/service.py: Postgres if DRIVESENSE_DSN is set, otherwise the
in-memory store loaded from results/memory/hybrid/.

    python -m agents.memory_agent --port 8101
    curl http://localhost:8101/.well-known/agent-card.json
"""
from __future__ import annotations

import argparse
import asyncio

from memory import service
from memory.retrieve import prompt_block
from memory.schema import Memory

from .a2a_util import JsonExecutor, build_app, load_card

DEFAULT_URL = "http://localhost:8101"


def _as_pairs(hits: list[dict]) -> list[tuple[Memory, float]]:
    keep = {"user", "type", "key", "value", "context", "confidence", "source_events", "n_support",
            "first_seen", "last_seen", "status", "id"}
    return [(Memory(**{k: v for k, v in h.items() if k in keep}), h["score"]) for h in hits]


def recall(user_id: str, request: str, time: str | None = None, purpose: str | None = None,
           k: int = 5) -> dict:
    hits = service.recall(user_id, request, time, purpose, k)
    recs = [r for r in service.recommend(user_id, time, purpose) if r["applicable"]]
    return {
        "user_id": user_id,
        "memories": [{"id": h["id"], "key": h["key"], "value": h["value"], "context": h["context"],
                      "text": h["text"], "confidence": h["confidence"], "score": h["score"],
                      "sources": len(h["source_events"])} for h in hits],
        "usual_settings": [{"signal": r["signal"], "value": r["value"], "key": r["key"],
                            "confidence": r["confidence"]} for r in recs],
        # ready to paste into an LLM system prompt
        "prompt": prompt_block(_as_pairs(hits)),
    }


def remember(user_id: str, key: str, value, evidence: str, context: str | None = None) -> dict:
    try:
        m = service.write_memory(user_id, key, value, context, evidence)
    except ValueError as e:
        return {"stored": False, "reason": str(e)}
    return {"stored": True, "id": m.id, "text": m.text}


def forget(user_id: str, memory_id: int | None = None) -> dict:
    store = service.get_store()
    if memory_id is None:
        store.delete_user(user_id)
        return {"deleted": "driver", "user_id": user_id}
    owned = {m.id for m in store.memories(user_id, status=None)}
    if int(memory_id) not in owned:   # one driver must not be able to delete another driver's memories
        return {"deleted": False, "reason": f"memory {memory_id} does not belong to {user_id}"}
    return {"deleted": store.forget(int(memory_id)), "memory_id": int(memory_id)}


class MemoryExecutor(JsonExecutor):
    async def handle(self, req: dict) -> dict:
        skill = req.get("skill", "recall")
        if "user_id" not in req:
            return {"error": "user_id is required"}
        # the store calls are blocking (Postgres, embedding model), keep them off the event loop
        if skill == "recall":
            return await asyncio.to_thread(recall, req["user_id"], req.get("request") or req.get("text", ""),
                                           req.get("time"), req.get("purpose"), int(req.get("k", 5)))
        if skill == "remember":
            missing = [f for f in ("key", "value", "evidence") if f not in req]
            if missing:
                return {"error": f"missing fields: {missing}"}
            return await asyncio.to_thread(remember, req["user_id"], req["key"], req["value"],
                                           req["evidence"], req.get("context"))
        if skill == "forget":
            return await asyncio.to_thread(forget, req["user_id"], req.get("memory_id"))
        return {"error": f"unknown skill {skill!r}, use recall, remember or forget"}


def create_app(url: str = DEFAULT_URL):
    return build_app(load_card("memory_agent", url), MemoryExecutor(), "DriveSense memory agent")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--public-url", help="URL written into the agent card (default http://localhost:PORT)")
    args = ap.parse_args()
    url = args.public_url or f"http://localhost:{args.port}"
    service.get_store()   # load the store (and the embedding model) before the first request
    uvicorn.run(create_app(url), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
