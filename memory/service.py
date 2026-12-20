"""Shared state for the GraphQL API and the MCP server: one memory store and one mock vehicle.

DRIVESENSE_DSN set   -> Postgres + pgvector (what `python -m memory.pipeline --dsn ...` filled)
not set              -> in-memory store loaded from results/memory/<variant>/memories.jsonl, plus the
                        simulated trips for signal history if sim/data/trips.jsonl exists
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from vehicle.mock_vehicle import MockVehicle
from vehicle.safety import validate

from .retrieve import contexts_for, retrieve
from .schema import KEYS, Memory, normalize_value
from .privacy import SENSITIVE
from .store import InMemoryStore, PgStore

ROOT = Path(__file__).resolve().parents[1]
_store = None
_vehicle = None


def load_memories(path: Path) -> list[Memory]:
    return [Memory(**{k: v for k, v in json.loads(line).items() if k != "text"})
            for line in path.open(encoding="utf-8")]


def get_store():
    global _store
    if _store is None:
        dsn = os.environ.get("DRIVESENSE_DSN")
        if dsn:
            _store = PgStore(dsn)
        else:
            _store = InMemoryStore()
            variant = os.environ.get("DRIVESENSE_MEMORIES", "hybrid")
            mem_file = ROOT / "results" / "memory" / variant / "memories.jsonl"
            if mem_file.exists():
                _store.replace_memories(None, load_memories(mem_file))
            trips = ROOT / "sim" / "data" / "trips.jsonl"
            if trips.exists():
                _store.add_trips([json.loads(l) for l in trips.open(encoding="utf-8")])
    return _store


def set_store(store) -> None:
    """For tests."""
    global _store
    _store = store


def get_vehicle() -> MockVehicle:
    global _vehicle
    if _vehicle is None:
        _vehicle = MockVehicle()
    return _vehicle


def set_vehicle(vehicle: MockVehicle) -> None:
    global _vehicle
    _vehicle = vehicle


def parse_time(when: str | None) -> datetime:
    return datetime.fromisoformat(when) if when else datetime.now()


@lru_cache(maxsize=None)
def _signals():
    return get_vehicle().signals


def recommend(user: str, when: str | None = None, purpose: str | None = None,
              min_confidence: float = 0.6) -> list[dict]:
    """Settings this driver would probably want right now, each checked by the VSS safety layer.

    Uses only active memories whose context fits (a morning habit isn't suggested in the evening).
    Memories for signals the assistant can't set (drive mode, charge limit) come back as info only.
    The state rules (nothing that moves while driving) are left to the car at write time.
    """
    now = parse_time(when)
    ctx = contexts_for(now, purpose)
    vehicle = get_vehicle()
    out = []
    for m in get_store().memories(user):
        k = KEYS[m.key]
        if not k.path or m.confidence < min_confidence or not (m.context is None or m.context in ctx):
            continue
        sig = vehicle.signals.get(k.path)
        if sig is None:
            out.append({"key": m.key, "signal": k.path, "value": m.value, "confidence": m.confidence,
                        "memory_id": m.id, "applicable": False, "reason": "not a signal the assistant can set",
                        "text": m.text})
            continue
        value = m.value
        if sig.datatype.startswith(("int", "uint")) and isinstance(value, float):
            value = int(value + 0.5)   # memories are kept in 0.5 steps, the HVAC signal takes whole degrees
        # only the static checks (type, range, allowed values) here: whether the car may change it right
        # now (e.g. no seat moves while driving) is decided by the car when the value is written
        check = validate(sig, value, {})
        out.append({"key": m.key, "signal": k.path, "value": check.value if check.ok else m.value,
                    "confidence": m.confidence, "memory_id": m.id, "applicable": check.ok,
                    "reason": check.reason, "text": m.text})
    return sorted(out, key=lambda r: -r["confidence"])


def recall(user: str, query: str, when: str | None = None, purpose: str | None = None, k: int = 5) -> list[dict]:
    hits = retrieve(get_store(), user, query, now=parse_time(when), purpose=purpose, k=k)
    return [{**m.to_dict(), "score": round(s, 3)} for m, s in hits]


def write_memory(user: str, key: str, value, context: str | None, evidence: str) -> Memory:
    """A memory the driver stated directly ("remember that I like 21 degrees").

    Still needs evidence (what was said), and the same privacy rule applies as for extracted memories.
    """
    if key not in KEYS:
        raise ValueError(f"unknown key {key!r}, allowed: {sorted(KEYS)}")
    if context not in KEYS[key].contexts:
        raise ValueError(f"context {context!r} not allowed for {key}, allowed: {KEYS[key].contexts}")
    if not evidence.strip():
        raise ValueError("evidence is required: no memory without a source")
    if SENSITIVE.search(evidence):
        raise ValueError("evidence looks sensitive (health, medication, ...), not stored")
    now = datetime.now().isoformat(timespec="seconds")
    m = Memory(user, KEYS[key].type, key, normalize_value(key, value), context, confidence=0.9,
               source_events=[f"said:{evidence.strip()[:200]}"], n_support=1, first_seen=now, last_seen=now,
               status="active")
    return get_store().write_memory(m)
