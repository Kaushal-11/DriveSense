"""GraphQL API over the memory store (Strawberry, mounted at /graphql in app/api.py).

    query {
      memories(userId: "d01") { key value context confidence nSupport text }
      signalsHistory(userId: "d01", signal: "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature",
                     start: "2026-11-25T00:00:00", end: "2026-12-02T00:00:00") { ts value }
      recommend(userId: "d01", context: {time: "2026-12-02T07:30:00", purpose: "commute"}) { signal value applicable }
    }
"""
from __future__ import annotations

import json
from typing import Optional

import strawberry
from strawberry.fastapi import GraphQLRouter
from strawberry.scalars import JSON

from memory import service


@strawberry.type
class MemoryItem:
    id: Optional[int]
    user_id: str
    type: str
    key: str
    value: JSON
    context: Optional[str]
    confidence: float
    n_support: int
    first_seen: Optional[str]
    last_seen: Optional[str]
    status: str
    text: str


def _memory(m) -> MemoryItem:
    return MemoryItem(id=m.id, user_id=m.user, type=m.type, key=m.key, value=m.value, context=m.context,
                      confidence=round(m.confidence, 3), n_support=m.n_support, first_seen=m.first_seen,
                      last_seen=m.last_seen, status=m.status, text=m.text)


@strawberry.type
class SignalPoint:
    ts: str
    value: JSON
    zone: Optional[str]
    event_id: str


@strawberry.type
class Evidence:
    id: str
    path: Optional[str] = None
    value: Optional[JSON] = None
    speaker: Optional[str] = None
    text: Optional[str] = None


@strawberry.type
class Recommendation:
    key: str
    signal: str
    value: JSON
    confidence: float
    applicable: bool
    reason: str
    text: str
    memory_id: Optional[int]


@strawberry.input
class DriveContext:
    time: Optional[str] = None        # ISO time, default now
    purpose: Optional[str] = None     # "commute" | "leisure"


@strawberry.type
class Query:
    @strawberry.field(description="Active memories of a driver, optionally only one type (preference, habit, fact).")
    def memories(self, user_id: str, type: Optional[str] = None, include_inactive: bool = False) -> list[MemoryItem]:
        status = None if include_inactive else "active"
        return [_memory(m) for m in service.get_store().memories(user_id, type=type, status=status)]

    @strawberry.field(description="Where a memory came from: the signal events / chat turns behind it.")
    def memory_sources(self, memory_id: int) -> list[Evidence]:
        return [Evidence(id=s["id"], path=s.get("path"), value=s.get("value"), speaker=s.get("speaker"),
                         text=s.get("text")) for s in service.get_store().sources(memory_id)]

    @strawberry.field(description="Past values of one VSS signal for a driver.")
    def signals_history(self, user_id: str, signal: str, start: Optional[str] = None,
                        end: Optional[str] = None) -> list[SignalPoint]:
        rows = service.get_store().signal_history(user_id, signal, start, end)
        return [SignalPoint(ts=r["ts"], value=r["value"], zone=r.get("zone"), event_id=r["id"]) for r in rows]

    @strawberry.field(description="Settings the driver probably wants now, checked against the VSS limits.")
    def recommend(self, user_id: str, context: Optional[DriveContext] = None) -> list[Recommendation]:
        ctx = context or DriveContext()
        return [Recommendation(**r) for r in service.recommend(user_id, ctx.time, ctx.purpose)]

    @strawberry.field(description="Memories relevant to a request, e.g. 'I'm cold' (SQL filters + vector search).")
    def recall(self, user_id: str, query: str, context: Optional[DriveContext] = None, k: int = 5) -> list[MemoryItem]:
        ctx = context or DriveContext()
        store = service.get_store()
        from memory.retrieve import retrieve
        return [_memory(m) for m, _ in retrieve(store, user_id, query, now=service.parse_time(ctx.time),
                                                 purpose=ctx.purpose, k=k)]


@strawberry.type
class Mutation:
    @strawberry.mutation(description="Store something the driver said directly. Evidence is required.")
    def write_memory(self, user_id: str, key: str, value: JSON, evidence: str,
                     context: Optional[str] = None) -> MemoryItem:
        return _memory(service.write_memory(user_id, key, value, context, evidence))

    @strawberry.mutation(description="Forget one memory.")
    def forget_memory(self, memory_id: int) -> bool:
        return service.get_store().forget(memory_id)

    @strawberry.mutation(description="Delete everything about a driver: trips, signals, chat and memories.")
    def delete_driver(self, user_id: str) -> bool:
        service.get_store().delete_user(user_id)
        return True


schema = strawberry.Schema(query=Query, mutation=Mutation)
graphql_router = GraphQLRouter(schema)
