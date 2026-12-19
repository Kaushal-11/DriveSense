"""Pick the memories that matter for a request and turn them into a prompt block.

Two parts, used together:
- SQL filters for the hard constraints: this user, active memories, a context that fits now
  (a "morning" habit isn't shown in the evening)
- vector search to rank what's left by how related it is to the request (85%), plus a bit of
  confidence (15%) so a shaky memory loses a tie

Facts like the language are always included since they matter for every reply.
"""
from __future__ import annotations

from datetime import datetime

from .schema import Memory


def contexts_for(now: datetime, purpose: str | None = None) -> list[str]:
    ctx = ["morning" if now.hour < 11 else ("evening" if now.hour >= 16 else "midday")]
    if purpose:
        ctx.append(purpose)
    return ctx


def retrieve(store, user: str, request: str, now: datetime | None = None, purpose: str | None = None,
             k: int = 5) -> list[tuple[Memory, float]]:
    now = now or datetime.now()
    hits = store.search(user, request, contexts=contexts_for(now, purpose), k=k + 1)
    hits = [h for h in hits if h[0].key != "language"][:k]       # language gets added below anyway
    facts = [(m, 1.0) for m in store.memories(user, type="fact") if m.key == "language"]
    seen = {m.id for m, _ in hits}
    return hits + [f for f in facts if f[0].id not in seen]


def prompt_block(memories: list[tuple[Memory, float]]) -> str:
    if not memories:
        return "Nothing known about this driver yet."
    lines = [f"- {m.text} (confidence {m.confidence:.2f}, seen on {m.n_support} trips)" for m, _ in memories]
    return "What you know about this driver (from past trips):\n" + "\n".join(lines)
