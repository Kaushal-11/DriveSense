"""Merge per-trip candidates into long-term memories.

For each (user, key, context):
- group candidate values (numbers within the key's tolerance count as the same value)
- the value with the most (time-weighted) support wins
- confidence = noisy-OR of the supporting candidates, scaled by how dominant the winning value is,
  so a habit that's contradicted half the time stays low
- two half-lives: which value is current follows recent behaviour (7 days, so a changed preference
  takes over within about a week), while confidence keeps counting older evidence (30 days)
- a memory nobody has confirmed for a while goes stale
- a memory becomes active only with enough supporting trips (min_support per key)
- source events of all supporting candidates are kept, so every memory can be traced back
  (and deleted with its evidence)
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from .schema import KEYS, Memory, same_value

VALUE_HALF_LIFE = 7
EVIDENCE_HALF_LIFE = 30
STALE_AFTER_DAYS = 21
ACTIVE_CONFIDENCE = 0.6
MAX_SOURCES = 50


def _days(a: str, b: str) -> float:
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 86400


def consolidate(candidates: list[Memory], now: str | None = None) -> list[Memory]:
    groups: dict[tuple, list[Memory]] = defaultdict(list)
    for c in candidates:
        groups[(c.user, c.key, c.context)].append(c)
    now = now or max(c.last_seen for c in candidates)
    out = []
    for (user, key, ctx), cands in groups.items():
        # cluster values
        clusters: list[list[Memory]] = []
        for c in sorted(cands, key=lambda c: c.last_seen):
            for cl in clusters:
                if same_value(key, cl[0].value, c.value):
                    cl.append(c)
                    break
            else:
                clusters.append([c])
        recent = lambda c: 0.5 ** (_days(c.last_seen, now) / VALUE_HALF_LIFE)
        weight = lambda c: 0.5 ** (_days(c.last_seen, now) / EVIDENCE_HALF_LIFE)
        scored = [(sum(recent(c) for c in cl), cl) for cl in clusters]
        total = sum(s for s, _ in scored)
        best_w, best = max(scored, key=lambda x: (x[0], len(x[1])))
        value = _representative(key, best)
        miss = 1.0
        for c in best:
            miss *= 1 - c.confidence * weight(c)
        confidence = (1 - miss) * (best_w / total)
        sources = [s for c in best for s in c.source_events]
        m = Memory(user, KEYS[key].type, key, value, ctx, round(confidence, 3), sources[-MAX_SOURCES:],
                   n_support=len(best), first_seen=min(c.first_seen for c in best),
                   last_seen=max(c.last_seen for c in best))
        if _days(m.last_seen, now) > STALE_AFTER_DAYS:
            m.status = "stale"
        elif m.n_support >= KEYS[key].min_support and m.confidence >= ACTIVE_CONFIDENCE:
            m.status = "active"
        out.append(m)
    return out


def _representative(key: str, cluster: list[Memory]):
    """Most common value in the winning cluster (for numbers within tolerance, the median)."""
    vals = [c.value for c in cluster]
    if KEYS[key].kind in ("float", "int"):
        v = sorted(vals)[len(vals) // 2]
        return v
    return max(set(vals), key=vals.count)
