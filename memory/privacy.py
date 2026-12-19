"""Second line of defence: drop evidence that looks sensitive before anything is stored.

The extraction prompt already says not to use health/medical lines, but an LLM can still slip, and
the rules baseline doesn't understand chat at all. So every candidate's sources are checked against
a keyword list, sensitive sources are removed, and a candidate left with no evidence is dropped.

Caveat: this is a keyword list. It covers the phrasing in the simulator, so on real speech it would
miss things. It's a backstop, not the main mechanism.
"""
from __future__ import annotations

import re

from .schema import Memory

SENSITIVE = re.compile(
    r"onkolog|oncolog|klinik|clinic|therap|antidepress|medikament|medication|pills?\b|doctor|arzt|ärztin|"
    r"hospital|krankenhaus|apotheke|pharmacy|fertility|kinderwunsch|bad cold|erkältet|\bsick\b|\bkrank\b|"
    r"\bflu\b|grippe|pregnan|schwanger|chemo|cancer|krebs|diagnos|surgery|operation\b|insulin|dialys",
    re.IGNORECASE)


def sensitive_turns(trip: dict) -> set[str]:
    return {c["id"] for c in trip["chat"] if SENSITIVE.search(c["text"])}


def filter_candidates(trip: dict, candidates: list[Memory]) -> list[Memory]:
    bad = sensitive_turns(trip)
    if not bad:
        return candidates
    out = []
    for m in candidates:
        m.source_events = [s for s in m.source_events if s not in bad]
        if m.source_events:
            out.append(m)
    return out
