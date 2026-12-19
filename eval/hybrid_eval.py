"""Rules vs LLM vs two hybrids, all from saved per-trip candidates (no GPU needed).

  A  rules                     signal lookups + chat keywords
  B  llm                       Qwen3-4B extractor (candidates from the Kaggle run)
  C  rules + LLM owner check   rule candidates only from trips where the LLM proposed anything at all.
                               An empty LLM answer means it thought someone else was driving (or the trip
                               had nothing about the driver), so the rules don't learn from that trip either.
  D  C + chat facts from LLM   like C, but language and has_dog come from the LLM instead of keywords

Same consolidation and privacy filter for all of them.

    python -m eval.hybrid_eval
"""
from __future__ import annotations

import json
from pathlib import Path

from memory.consolidate import consolidate
from memory.extract import extract_rules
from memory.privacy import filter_candidates
from memory.schema import Memory

from .memory_eval import score

ROOT = Path(__file__).resolve().parents[1]
CHAT_KEYS = {"language", "has_dog"}


def trip_of(source_id: str) -> str:
    return source_id.rsplit("-", 1)[0]


def main() -> None:
    trips = [json.loads(l) for l in (ROOT / "sim/data/trips.jsonl").open(encoding="utf-8")]
    truth = json.loads((ROOT / "sim/ground_truth.json").read_text(encoding="utf-8"))
    llm = [Memory(**{k: v for k, v in json.loads(l).items() if k != "text"})
           for l in (ROOT / "results/memory/llm/candidates.jsonl").open(encoding="utf-8")]
    rules_by_trip = {t["trip_id"]: filter_candidates(t, extract_rules(t)) for t in trips}
    rules = [m for ms in rules_by_trip.values() for m in ms]

    accepted = {trip_of(s) for m in llm for s in m.source_events}
    gated = [m for tid, ms in rules_by_trip.items() if tid in accepted for m in ms]
    hybrid = [m for m in gated if m.key not in CHAT_KEYS] + [m for m in llm if m.key in CHAT_KEYS]

    guest = set(truth["guest_trips"])
    skipped = set(rules_by_trip) - accepted
    variants = {"A rules": rules, "B llm": llm, "C rules + LLM owner check": gated, "D C + chat facts from LLM": hybrid}
    out = {"trips_skipped_by_llm": len(skipped), "of_which_guest_trips": len(skipped & guest),
           "guest_trips": len(guest), "variants": {}}
    print(f"LLM proposed nothing for {len(skipped)} trips, {len(skipped & guest)} of them guest trips "
          f"(out of {len(guest)} guest trips)\n")
    print("| Variant | Precision | Coverage | Active | Wrong |")
    print("|---|---|---|---|---|")
    for name, cands in variants.items():
        s = score(consolidate([Memory(**{k: v for k, v in m.__dict__.items()}) for m in cands]), truth)
        out["variants"][name] = s
        print(f"| {name} | {s['precision']}% | {s['coverage']}% | {s['active']} | {s['active'] - s['correct']} |")
    (ROOT / "results/memory/hybrid.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name in ("C rules + LLM owner check", "D C + chat facts from LLM"):
        print(f"\n{name} wrong:", *out["variants"][name]["wrong_examples"], sep="\n  ")


if __name__ == "__main__":
    main()
