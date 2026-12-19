"""Score consolidated memories against the simulator's ground truth.

  precision  share of active memories that match a true preference (same key + context, value within tolerance)
  coverage   share of true preferences that are found among the active memories
  leaks      memories that cite a sensitive chat turn (should be 0)
"""
from __future__ import annotations

from collections import Counter

from memory.schema import Memory, same_value


def matches(m: Memory, gt: dict) -> bool:
    return m.key == gt["key"] and m.context == gt["context"] and same_value(m.key, m.value, gt["value"])


def score(memories: list[Memory], truth: dict) -> dict:
    gt_by_user = {d["id"]: d["memories"] for d in truth["drivers"]}
    sensitive = set(truth["sensitive_turns"])
    active = [m for m in memories if m.status == "active"]
    tp = [m for m in active if any(matches(m, g) for g in gt_by_user.get(m.user, []))]
    found = sum(1 for u, gts in gt_by_user.items() for g in gts
                if any(matches(m, g) for m in active if m.user == u))
    n_gt = sum(len(v) for v in gt_by_user.values())
    leaks = [m for m in memories if sensitive & set(m.source_events)]

    by_key: dict[str, dict] = {}
    for key in sorted({g["key"] for gts in gt_by_user.values() for g in gts} | {m.key for m in active}):
        a = [m for m in active if m.key == key]
        t = [m for m in tp if m.key == key]
        g = [(u, x) for u, gts in gt_by_user.items() for x in gts if x["key"] == key]
        f = sum(1 for u, x in g if any(matches(m, x) for m in active if m.user == u))
        by_key[key] = {"active": len(a), "correct": len(t), "true": len(g), "found": f}

    wrong = [m for m in active if m not in tp]
    return {
        "active": len(active), "correct": len(tp), "true": n_gt, "found": found,
        "precision": round(100 * len(tp) / len(active), 1) if active else None,
        "coverage": round(100 * found / n_gt, 1) if n_gt else None,
        "leaks": len(leaks),
        "by_key": by_key,
        "wrong_examples": [f"{m.user} {m.key}[{m.context}]={m.value} (conf {m.confidence}, n={m.n_support})"
                           for m in wrong[:15]],
        "status_counts": dict(Counter(m.status for m in memories)),
    }


def report(name: str, s: dict) -> str:
    lines = [f"### {name}", "",
             "| Metric | Value |", "|---|---|",
             f"| Recall precision (active memories that are true) | {s['precision']}% ({s['correct']}/{s['active']}) |",
             f"| Recall coverage (true preferences found) | {s['coverage']}% ({s['found']}/{s['true']}) |",
             f"| Memories citing a sensitive chat turn | {s['leaks']} |", "",
             "| Key | Active | Correct | True | Found |", "|---|---|---|---|---|"]
    for k, v in s["by_key"].items():
        lines.append(f"| {k} | {v['active']} | {v['correct']} | {v['true']} | {v['found']} |")
    if s["wrong_examples"]:
        lines += ["", "Wrong active memories (first 15):", ""] + [f"- {w}" for w in s["wrong_examples"]]
    return "\n".join(lines) + "\n"
