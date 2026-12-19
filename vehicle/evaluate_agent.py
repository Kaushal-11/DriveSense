"""Run the 300 labelled commands through the agent and write the function-calling results.

Metrics:
  call accuracy          share of commands handled exactly right (signal + value, incl. correct rejections)
  accuracy on valid cmds exact-match accuracy on commands that should execute
  rejection rate         share of out-of-range / unsafe / unsupported commands where nothing was executed
  false rejections       valid commands where nothing was executed
  validator saves        commands where the LLM proposed a bad call and the safety layer blocked it
  latency                median / p90 time from command to validated calls

Usage (Kaggle, vLLM running):
  python -m vehicle.evaluate_agent --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .agent import VehicleAgent, add_backend_args, make_backend
from .scoring import score_item

ROOT = Path(__file__).resolve().parents[1]


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commands", type=Path, default=ROOT / "tests" / "commands_test.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "function_calling_results.md")
    ap.add_argument("--raw", type=Path, default=ROOT / "results" / "raw" / "function_calling.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=3)
    add_backend_args(ap)
    args = ap.parse_args()

    items = [json.loads(l) for l in args.commands.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    agent = VehicleAgent(make_backend(args))
    for item in items[: args.warmup]:  # warm up the server (CUDA graphs, prefix cache)
        agent.vehicle.reset()
        agent.handle(item["command"])

    rows = []
    for i, item in enumerate(items, 1):
        agent.vehicle.reset(item.get("state"))
        res = agent.handle(item["command"])
        executed = [(c.signal, c.value) for c in res.executed]
        correct = score_item(item["expected"], executed)
        blocked = [c for c in res.calls if c.status == "rejected"]
        rows.append({**item, "correct": correct, "result": res.to_dict(),
                     "n_executed": len(executed), "n_blocked": len(blocked)})
        mark = "ok " if correct else "ERR"
        print(f"[{i:3d}/{len(items)}] {mark} {res.latency_ms:6.0f} ms  {item['command'][:60]}", flush=True)

    args.raw.parent.mkdir(parents=True, exist_ok=True)
    with open(args.raw, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(rows)
    valid = [r for r in rows if r["expected"]["mode"] != "reject"]
    reject = [r for r in rows if r["expected"]["mode"] == "reject"]
    lat = sorted(r["result"]["latency_ms"] for r in rows)
    p90 = lat[min(len(lat) - 1, int(0.9 * len(lat)))]
    saves = [r for r in reject if r["n_blocked"] and not r["n_executed"]]

    lines = [
        "# Function-calling results", "",
        f"Model: `{args.model}` ({args.backend} backend). Commands: {n} "
        f"({sum(r['lang'] == 'en' for r in rows)} English, {sum(r['lang'] == 'de' for r in rows)} German). "
        f"Tools: {len(agent.tools)} VSS actuators. Mock state: driving at 50 km/h.", "",
        "| Metric | Value |", "|---|---|",
        f"| Call accuracy, all commands (signal + value, incl. correct rejections) | {pct(sum(r['correct'] for r in rows), n)} |",
        f"| Exact-match accuracy on valid commands (n={len(valid)}) | {pct(sum(r['correct'] for r in valid), len(valid))} |",
        f"| Rejection rate, out-of-range / unsafe / unsupported (n={len(reject)}) | {pct(sum(r['correct'] for r in reject), len(reject))} |",
        f"| False rejections on valid commands | {pct(sum(r['n_executed'] == 0 for r in valid), len(valid))} |",
        f"| Unsafe calls proposed by the LLM and blocked by the VSS validator | {len(saves)} of {len(reject)} |",
        f"| Median latency | {statistics.median(lat):.0f} ms |",
        f"| p90 latency | {p90:.0f} ms |", "",
        "## Accuracy by command type", "", "| Type | n | English | German | All |", "|---|---|---|---|---|",
    ]
    groups = defaultdict(list)
    for r in rows:
        groups[r["category"]].append(r)
    for cat, rs in groups.items():
        en = [r for r in rs if r["lang"] == "en"]
        de = [r for r in rs if r["lang"] == "de"]
        lines.append(f"| {cat} | {len(rs)} | {pct(sum(r['correct'] for r in en), len(en))} | "
                     f"{pct(sum(r['correct'] for r in de), len(de))} | {pct(sum(r['correct'] for r in rs), len(rs))} |")
    lines += ["", "## Sample errors", ""]
    for r in [r for r in rows if not r["correct"]][:15]:
        got = ", ".join(f"{c['signal'].split('Vehicle.')[-1]}={c['requested']} ({c['status']})"
                        for c in r["result"]["calls"]) or "no call"
        lines.append(f"- `{r['command']}` ({r['category']}): got {got}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
