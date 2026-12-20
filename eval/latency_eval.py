"""End-to-end latency of a personalised request against running services (Docker, kind or AWS).

Default mode, no LLM needed: for each request from the personalisation test set
  1. ask the memory agent over A2A (skill "recall") what this driver usually wants
  2. write the matching setting to the car through the MCP server (set_signal, with the VSS check)
That is everything the vehicle agent does except the LLM call. The LLM time on a T4 is measured
separately (results/agents_results.md), because there is no GPU in the AWS setup.

With --vehicle-agent the whole command goes to the vehicle agent instead (needs its LLM server).

    python -m eval.latency_eval --memory-agent http://localhost:8101 --mcp http://localhost:8103/mcp --name docker-local
    python -m eval.latency_eval --memory-agent http://<ec2>:8101 --mcp http://<ec2>:8103/mcp --name aws-from-laptop
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from mcp import Client

from agents.a2a_util import AgentLink
from eval.personalization_eval import build_cases

ROOT = Path(__file__).resolve().parents[1]


def _json(result) -> dict:
    return json.loads(result.content[0].text) if result.content else {}


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return round(values[min(len(values) - 1, int(p * len(values)))], 1)


async def run_path(cases: list[dict], memory_url: str, mcp_url: str, warmup: int) -> list[dict]:
    link = AgentLink(memory_url)
    rows = []
    async with Client(mcp_url) as mcp:
        for i, c in enumerate(cases[:warmup] + cases):
            t0 = time.perf_counter()
            ctx = await link.ask({"skill": "recall", "user_id": c["user"], "request": c["command"],
                                  "time": c["time"]})
            t1 = time.perf_counter()
            setting = next((s for s in ctx.get("usual_settings", []) if s["key"] == c["key"]), None)
            status = "no memory"
            if setting:
                status = _json(await mcp.call_tool("set_signal", {"path": setting["signal"],
                                                                  "value": setting["value"]}))["status"]
            t2 = time.perf_counter()
            if i >= warmup:
                rows.append({"user": c["user"], "case": c["case"], "status": status,
                             "recall_ms": round((t1 - t0) * 1000, 1), "total_ms": round((t2 - t0) * 1000, 1)})
    await link.close()
    return rows


async def run_vehicle(cases: list[dict], vehicle_url: str, warmup: int) -> list[dict]:
    link = AgentLink(vehicle_url, timeout=120)
    rows = []
    for i, c in enumerate(cases[:warmup] + cases):
        t0 = time.perf_counter()
        res = await link.ask({"skill": "command", "user_id": c["user"], "command": c["command"], "time": c["time"]})
        t1 = time.perf_counter()
        if i >= warmup:
            rows.append({"user": c["user"], "case": c["case"], "error": res.get("error"),
                         "agent_latency": res.get("latency_ms"), "total_ms": round((t1 - t0) * 1000, 1)})
    await link.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-agent", default="http://localhost:8101")
    ap.add_argument("--mcp", default="http://localhost:8103/mcp")
    ap.add_argument("--vehicle-agent", help="measure full commands through the vehicle agent (needs an LLM)")
    ap.add_argument("--name", required=True, help="where it ran, e.g. docker-local, kind, aws-from-laptop")
    ap.add_argument("--truth", default=str(ROOT / "sim" / "ground_truth.json"))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "latency"))
    args = ap.parse_args()

    cases, _ = build_cases(json.loads(Path(args.truth).read_text(encoding="utf-8")))
    if args.vehicle_agent:
        rows, mode = asyncio.run(run_vehicle(cases, args.vehicle_agent, args.warmup)), "vehicle agent (with LLM)"
    else:
        rows, mode = asyncio.run(run_path(cases, args.memory_agent, args.mcp, args.warmup)), "recall + MCP write"
    total = [r["total_ms"] for r in rows]
    res = {"name": args.name, "mode": mode, "n": len(rows), "median_ms": round(statistics.median(total), 1),
           "p90_ms": pct(total, 0.9), "max_ms": round(max(total), 1)}
    if "recall_ms" in rows[0]:
        res["median_recall_ms"] = round(statistics.median(r["recall_ms"] for r in rows), 1)
        res["statuses"] = {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({**res, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
