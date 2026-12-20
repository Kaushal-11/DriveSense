"""Does asking the memory agent first make the vehicle agent do what this driver actually wants?

For each simulated driver, a few personal requests in their own language ("set the temperature the
way I like it", "Mir ist kalt", "my usual seat", ...). Before each request the car is set to a value
far from the driver's real preference, then the request goes through the vehicle agent, and the
final car state is compared with the hidden ground truth (sim/ground_truth.json), within the key's
tolerance (0.5 °C, 10 mm, 10 %, 5 %, exact colour).

Two runs on the same cases:
  memory   vehicle agent asks the memory agent over A2A first (the real setup)
  none     same LLM and prompt, no memory agent (what a generic assistant would do)

Everything runs in one process: the memory agent is reached through A2A over an in-process HTTP
transport, the vehicle through the in-process MCP server. Latency includes all of it except network.

    python -m eval.personalization_eval --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
    python -m eval.personalization_eval --backend fake      # wiring check only, numbers mean nothing
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import statistics
from pathlib import Path

from agents.a2a_util import AgentLink
from agents.fake_llm import fake_backend
from agents.memory_agent import create_app as memory_app
from agents.vehicle_agent import PersonalVehicleAgent
from memory import service
from memory.schema import KEYS
from vehicle.agent import make_backend
from vehicle.mock_vehicle import MockVehicle

ROOT = Path(__file__).resolve().parents[1]
NOON = "2026-12-01T12:30:00"      # a Tuesday; neutral time of day
MORNING = "2026-12-01T07:30:00"
SPEED = "Vehicle.Speed"

# case id -> (memory key, English, German)
CASES = {
    "temp_like": ("hvac.temperature", "Set the temperature the way I like it",
                  "Stell die Temperatur so ein, wie ich es mag"),
    "cold": ("hvac.temperature", "I'm cold", "Mir ist kalt"),
    "hot": ("hvac.temperature", "I'm too warm", "Mir ist zu warm"),
    "seat": ("seat.position", "Move my seat to my usual position",
             "Fahr meinen Sitz in meine gewohnte Position"),
    "seat_heat_morning": ("seat.heating", "Warm up my seat like every morning",
                          "Heiz mir den Sitz wie jeden Morgen"),
    "ambient": ("ambient.color", "Set the ambient light to my colour", "Stell das Ambientelicht auf meine Farbe"),
    "volume": ("media.volume", "Volume to my usual level please", "Lautstärke bitte auf mein übliches Niveau"),
}


def truth_of(driver: dict) -> dict:
    return {(m["key"], m["context"]): m["value"] for m in driver["memories"]}


def build_cases(gt: dict) -> tuple[list[dict], list[dict]]:
    """Returns (cases, skipped). Each case has the setup state and the expected value."""
    cases, skipped = [], []
    for d in gt["drivers"]:
        t = truth_of(d)
        lang = t.get(("language", None), "en")
        for cid, (key, en, de) in CASES.items():
            ctx = "morning" if cid == "seat_heat_morning" else None
            if (key, ctx) not in t:
                continue    # e.g. no morning seat heating habit
            want = t[(key, ctx)]
            path = KEYS[key].path
            setup, when = {}, NOON
            if key == "hvac.temperature":
                base = round(float(want))
                setup[path] = {"temp_like": 17 if want >= 21 else 26, "cold": max(16, base - 3),
                               "hot": min(30, base + 3)}[cid]
            elif key == "seat.position":
                if want > 300:   # known simulator bug: preference above the VSS maximum
                    skipped.append({"user": d["id"], "case": cid, "why": f"truth {want} mm > VSS max 300"})
                    continue
                setup[path] = 0 if want > 150 else 300
                setup[SPEED] = 0            # seats only move when the car stands
            elif key == "seat.heating":
                setup[path] = 0
                when = MORNING
            elif key == "ambient.color":
                setup[path] = "#FFFFFF"
            elif key == "media.volume":
                setup[path] = 10 if want > 50 else 90
            cases.append({"user": d["id"], "case": cid, "lang": lang, "key": key, "path": path,
                          "command": de if lang == "de" else en, "time": when, "setup": setup, "want": want})
    return cases, skipped


def close_enough(key: str, got, want) -> bool:
    if got is None:
        return False
    if key == "ambient.color":
        return str(got).upper() == str(want).upper()
    return abs(float(got) - float(want)) <= KEYS[key].tolerance


def memory_had_it(res: dict, key: str, want) -> bool:
    return any(m["key"] == key and close_enough(key, m["value"], want) for m in res["memories_used"])


async def run_condition(cases: list[dict], backend, use_memory: bool) -> list[dict]:
    memory = AgentLink("http://memory-agent", app=memory_app("http://memory-agent")) if use_memory else None
    out = []
    async with PersonalVehicleAgent(backend, memory, "inproc") as agent:
        for c in cases:
            vehicle = MockVehicle()
            vehicle.state.update(c["setup"])
            service.set_vehicle(vehicle)       # the in-process MCP server reads this one
            res = await agent.handle(c["user"], c["command"], c["time"])
            got = vehicle.state[c["path"]]
            out.append({**{k: c[k] for k in ("user", "case", "lang", "key", "command", "want")},
                        "before": c["setup"][c["path"]], "got": got, "ok": close_enough(c["key"], got, c["want"]),
                        "memory_had_it": memory_had_it(res, c["key"], c["want"]) if use_memory else None,
                        "calls": res["calls"], "reply": res["reply"], "latency_ms": res["latency_ms"],
                        "usage": res["usage"], "memory_error": res["memory_error"]})
    if memory:
        await memory.close()
    return out


def summarize(rows: list[dict]) -> dict:
    def acc(rs):
        return round(100 * sum(r["ok"] for r in rs) / len(rs), 1) if rs else None

    by = lambda field: {v: {"n": len(rs), "accuracy": acc(rs)}
                        for v in sorted({r[field] for r in rows})
                        for rs in [[r for r in rows if r[field] == v]]}
    lat = [r["latency_ms"]["total"] for r in rows]
    s = {"n": len(rows), "accuracy": acc(rows), "by_case": by("case"), "by_lang": by("lang"),
         "median_ms": round(statistics.median(lat), 1),
         "median_llm_ms": round(statistics.median(r["latency_ms"]["llm"] for r in rows), 1),
         "median_memory_ms": round(statistics.median(r["latency_ms"]["memory"] for r in rows), 1)}
    usage = [r["usage"] for r in rows if r.get("usage")]
    if usage:
        med = lambda f: statistics.median(u[f] or 0 for u in usage)
        s["median_prompt_tokens"] = med("prompt_tokens")
        s["median_cached_tokens"] = med("cached_tokens")
        s["median_completion_tokens"] = med("completion_tokens")
        s["finish_reasons"] = dict(collections.Counter(u["finish_reason"] for u in usage))
    if rows and rows[0]["memory_had_it"] is not None:
        had = [r for r in rows if r["memory_had_it"]]
        s["memory_had_right_value"] = round(100 * len(had) / len(rows), 1)
        s["accuracy_when_memory_right"] = acc(had)
    return s


def report(res: dict) -> str:
    m, n = res["memory"], res["none"]
    lines = [f"Backend: {res['backend']}, {m['n']} requests from {res['drivers']} drivers "
             f"({len(res['skipped'])} seat cases skipped, truth above the VSS max).", "",
             "| Case | n | with memory agent | without |", "|---|---|---|---|"]
    for cid in m["by_case"]:
        lines.append(f"| {cid} | {m['by_case'][cid]['n']} | {m['by_case'][cid]['accuracy']}% | "
                     f"{n['by_case'][cid]['accuracy']}% |")
    lines.append(f"| all | {m['n']} | {m['accuracy']}% | {n['accuracy']}% |")
    lines += ["", f"Memory agent returned the right value for {m['memory_had_right_value']}% of requests; "
              f"when it did, the agent got {m['accuracy_when_memory_right']}% right.",
              f"Median latency with memory {m['median_ms']} ms (memory agent {m['median_memory_ms']} ms, "
              f"LLM {m['median_llm_ms']} ms), without {n['median_ms']} ms."]
    if "median_completion_tokens" in m:
        lines.append(f"LLM tokens per request (median, with memory): prompt {m['median_prompt_tokens']}, of which "
                     f"cached {m['median_cached_tokens']}, generated {m['median_completion_tokens']}; "
                     f"finish reasons {m['finish_reasons']}.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openai", "hf", "fake"], default="openai")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="per LLM call; a few tool calls and a short reply fit easily")
    ap.add_argument("--truth", default=str(ROOT / "sim" / "ground_truth.json"))
    ap.add_argument("--limit", type=int, help="only the first N cases (quick check)")
    ap.add_argument("--out", default=str(ROOT / "results" / "agents"))
    args = ap.parse_args()

    if args.backend == "fake":
        backend, tag = fake_backend, "fake"
    else:
        backend, tag = make_backend(args), args.model
    gt = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    cases, skipped = build_cases(gt)
    if args.limit:
        cases = cases[:args.limit]
    service.get_store()     # load memories + embedding model before timing anything

    rows = {"memory": asyncio.run(run_condition(cases, backend, True)),
            "none": asyncio.run(run_condition(cases, backend, False))}
    res = {"backend": tag, "max_tokens": args.max_tokens, "drivers": len({c["user"] for c in cases}), "skipped": skipped,
           "memory": summarize(rows["memory"]), "none": summarize(rows["none"])}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "fake" if tag == "fake" else "llm"
    (out / f"personalization_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / f"personalization_{name}_rows.jsonl").open("w", encoding="utf-8") as f:
        for cond, rs in rows.items():
            for r in rs:
                f.write(json.dumps({"condition": cond, **r}, ensure_ascii=False) + "\n")
    print(report(res))


if __name__ == "__main__":
    main()
