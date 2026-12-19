"""Run the whole memory pipeline on the simulated trips and score it.

    python -m memory.pipeline --extractor rules
    python -m memory.pipeline --extractor llm --model Qwen/Qwen3-4B-Instruct-2507 --base-url http://localhost:8000/v1
    python -m memory.pipeline --extractor hybrid      # rules + LLM owner check, uses the saved LLM candidates
    python -m memory.pipeline --extractor rules --dsn postgresql://drivesense:drivesense@localhost:5432/drivesense

Writes results/memory/<extractor>/ : memory_results.md, metrics.json, memories.jsonl, candidates.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.memory_eval import report, score

from .consolidate import consolidate
from .embed import backend
from .extract import LLMExtractor, extract_rules, load_candidates, owner_gate
from .privacy import filter_candidates
from .store import open_store

ROOT = Path(__file__).resolve().parents[1]


def load_trips(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=Path, default=ROOT / "sim" / "data" / "trips.jsonl")
    ap.add_argument("--truth", type=Path, default=ROOT / "sim" / "ground_truth.json")
    ap.add_argument("--extractor", choices=["rules", "llm", "hybrid"], default="rules")
    ap.add_argument("--llm-candidates", type=Path, default=ROOT / "results" / "memory" / "llm" / "candidates.jsonl",
                    help="for --extractor hybrid: candidates saved by an earlier llm run")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dsn", default=None, help="Postgres DSN; without it an in-memory store is used")
    ap.add_argument("--fake-embeddings", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or ROOT / "results" / "memory" / args.extractor
    out.mkdir(parents=True, exist_ok=True)

    trips = load_trips(args.trips)
    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    extractor = LLMExtractor(args.model, args.base_url) if args.extractor == "llm" else extract_rules

    t0 = time.time()
    done = 0

    def run(trip):
        nonlocal done
        try:
            res = extractor(trip)
        except Exception as e:          # one bad trip shouldn't kill a 1000-trip run
            print("extract failed", trip["trip_id"], e)
            res = []
        done += 1
        if done % 100 == 0:
            print(f"{done}/{len(trips)} trips ({time.time() - t0:.0f}s)", flush=True)
        return res

    workers = 1 if args.extractor == "rules" else args.workers
    with ThreadPoolExecutor(workers) as pool:
        per_trip = list(pool.map(run, trips))
    sensitive = set(truth["sensitive_turns"])
    raw_leaks = sum(1 for ms in per_trip for m in ms if sensitive & set(m.source_events))
    candidates = [m for trip, ms in zip(trips, per_trip) for m in filter_candidates(trip, ms)]
    if args.extractor == "hybrid":
        by_trip = {}
        for m in candidates:
            by_trip.setdefault(m.source_events[0].rsplit("-", 1)[0], []).append(m)
        candidates = owner_gate(by_trip, load_candidates(args.llm_candidates))
    extract_s = time.time() - t0

    memories = consolidate(candidates)
    store = open_store(args.dsn, args.fake_embeddings)
    store.add_trips(trips)
    store.replace_memories(None, memories)

    s = score(memories, truth)
    s.update(extractor=args.extractor, model=args.model if args.extractor == "llm" else None,
             trips=len(trips), candidates=len(candidates), candidates_citing_sensitive_before_filter=raw_leaks, extract_seconds=round(extract_s, 1),
             store="postgres" if args.dsn else "in-memory", embeddings=backend())
    (out / "metrics.json").write_text(json.dumps(s, indent=2))
    with (out / "memories.jsonl").open("w", encoding="utf-8") as fh:
        for m in memories:
            fh.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")
    with (out / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for m in candidates:
            fh.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")
    title = f"{args.extractor} extractor" + (f" ({args.model})" if args.extractor == "llm" else "")
    md = report(title, s) + (f"\n{len(trips)} trips, {len(candidates)} candidates, extraction took {extract_s:.0f} s. "
                             f"Before the privacy filter, {raw_leaks} candidates cited a sensitive chat turn.\n")
    (out / "memory_results.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
