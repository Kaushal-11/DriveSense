"""Does retrieval bring back the right memory for a request?

For each request we know which memory key it needs ("I'm cold" -> hvac.temperature or seat.heating).
For every driver who has an active memory with that key, retrieve the top 3 and check it's there.

    python -m eval.retrieval_eval --dsn postgresql://drivesense:drivesense@localhost:5433/drivesense
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from statistics import median

from memory.retrieve import retrieve
from memory.store import open_store

# (request, language, keys that count as a hit, time of day, purpose)
REQUESTS = [
    ("I'm cold", "en", {"hvac.temperature", "seat.heating"}, 7, "commute"),
    ("It's freezing in here", "en", {"hvac.temperature", "seat.heating"}, 8, "commute"),
    ("Make it a bit warmer", "en", {"hvac.temperature"}, 17, "commute"),
    ("I'm sweating", "en", {"hvac.temperature"}, 17, "leisure"),
    ("Set the climate the way I like it", "en", {"hvac.temperature"}, 12, "leisure"),
    ("Warm up my seat", "en", {"seat.heating"}, 7, "commute"),
    ("Play something", "en", {"media.content"}, 8, "commute"),
    ("I want to listen to something on the way to work", "en", {"media.content"}, 7, "commute"),
    ("Put on my usual stuff", "en", {"media.content"}, 17, "commute"),
    ("Turn it down a bit", "en", {"media.volume"}, 17, "leisure"),
    ("That's too loud", "en", {"media.volume"}, 12, "leisure"),
    ("Change the interior lights", "en", {"ambient.color"}, 18, "leisure"),
    ("Set the mood lighting", "en", {"ambient.color"}, 20, "leisure"),
    ("Adjust my seat", "en", {"seat.position"}, 7, "commute"),
    ("Set up the car for me", "en", {"seat.position", "hvac.temperature"}, 7, "commute"),
    ("I want to drive more economically", "en", {"drive.mode"}, 12, "leisure"),
    ("Let's have some fun on this road", "en", {"drive.mode"}, 15, "leisure"),
    ("How far should I charge?", "en", {"charging.limit"}, 12, "leisure"),
    ("Find a charger and set it up", "en", {"charging.limit"}, 17, "commute"),
    ("The dog is coming along today", "en", {"has_dog"}, 10, "leisure"),
    ("Mir ist kalt", "de", {"hvac.temperature", "seat.heating"}, 7, "commute"),
    ("Mach es wärmer", "de", {"hvac.temperature"}, 17, "commute"),
    ("Es ist zu heiß", "de", {"hvac.temperature"}, 17, "leisure"),
    ("Sitzheizung an", "de", {"seat.heating"}, 7, "commute"),
    ("Spiel was", "de", {"media.content"}, 8, "commute"),
    ("Mach leiser", "de", {"media.volume"}, 17, "leisure"),
    ("Ändere die Innenbeleuchtung", "de", {"ambient.color"}, 19, "leisure"),
    ("Stell meinen Sitz ein", "de", {"seat.position"}, 7, "commute"),
    ("Ich will sparsam fahren", "de", {"drive.mode"}, 12, "leisure"),
    ("Wie weit soll ich laden?", "de", {"charging.limit"}, 12, "leisure"),
    ("Der Hund fährt heute mit", "de", {"has_dog"}, 10, "leisure"),
    ("Mach das Auto für mich fertig", "de", {"seat.position", "hvac.temperature"}, 7, "commute"),
]


def run(store, users: list[str], k: int = 3) -> dict:
    by_lang = {"en": [0, 0], "de": [0, 0]}
    misses, times = [], []
    for text, lang, keys, hour, purpose in REQUESTS:
        now = datetime(2026, 12, 2, hour, 0)
        for u in users:
            active = {m.key for m in store.memories(u)}
            if not keys & active:
                continue            # this driver has nothing to retrieve for this request
            t0 = time.perf_counter()
            hits = retrieve(store, u, text, now=now, purpose=purpose, k=k)
            times.append((time.perf_counter() - t0) * 1000)
            got = [m.key for m, _ in hits[:k]]
            by_lang[lang][1] += 1
            if keys & set(got):
                by_lang[lang][0] += 1
            else:
                misses.append(f"{u} '{text}' -> {got}")
    total = [sum(v[0] for v in by_lang.values()), sum(v[1] for v in by_lang.values())]
    pct = lambda v: round(100 * v[0] / v[1], 1) if v[1] else None
    return {"k": k, "hit_rate": pct(total), "n": total[1], "english": pct(by_lang["en"]), "german": pct(by_lang["de"]),
            "median_ms": round(median(times), 1), "misses": misses[:20], "n_misses": len(misses)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/memory/retrieval.json"))
    args = ap.parse_args()
    store = open_store(args.dsn)
    users = [r[0] for r in store.conn.execute("SELECT id FROM drivers ORDER BY id").fetchall()]
    retrieve(store, users[0], "warm-up")          # load the embedding model before timing
    res = run(store, users)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "misses"}, indent=2))
    print("\n".join(res["misses"]))


if __name__ == "__main__":
    main()
