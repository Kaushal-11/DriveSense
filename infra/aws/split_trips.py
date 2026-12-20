"""Split the simulated trips into one file per driver and day, the way a car would upload them.

    python infra/aws/split_trips.py                    # -> sim/data/upload/trips/<driver>/<date>.jsonl
    aws s3 sync sim/data/upload s3://<bucket>/          # every new file triggers the ingest Lambda
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=Path, default=ROOT / "sim" / "data" / "trips.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "sim" / "data" / "upload")
    ap.add_argument("--drivers", type=int, default=None, help="only the first N drivers, for a quick test")
    args = ap.parse_args()

    files: dict[Path, list[str]] = defaultdict(list)
    drivers: set[str] = set()
    for line in args.trips.open(encoding="utf-8"):
        trip = json.loads(line)
        if args.drivers and trip["user"] not in drivers and len(drivers) >= args.drivers:
            continue
        drivers.add(trip["user"])
        files[args.out / "trips" / trip["user"] / f"{trip['start'][:10]}.jsonl"].append(line.rstrip("\n"))
    for path, lines in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(files)} files for {len(drivers)} drivers in {args.out}")


if __name__ == "__main__":
    main()
