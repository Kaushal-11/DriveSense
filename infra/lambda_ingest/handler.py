"""AWS Lambda: a day of trips lands in S3 -> extract memories -> Postgres (RDS).

The car (here: infra/aws/split_trips.py) uploads one file per driver and day:
    s3://<bucket>/trips/<driver>/<date>.jsonl

Each upload triggers this function. It stores the raw trips (signal events, chat turns), then
rebuilds that driver's memories from all of the driver's files in the bucket: rules extractor,
privacy filter, consolidation, embeddings. Rebuilding from the full history keeps it simple and
makes a re-upload harmless. The LLM owner check from the hybrid extractor isn't used here, there is
no GPU in this setup.

Two uploads for the same driver can run at the same time. A Postgres advisory lock per driver makes
the rebuilds take turns, and the file list is read after the lock is taken, so the last rebuild
always sees every file.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from urllib.parse import unquote_plus

from memory.consolidate import consolidate
from memory.extract import extract_rules
from memory.privacy import filter_candidates
from memory.store import PgStore

PREFIX = "trips/"
_store = None
_s3 = None


class S3Trips:
    """The two S3 calls the function needs, so the tests can swap in a dict."""

    def __init__(self, bucket: str):
        global _s3
        if _s3 is None:
            import boto3
            _s3 = boto3.client("s3")
        self.bucket = bucket

    def read(self, key: str) -> list[dict]:
        body = _s3.get_object(Bucket=self.bucket, Key=key)["Body"].read().decode("utf-8")
        return [json.loads(line) for line in body.splitlines() if line.strip()]

    def keys(self, prefix: str) -> list[str]:
        pages = _s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        return [o["Key"] for page in pages for o in page.get("Contents", []) if o["Key"].endswith(".jsonl")]


def get_store():
    global _store
    if _store is None or _store.conn.closed:     # warm Lambdas reuse the connection
        _store = PgStore(os.environ["DRIVESENSE_DSN"], wait_s=20)
    return _store


@contextmanager
def driver_lock(store, user: str):
    conn = getattr(store, "conn", None)          # the in-memory store in the tests has no lock
    if conn is not None:
        conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (user,))
    try:
        yield
    finally:
        if conn is not None:
            conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (user,))


def build_memories(trips: list[dict]):
    candidates = [m for t in trips for m in filter_candidates(t, extract_rules(t))]
    return consolidate(candidates) if candidates else []


def rebuild_driver(store, source, user: str) -> dict:
    with driver_lock(store, user):
        keys = sorted(source.keys(f"{PREFIX}{user}/"))
        trips = [t for k in keys for t in source.read(k)]
        memories = build_memories(trips)
        store.replace_memories(user, memories)
    return {"driver": user, "files": len(keys), "trips": len(trips), "memories": len(memories)}


def process(records: list[dict], store, source_for) -> list[dict]:
    out = []
    for rec in records:
        bucket = rec["s3"]["bucket"]["name"]
        key = unquote_plus(rec["s3"]["object"]["key"])
        source = source_for(bucket)
        t0 = time.perf_counter()
        trips = source.read(key)
        store.add_trips(trips)
        for user in sorted({t["user"] for t in trips}):
            r = rebuild_driver(store, source, user)
            r.update(key=key, ms=round((time.perf_counter() - t0) * 1000))
            out.append(r)
    return out


def handler(event, context):
    out = process(event.get("Records", []), get_store(), S3Trips)
    for r in out:
        print(json.dumps(r))                     # one line per driver in CloudWatch Logs
    return {"processed": out}
