"""The S3 ingest Lambda (infra/lambda_ingest/handler.py) without AWS: a dict stands in for the bucket."""
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import pytest

from memory.consolidate import consolidate
from memory.extract import extract_rules
from memory.privacy import filter_candidates
from memory.store import InMemoryStore
from sim.generate_drivers import generate

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ingest_handler", ROOT / "infra" / "lambda_ingest" / "handler.py")
handler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handler)


class DictBucket:
    def __init__(self):
        self.objects: dict[str, str] = {}

    def put(self, key: str, trips: list[dict]) -> dict:
        self.objects[key] = "\n".join(json.dumps(t) for t in trips) + "\n"
        return {"s3": {"bucket": {"name": "test"}, "object": {"key": key.replace(" ", "+")}}}

    def read(self, key: str) -> list[dict]:
        return [json.loads(line) for line in self.objects[key].splitlines() if line]

    def keys(self, prefix: str) -> list[str]:
        return [k for k in self.objects if k.startswith(prefix)]


@pytest.fixture(scope="module")
def sim():
    return generate(seed=7, days=30)


def day_files(trips):
    files = defaultdict(list)
    for t in trips:
        files[f"trips/{t['user']}/{t['start'][:10]}.jsonl"].append(t)
    return files


def upload_all(trips, drivers=None):
    bucket, store = DictBucket(), InMemoryStore(fake_embeddings=True)
    for key, ts in sorted(day_files(trips).items()):
        if drivers and ts[0]["user"] not in drivers:
            continue
        handler.process([bucket.put(key, ts)], store, lambda name: bucket)
    return bucket, store


def test_day_by_day_upload_gives_the_same_memories_as_one_batch_run(sim):
    trips, _ = sim
    drivers = {"d01", "d02", "d03"}
    _, store = upload_all(trips, drivers)
    for user in drivers:
        mine = [t for t in trips if t["user"] == user]
        expected = consolidate([m for t in mine for m in filter_candidates(t, extract_rules(t))])
        got = store.memories(user, status=None)
        assert sorted((m.key, m.context, json.dumps(m.value)) for m in got) == \
               sorted((m.key, m.context, json.dumps(m.value)) for m in expected)
        assert got


def test_no_memory_cites_a_sensitive_chat_turn(sim):
    trips, truth = sim
    _, store = upload_all(trips, {"d01", "d02", "d03", "d04", "d05"})
    sensitive = set(truth["sensitive_turns"])
    for user in ("d01", "d02", "d03", "d04", "d05"):
        for m in store.memories(user, status=None):
            assert not sensitive & set(m.source_events)


def test_uploading_a_file_twice_changes_nothing(sim):
    trips, _ = sim
    bucket, store = upload_all(trips, {"d01"})
    before = sorted((m.key, m.context, m.confidence) for m in store.memories("d01", status=None))
    key = sorted(bucket.keys("trips/d01/"))[3]
    out = handler.process([bucket.put(key, bucket.read(key))], store, lambda name: bucket)
    after = sorted((m.key, m.context, m.confidence) for m in store.memories("d01", status=None))
    assert before == after
    assert out[0]["driver"] == "d01" and out[0]["files"] == len(bucket.keys("trips/d01/"))


def test_rebuild_uses_only_that_drivers_files(sim):
    trips, _ = sim
    _, store = upload_all(trips, {"d01", "d02"})
    assert {m.user for m in store.memories("d01", status=None)} == {"d01"}
    assert store.memories("d03", status=None) == []
