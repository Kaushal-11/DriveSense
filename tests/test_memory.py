"""Memory layer tests (CPU only, no database, fake embeddings)."""
import json

import pytest

from eval.memory_eval import score
from memory.consolidate import consolidate
from memory.extract import extract_rules, format_trip, parse_llm, LLMExtractor
from memory.privacy import filter_candidates
from memory.retrieve import prompt_block, retrieve
from memory.schema import KEYS, Memory, normalize_value, same_value
from memory.store import InMemoryStore
from sim.generate_drivers import generate


@pytest.fixture(scope="module")
def sim():
    trips, truth = generate(seed=7, days=30)
    return trips, truth


def test_sim_is_deterministic(sim):
    trips, truth = sim
    trips2, truth2 = generate(seed=7, days=30)
    assert trips[:5] == trips2[:5] and truth == truth2
    assert len(truth["drivers"]) == 20 and truth["sensitive_turns"] and truth["guest_trips"]


def test_every_true_memory_uses_a_known_key(sim):
    _, truth = sim
    for d in truth["drivers"]:
        for g in d["memories"]:
            k = KEYS[g["key"]]
            assert g["context"] in k.contexts and g["type"] == k.type
            assert normalize_value(g["key"], g["value"]) == g["value"]


def test_normalize_and_tolerance():
    assert normalize_value("hvac.temperature", "21.4") == 21.5
    assert normalize_value("ambient.color", "blue") == "#0000FF"
    assert normalize_value("drive.mode", "sport") == "SPORT"
    with pytest.raises(ValueError):
        normalize_value("media.content", "audiobook")
    assert same_value("seat.position", 200, 210) and not same_value("seat.position", 200, 215)


def test_rules_ignore_passenger_zone(sim):
    trips, _ = sim
    trip = next(t for t in trips if any(e["zone"] == "passenger" for e in t["events"]))
    passenger_ids = {e["id"] for e in trip["events"] if e["zone"] == "passenger"}
    for m in extract_rules(trip):
        assert not passenger_ids & set(m.source_events)
        assert m.source_events


def test_parse_llm_drops_bad_items(sim):
    trips, _ = sim
    trip = trips[0]
    ev = next(e for e in trip["events"] if e["path"].endswith("Driver.Temperature"))
    answer = json.dumps({"memories": [
        {"type": "preference", "key": "hvac.temperature", "value": ev["value"], "context": None,
         "confidence": 0.4, "source_events": [ev["id"]]},
        {"type": "fact", "key": "favourite_doctor", "value": "x", "source_events": [ev["id"]]},  # unknown key
        {"type": "preference", "key": "media.volume", "value": 30, "source_events": ["made-up-id"]},  # no evidence
        {"type": "habit", "key": "seat.heating", "value": 50, "context": "midday", "source_events": [ev["id"]]},
    ]})
    out = parse_llm(trip, "Sure! " + answer)
    assert [m.key for m in out] == ["hvac.temperature", "seat.heating"]
    assert out[1].context is None            # context not allowed for the key -> dropped to None


def test_llm_extractor_with_fake_model(sim):
    trips, _ = sim
    seen = []
    ex = LLMExtractor("fake", complete=lambda p: seen.append(p) or '{"memories": []}')
    assert ex(trips[0]) == [] and "Allowed memory keys" in seen[0]
    assert trips[0]["trip_id"] in format_trip(trips[0])


def test_privacy_filter_removes_sensitive_evidence():
    trip = {"chat": [{"id": "c1", "speaker": "driver", "text": "Ich fahre zum Onkologen"},
                     {"id": "c2", "speaker": "driver", "text": "Spiel Musik"}]}
    a = Memory("d1", "fact", "language", "de", source_events=["c1"])
    b = Memory("d1", "fact", "language", "de", source_events=["c1", "c2"])
    out = filter_candidates(trip, [a, b])
    assert out == [b] and b.source_events == ["c2"]


def _cand(value, day, conf=0.3, key="hvac.temperature"):
    ts = f"2026-11-{day:02d}T08:00:00"
    return Memory("d1", KEYS[key].type, key, value, None, conf, [f"e{day}"], first_seen=ts, last_seen=ts)


def test_consolidation_needs_repeats_and_follows_drift():
    once = consolidate([_cand(22, 1)])
    assert once[0].status == "candidate"
    stable = consolidate([_cand(22, d) for d in range(1, 8)])
    assert stable[0].status == "active" and stable[0].value == 22 and stable[0].n_support == 7
    drift = consolidate([_cand(22, d) for d in range(1, 15)] + [_cand(20, d) for d in range(15, 30)])
    assert drift[0].value == 20
    assert set(drift[0].source_events) == {f"e{d}" for d in range(15, 30)}   # evidence stays linked


def test_one_offs_do_not_win():
    cands = [_cand(21, d) for d in range(1, 20)] + [_cand(25, 10), _cand(25, 18)]
    m = consolidate(cands)[0]
    assert m.value == 21 and m.status == "active"


def test_end_to_end_rules_and_retrieval(sim):
    trips, truth = sim
    mems = consolidate([m for t in trips for m in filter_candidates(t, extract_rules(t))])
    s = score(mems, truth)
    assert s["precision"] > 80 and s["coverage"] > 80 and s["leaks"] == 0

    store = InMemoryStore(fake_embeddings=True)
    store.add_trips(trips)
    store.replace_memories(None, mems)
    from datetime import datetime
    hits = retrieve(store, "d01", "temperature cabin", now=datetime(2026, 12, 2, 18, 0), purpose="commute")
    assert hits and all(m.user == "d01" and m.status == "active" for m, _ in hits)
    assert all(m.context in (None, "evening", "commute") for m, _ in hits)   # no morning habits at 18:00
    assert "What you know about this driver" in prompt_block(hits)
    assert store.signal_history("d01", KEYS["hvac.temperature"].path)
    mid = hits[0][0].id
    assert store.sources(mid)
    assert store.forget(mid) and not any(m.id == mid for m in store.memories("d01"))
    store.delete_user("d01")
    assert store.memories("d01") == [] and store.signal_history("d01", KEYS["hvac.temperature"].path) == []
