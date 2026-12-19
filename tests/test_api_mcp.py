"""GraphQL API and MCP server tests, on an in-memory store with fake embeddings (no DB, no model download)."""
import asyncio
import json
import os

import pytest

os.environ.setdefault("VLM_ENABLED", "0")

from memory import service
from memory.consolidate import consolidate
from memory.extract import extract_rules
from memory.privacy import filter_candidates
from memory.store import InMemoryStore
from sim.generate_drivers import generate
from vehicle.mock_vehicle import MockVehicle

TEMP = "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature"


@pytest.fixture(autouse=True, scope="module")
def store():
    trips, _ = generate(seed=7, days=30)
    st = InMemoryStore(fake_embeddings=True)
    st.add_trips(trips)
    st.replace_memories(None, consolidate([m for t in trips for m in filter_candidates(t, extract_rules(t))]))
    service.set_store(st)
    service.set_vehicle(MockVehicle())
    yield st


@pytest.fixture(scope="module")
def gql():
    from fastapi.testclient import TestClient
    from app.api import app
    client = TestClient(app)

    def run(query, **variables):
        r = client.post("/graphql", json={"query": query, "variables": variables})
        assert r.status_code == 200
        body = r.json()
        assert not body.get("errors"), body["errors"]
        return body["data"]
    return run


def test_graphql_memories_and_types(gql):
    d = gql('{ memories(userId: "d01") { key value context confidence nSupport status } }')
    keys = {m["key"] for m in d["memories"]}
    assert {"hvac.temperature", "language"} <= keys
    assert all(m["status"] == "active" and m["confidence"] >= 0.6 for m in d["memories"])
    facts = gql('{ memories(userId: "d01", type: "fact") { type } }')["memories"]
    assert facts and all(m["type"] == "fact" for m in facts)


def test_graphql_signals_history(gql):
    d = gql('query($s: String!) { signalsHistory(userId: "d01", signal: $s, start: "2026-11-25T00:00:00",'
            ' end: "2026-11-28T00:00:00") { ts value zone } }', s=TEMP)
    pts = d["signalsHistory"]
    assert pts and all("2026-11-25" <= p["ts"] <= "2026-11-28" for p in pts)


def test_graphql_recommend_is_context_aware_and_validated(gql):
    q = 'query($t: String) { recommend(userId: "d01", context: {time: $t, purpose: "commute"}) { key value applicable reason } }'
    morning = {r["key"] for r in gql(q, t="2026-12-02T07:30:00")["recommend"]}
    evening = {r["key"] for r in gql(q, t="2026-12-02T18:00:00")["recommend"]}
    assert "seat.heating" in morning and "seat.heating" not in evening     # d01's habit is a morning one
    for r in gql(q, t="2026-12-02T07:30:00")["recommend"]:
        assert r["applicable"] or r["reason"]          # rejected suggestions say why


def test_graphql_sources_and_gdpr(gql):
    mems = gql('{ memories(userId: "d03") { id key } }')["memories"]
    src = gql(f'{{ memorySources(memoryId: {mems[0]["id"]}) {{ id path }} }}')["memorySources"]
    assert src and all(s["id"].startswith("d03-") for s in src)
    assert gql(f'mutation {{ forgetMemory(memoryId: {mems[0]["id"]}) }}')["forgetMemory"]
    assert gql('mutation { deleteDriver(userId: "d03") }')["deleteDriver"]
    assert gql('{ memories(userId: "d03", includeInactive: true) { id } }')["memories"] == []
    assert gql('query($s: String!) { signalsHistory(userId: "d03", signal: $s) { ts } }', s=TEMP)["signalsHistory"] == []


def test_graphql_write_memory_needs_clean_evidence(gql):
    d = gql('mutation { writeMemory(userId: "d05", key: "hvac.temperature", value: 21, '
            'evidence: "I always want 21 degrees") { key value confidence status } }')
    assert d["writeMemory"]["value"] == 21.0 and d["writeMemory"]["status"] == "active"
    from fastapi.testclient import TestClient
    from app.api import app
    r = TestClient(app).post("/graphql", json={"query": 'mutation { writeMemory(userId: "d05", key: "hvac.temperature", '
                                                         'value: 25, evidence: "after chemo I need it warm") { key } }'})
    assert r.json()["errors"]


def call(tool, **args):
    from mcp import Client
    from mcp_server.server import server

    async def go():
        async with Client(server) as c:
            if tool is None:
                return [t.name for t in (await c.list_tools()).tools]
            r = await c.call_tool(tool, args)
            assert not r.is_error, r.content
            return [json.loads(x.text) for x in r.content]
    return asyncio.run(go())


def test_mcp_lists_the_brief_tools():
    assert {"read_signal", "set_signal", "recall_memory", "write_memory", "recommend"} <= set(call(None))


def test_mcp_set_signal_goes_through_safety():
    ok = call("set_signal", path=TEMP, value=22)[0]
    bad = call("set_signal", path=TEMP, value=50)[0]
    trunk = call("set_signal", path="Vehicle.Body.Trunk.Rear.IsOpen", value=True)[0]
    assert ok["status"] == "executed" and call("read_signal", path=TEMP)[0]["value"] == 22
    assert bad["status"] == "rejected" and "maximum" in bad["reason"]
    assert trunk["status"] == "rejected" and "moving" in trunk["reason"]


def test_mcp_memory_tools():
    hits = call("recall_memory", user_id="d01", query="cabin temperature", time="2026-12-02T07:30:00")
    assert hits and all("text" in h for h in hits)
    assert call("write_memory", user_id="d01", key="media.volume", value=30, evidence="keep it at 30")[0]["stored"]
    refused = call("write_memory", user_id="d01", key="media.volume", value=30, evidence="on my way to the oncologist")[0]
    assert refused["stored"] is False
    unknown = call("write_memory", user_id="d01", key="favourite_food", value="pizza", evidence="I love pizza")[0]
    assert unknown["stored"] is False
    recs = call("recommend", user_id="d01", time="2026-12-02T07:30:00", purpose="commute")
    assert recs and all("applicable" in r for r in recs)
