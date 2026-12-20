"""A2A memory agent + vehicle agent, all in one process: A2A over an in-process HTTP transport, MCP
in-process, the keyword fake instead of an LLM, a tiny hand-made memory store with fake embeddings."""
import asyncio

import httpx
import pytest

from agents.a2a_util import AgentLink, load_card
from agents.fake_llm import fake_backend
from agents.memory_agent import create_app as memory_app
from agents.vehicle_agent import PersonalVehicleAgent, create_app as vehicle_app
from memory import service
from memory.schema import KEYS, Memory
from memory.store import InMemoryStore
from vehicle.mock_vehicle import MockVehicle

TEMP = "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature"
SEAT = "Vehicle.Cabin.Seat.Row1.DriverSide.Position"
MEM_URL = "http://memory-agent"


def mem(user, key, value, context=None, conf=0.9):
    return Memory(user, KEYS[key].type, key, value, context, confidence=conf, source_events=[f"{user}-t001-e01"],
                  n_support=5, first_seen="2026-11-01T08:00:00", last_seen="2026-11-30T08:00:00", status="active")


@pytest.fixture(autouse=True)
def setup():
    st = InMemoryStore(fake_embeddings=True)
    st.replace_memories(None, [mem("t1", "hvac.temperature", 24), mem("t1", "language", "de"),
                               mem("t1", "seat.heating", 60, "morning"),
                               mem("t2", "hvac.temperature", 18), mem("t2", "seat.position", 320)])
    service.set_store(st)
    service.set_vehicle(MockVehicle())
    yield st


def run(coro):
    return asyncio.run(coro)


async def ask_memory(payload):
    link = AgentLink(MEM_URL, app=memory_app(MEM_URL))
    try:
        return await link.ask(payload)
    finally:
        await link.close()


async def command(user, text, use_memory=True, when=None, vehicle=None):
    if vehicle is not None:
        service.set_vehicle(vehicle)
    link = AgentLink(MEM_URL, app=memory_app(MEM_URL)) if use_memory else None
    async with PersonalVehicleAgent(fake_backend, link, "inproc") as agent:
        res = await agent.handle(user, text, when)
    if link:
        await link.close()
    return res


def test_cards_are_served():
    async def go():
        app = memory_app("http://mem:8101")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mem:8101") as c:
            return (await c.get("/.well-known/agent-card.json")).json()
    card = run(go())
    assert card["name"] == "DriveSense memory agent"
    assert {s["id"] for s in card["skills"]} == {"recall", "remember", "forget"}
    assert card["supportedInterfaces"][0]["url"] == "http://mem:8101"
    assert load_card("vehicle_agent").skills[0].id == "command"


def test_recall_over_a2a():
    out = run(ask_memory({"skill": "recall", "user_id": "t1", "request": "Mir ist kalt",
                          "time": "2026-12-01T07:30:00"}))
    keys = {m["key"] for m in out["memories"]}
    assert {"hvac.temperature", "seat.heating", "language"} <= keys
    assert "24" in out["prompt"]
    assert {"signal": TEMP, "value": 24, "key": "hvac.temperature", "confidence": 0.9} in out["usual_settings"]
    # the morning habit is not suggested in the evening
    evening = run(ask_memory({"skill": "recall", "user_id": "t1", "request": "seat", "time": "2026-12-01T19:00:00"}))
    assert not any(s["key"] == "seat.heating" for s in evening["usual_settings"])


def test_remember_and_forget_rules():
    ok = run(ask_memory({"skill": "remember", "user_id": "t1", "key": "media.volume", "value": 30,
                         "evidence": "remember that I like it at 30"}))
    assert ok["stored"]
    sick = run(ask_memory({"skill": "remember", "user_id": "t1", "key": "hvac.temperature", "value": 26,
                           "evidence": "warmer please, I'm on antidepressants"}))
    assert not sick["stored"]
    t2_ids = [m.id for m in service.get_store().memories("t2")]
    stolen = run(ask_memory({"skill": "forget", "user_id": "t1", "memory_id": t2_ids[0]}))
    assert stolen["deleted"] is False                     # t1 can't delete t2's memory
    gone = run(ask_memory({"skill": "forget", "user_id": "t2"}))
    assert gone["deleted"] == "driver" and service.get_store().memories("t2") == []
    assert "error" in run(ask_memory({"skill": "fly", "user_id": "t1"}))
    assert "error" in run(ask_memory({"skill": "recall"}))


def test_im_cold_uses_the_drivers_temperature():
    v = MockVehicle()
    v.state[TEMP] = 19
    res = run(command("t1", "Mir ist kalt", vehicle=v))
    assert v.state[TEMP] == 24                            # what t1 usually has, not a generic +2
    assert res["calls"][0]["status"] == "executed"
    assert any(m["key"] == "hvac.temperature" for m in res["memories_used"])
    assert res["latency_ms"]["total"] >= res["latency_ms"]["memory"]


def test_without_memory_agent_it_guesses():
    v = MockVehicle()
    v.state[TEMP] = 19
    res = run(command("t1", "Mir ist kalt", use_memory=False, vehicle=v))
    assert v.state[TEMP] == 21 and res["memories_used"] == []


def test_safety_layer_beats_memory():
    # t2's remembered seat position (320 mm) is above the VSS max (300 mm): the write must be refused
    v = MockVehicle()
    v.state["Vehicle.Speed"] = 0
    res = run(command("t2", "Move my seat to my usual position", vehicle=v))
    assert res["calls"][0]["status"] == "rejected" and "maximum" in res["calls"][0]["reason"]
    assert v.state[SEAT] == 150


def test_memory_agent_down_still_answers():
    async def go():
        link = AgentLink("http://127.0.0.1:9", timeout=2)     # nothing listens there
        async with PersonalVehicleAgent(fake_backend, link, "inproc") as agent:
            try:
                return await agent.handle("t1", "I'm cold")
            finally:
                await link.close()
    v = MockVehicle()
    v.state[TEMP] = 19
    service.set_vehicle(v)
    res = run(go())
    assert res["memory_error"] and v.state[TEMP] == 21     # falls back to the generic behaviour


def test_vehicle_agent_over_a2a():
    """The vehicle agent itself as an A2A server, called the way a third agent would."""
    async def go():
        link = AgentLink(MEM_URL, app=memory_app(MEM_URL))
        agent = PersonalVehicleAgent(fake_backend, link, "inproc")
        app = vehicle_app(agent, "http://vehicle")
        async with app.router.lifespan_context(app):
            caller = AgentLink("http://vehicle", app=app)
            try:
                card_ok = (await caller.ask({"skill": "command", "user_id": "t1", "command": "I'm cold"}))
                bad = await caller.ask({"skill": "command", "user_id": "t1"})
                return card_ok, bad, caller.card
            finally:
                await caller.close()
                await link.close()
    v = MockVehicle()
    v.state[TEMP] = 19
    service.set_vehicle(v)
    ok, bad, card = run(go())
    assert v.state[TEMP] == 24 and ok["calls"][0]["value"] == 24
    assert "error" in bad
    assert card.name == "DriveSense vehicle agent"


def test_usual_settings_ignore_car_state_and_round_half_degrees(setup):
    # the memory agent doesn't know the real car: a seat position is still a valid suggestion while the
    # (memory agent's own) mock car reports 50 km/h; the car itself refuses it at write time if needed
    setup.write_memory(mem("t3", "seat.position", 200))
    setup.write_memory(mem("t3", "hvac.temperature", 21.5))
    out = run(ask_memory({"skill": "recall", "user_id": "t3", "request": "seat"}))
    got = {s["key"]: s["value"] for s in out["usual_settings"]}
    assert got == {"seat.position": 200, "hvac.temperature": 22}
