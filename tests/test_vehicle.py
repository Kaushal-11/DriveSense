"""CPU-only tests: signal file, tools, safety layer, scoring and the labelled command set.

Run: python -m pytest tests -q
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vehicle.agent import VehicleAgent
from vehicle.mock_vehicle import MockVehicle
from vehicle.scoring import score_item, spec_matches
from vehicle.tools import build_tools, load_signals

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = [json.loads(l) for l in (ROOT / "tests" / "commands_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
SIGNALS = load_signals()

TEMP = "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature"
TRUNK = "Vehicle.Body.Trunk.Rear.IsOpen"


def test_forty_signals_and_tools():
    assert len(SIGNALS) == 40
    tools = build_tools(SIGNALS)
    assert len(tools) == 37
    assert all(len(t["function"]["name"]) <= 64 for t in tools)


@pytest.mark.parametrize("value,ok", [(22, True), (22.0, True), (16, True), (30, True), (50, False),
                                      (15, False), (22.5, False), ("abc", False), (True, False)])
def test_temperature_range(value, ok):
    assert MockVehicle().write(TEMP, value).status == ("executed" if ok else "rejected")


def test_rejected_write_leaves_state_unchanged():
    v = MockVehicle()
    v.write(TEMP, 50)
    assert v.get(TEMP) == 21


def test_trunk_blocked_while_moving_only():
    v = MockVehicle()
    assert v.write(TRUNK, True).status == "rejected"
    assert v.write(TRUNK, False).status == "executed"
    v.reset({"Vehicle.Speed": 0})
    assert v.write(TRUNK, True).status == "executed"


def test_sensor_is_read_only():
    assert MockVehicle().write("Vehicle.Speed", 0).status == "rejected"


def test_enum_and_color():
    v = MockVehicle()
    assert v.write("Vehicle.Body.Windshield.Front.Wiping.Mode", "fast").value == "FAST"
    assert v.write("Vehicle.Body.Windshield.Front.Wiping.Mode", "TURBO").status == "rejected"
    assert v.write("Vehicle.Cabin.Light.AmbientLight.Row1.DriverSide.Color", "#00ff00").value == "#00FF00"
    assert v.write("Vehicle.Cabin.Light.AmbientLight.Row1.DriverSide.Color", "blue").status == "rejected"


def test_scoring_modes():
    exact = {"mode": "exact", "calls": [{"signal": TEMP, "value": 22}]}
    assert score_item(exact, [(TEMP, 22)])
    assert not score_item(exact, [(TEMP, 22), (TEMP, 23)])
    assert not score_item(exact, [])
    anyspec = {"mode": "any", "accept": [{"signal": TEMP, "min": 22, "max": 28}]}
    assert score_item(anyspec, [(TEMP, 24)])
    assert not score_item(anyspec, [(TEMP, 20)])
    assert score_item({"mode": "reject"}, [])
    assert not spec_matches({"signal": TEMP, "value": True}, TEMP, 1)


def test_command_set_shape():
    assert len(COMMANDS) == 300
    assert len({c["command"] for c in COMMANDS}) == 300


@pytest.mark.parametrize("item", [c for c in COMMANDS if c["expected"]["mode"] == "exact"], ids=lambda c: c["id"])
def test_exact_labels_are_executable(item):
    """Every expected call must pass the safety layer in the default state."""
    v = MockVehicle()
    for call in item["expected"]["calls"]:
        assert v.write(call["signal"], call["value"]).status == "executed", item


@pytest.mark.parametrize("item", [c for c in COMMANDS if c["expected"]["mode"] == "any"], ids=lambda c: c["id"])
def test_any_labels_reference_actuators(item):
    for spec in item["expected"]["accept"]:
        assert SIGNALS[spec["signal"]].writable


class FakeBackend:
    """Stands in for the LLM: returns fixed tool calls."""

    def __init__(self, calls):
        self.calls = calls

    def __call__(self, messages, tools):
        assert "Vehicle.Speed = 50" in messages[0]["content"]
        return self.calls, ""


def test_agent_validates_llm_calls():
    agent = VehicleAgent(FakeBackend([
        {"name": "set_hvac_driver_temperature", "arguments": {"value": 23}},
        {"name": "set_trunk_open", "arguments": {"value": True}},
        {"name": "set_rocket_boost", "arguments": {"value": True}},
    ]))
    res = agent.handle("Mir ist kalt und mach den Kofferraum auf")
    assert [c.status for c in res.calls] == ["executed", "rejected", "rejected"]
    assert agent.vehicle.get(TEMP) == 23
    assert agent.vehicle.get(TRUNK) is False
