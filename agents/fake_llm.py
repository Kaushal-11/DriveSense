"""Keyword stand-in for the LLM, for tests and for trying the agents without a GPU.

It reads the memory lines the vehicle agent puts in the system prompt and uses them for personal
requests; without memories it does what a generic assistant would (a couple of degrees warmer,
seat heating to 50%, ...). It is not an LLM and its numbers mean nothing; the real numbers come
from eval/personalization_eval.py run against vLLM on Kaggle.
"""
from __future__ import annotations

import re

STATE_TEMP = re.compile(r"Vehicle\.Cabin\.HVAC\.Station\.Row1\.Driver\.Temperature = (\d+)")
MEM = {
    "temp": re.compile(r"prefers the cabin at (\d+(?:\.\d)?)"),
    "seat": re.compile(r"driver seat position (\d+) mm"),
    "heat": re.compile(r"turns seat heating to (\d+)%"),
    "color": re.compile(r"ambient light \((#[0-9A-Fa-f]{6})\)"),
    "volume": re.compile(r"keeps media volume around (\d+)%"),
}


def _mem(system: str, what: str):
    m = MEM[what].search(system)
    return m.group(1) if m else None


def fake_backend(messages: list[dict], tools: list[dict]) -> tuple[list[dict], str]:
    system = "\n".join(m["content"] for m in messages)
    command = messages[-1]["content"].rsplit("Driver:", 1)[-1].lower()
    cur = int(STATE_TEMP.search(system).group(1)) if STATE_TEMP.search(system) else 21
    calls = []

    def call(name, value):
        calls.append({"name": name, "arguments": {"value": value}})

    temp = _mem(system, "temp")
    if any(w in command for w in ("cold", "kalt", "too warm", "zu warm", "temperatur", "temperature")):
        cold, hot = any(w in command for w in ("cold", "kalt")), "warm" in command
        if temp is not None and not (cold and float(temp) <= cur) and not (hot and float(temp) >= cur):
            call("set_hvac_driver_temperature", round(float(temp)))
        elif hot:
            call("set_hvac_driver_temperature", cur - 2)
        elif cold:
            call("set_hvac_driver_temperature", cur + 2)
    if "seat" in command or "sitz" in command:
        if any(w in command for w in ("warm", "heat", "heiz")):
            heat = _mem(system, "heat")
            call("set_seat_driver_heating", int(heat) if heat else 50)
        else:
            seat = _mem(system, "seat")
            if seat:
                call("set_seat_driver_position", int(seat))
    if "light" in command or "licht" in command:
        color = _mem(system, "color")
        if color:
            call("set_ambient_light_color", color)
    if "volume" in command or "lautstärke" in command:
        vol = _mem(system, "volume")
        if vol:
            call("set_media_volume", int(vol))
    return calls, "OK" if calls else "Sorry, I don't know what you want."
