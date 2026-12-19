"""Load the VSS signal list and turn every actuator into an OpenAI-style tool (JSON schema)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SIGNALS_FILE = Path(__file__).with_name("vss_signals.yaml")

INT_TYPES = {"int8", "int16", "int32", "uint8", "uint16", "uint32"}
FLOAT_TYPES = {"float", "double"}


@dataclass
class Signal:
    id: str
    path: str
    datatype: str
    description: str
    default: Any
    type: str = "actuator"
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    allowed: list | None = None
    pattern: str | None = None
    safety: dict = field(default_factory=dict)

    @property
    def tool_name(self) -> str:
        return f"set_{self.id}"

    @property
    def writable(self) -> bool:
        return self.type == "actuator"


def load_signals(path: Path = SIGNALS_FILE) -> dict[str, Signal]:
    """Return signals keyed by VSS path."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["signals"]
    signals = {s["path"]: Signal(**s) for s in raw}
    assert len(signals) == len(raw), "duplicate VSS path in vss_signals.yaml"
    return signals


def value_schema(sig: Signal) -> dict:
    if sig.datatype == "boolean":
        return {"type": "boolean"}
    if sig.datatype in INT_TYPES or sig.datatype in FLOAT_TYPES:
        schema = {"type": "integer" if sig.datatype in INT_TYPES else "number"}
        if sig.min is not None:
            schema["minimum"] = sig.min
        if sig.max is not None:
            schema["maximum"] = sig.max
        return schema
    schema = {"type": "string"}
    if sig.allowed:
        schema["enum"] = list(sig.allowed)
    if sig.pattern:
        schema["pattern"] = sig.pattern
    return schema


def signal_to_tool(sig: Signal) -> dict:
    desc = sig.description.strip()
    if sig.unit:
        desc += f" Unit: {sig.unit}."
    if sig.min is not None:
        desc += f" Allowed range: {sig.min} to {sig.max}."
    desc += f" (VSS: {sig.path})"
    return {
        "type": "function",
        "function": {
            "name": sig.tool_name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {"value": {**value_schema(sig), "description": "New value for the signal."}},
                "required": ["value"],
            },
        },
    }


def build_tools(signals: dict[str, Signal]) -> list[dict]:
    return [signal_to_tool(s) for s in signals.values() if s.writable]


def tool_index(signals: dict[str, Signal]) -> dict[str, Signal]:
    """tool name -> Signal"""
    return {s.tool_name: s for s in signals.values() if s.writable}


if __name__ == "__main__":
    import json

    sigs = load_signals()
    tools = build_tools(sigs)
    print(f"{len(sigs)} signals, {len(tools)} tools")
    print(json.dumps(tools[0], indent=2))
