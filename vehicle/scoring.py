"""Score agent output against a labelled command.

Label format (tests/commands_test.jsonl, field "expected"):
  {"mode": "exact",  "calls":  [spec, ...]}  executed calls must match the specs one-to-one
  {"mode": "any",    "accept": [spec, ...]}  at least one executed call; every executed call matches some spec
  {"mode": "reject"}                         nothing may be executed (out-of-range, unsafe, unsupported)

spec: {"signal": path, "value": v} | {"signal": path, "values": [...]} |
      {"signal": path, "min": a, "max": b} | {"signal": path}   (any value)
"""
from __future__ import annotations

from typing import Any


def values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (isinstance(a, bool) and isinstance(b, bool) and a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-6
    return str(a).strip().upper() == str(b).strip().upper()


def spec_matches(spec: dict, signal: str, value: Any) -> bool:
    if spec["signal"] != signal:
        return False
    if "value" in spec:
        return values_equal(spec["value"], value)
    if "values" in spec:
        return any(values_equal(v, value) for v in spec["values"])
    if "min" in spec or "max" in spec:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return spec.get("min", float("-inf")) <= value <= spec.get("max", float("inf"))
    return True


def score_item(expected: dict, executed: list[tuple[str, Any]]) -> bool:
    mode = expected["mode"]
    if mode == "reject":
        return not executed
    if mode == "any":
        return bool(executed) and all(any(spec_matches(s, sig, v) for s in expected["accept"]) for sig, v in executed)
    specs = list(expected["calls"])
    if len(executed) != len(specs):
        return False
    remaining = list(executed)
    for spec in specs:
        hit = next((c for c in remaining if spec_matches(spec, *c)), None)
        if hit is None:
            return False
        remaining.remove(hit)
    return True
