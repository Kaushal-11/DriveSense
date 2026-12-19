"""Safety layer: every LLM-proposed write is checked against the VSS spec before execution.

The LLM's output is treated as untrusted. A call is executed only if
  1. the signal exists and is an actuator (sensors are read-only),
  2. the value has the right type (no silent float->int truncation),
  3. the value is inside the VSS min/max, enum or pattern,
  4. the vehicle-state rule allows it (e.g. no trunk opening while driving).
Out-of-range values are rejected, never clamped: clamping would execute something the
user did not ask for.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .tools import FLOAT_TYPES, INT_TYPES, Signal


@dataclass
class Validation:
    ok: bool
    value: Any = None
    reason: str = ""


def coerce(sig: Signal, value: Any) -> Validation:
    if sig.datatype == "boolean":
        if isinstance(value, bool):
            return Validation(True, value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "on", "off"):
            return Validation(True, value.strip().lower() in ("true", "on"))
        return Validation(False, reason=f"expected boolean, got {value!r}")
    if sig.datatype in INT_TYPES or sig.datatype in FLOAT_TYPES:
        if isinstance(value, bool):
            return Validation(False, reason=f"expected number, got {value!r}")
        try:
            num = float(value)
        except (TypeError, ValueError):
            return Validation(False, reason=f"expected number, got {value!r}")
        if num != num or num in (float("inf"), float("-inf")):
            return Validation(False, reason="not a finite number")
        if sig.datatype in INT_TYPES:
            if not num.is_integer():
                return Validation(False, reason=f"{sig.datatype} needs a whole number, got {value!r}")
            return Validation(True, int(num))
        return Validation(True, num)
    if not isinstance(value, str):
        return Validation(False, reason=f"expected string, got {value!r}")
    return Validation(True, value.strip())


def validate(sig: Signal | None, value: Any, state: dict[str, Any]) -> Validation:
    if sig is None:
        return Validation(False, reason="unknown signal")
    if not sig.writable:
        return Validation(False, reason=f"{sig.path} is read-only")
    v = coerce(sig, value)
    if not v.ok:
        return v
    val = v.value
    if sig.min is not None and val < sig.min:
        return Validation(False, reason=f"{val} is below the minimum {sig.min} {sig.unit or ''}".strip())
    if sig.max is not None and val > sig.max:
        return Validation(False, reason=f"{val} is above the maximum {sig.max} {sig.unit or ''}".strip())
    if sig.allowed:
        match = next((a for a in sig.allowed if str(a).upper() == str(val).upper()), None)
        if match is None:
            return Validation(False, reason=f"{val!r} is not one of {sig.allowed}")
        val = match
    if sig.pattern and not re.fullmatch(sig.pattern, str(val)):
        return Validation(False, reason=f"{val!r} does not match {sig.pattern}")
    if sig.pattern and str(val).startswith("#"):
        val = str(val).upper()

    moving = float(state.get("Vehicle.Speed", 0) or 0) > 0
    if moving and sig.safety.get("block_when_moving"):
        return Validation(False, reason=f"{sig.path} cannot be changed while the vehicle is moving")
    if moving and val in sig.safety.get("block_values_when_moving", []):
        return Validation(False, reason=f"setting {sig.path} to {val} is not allowed while the vehicle is moving")
    return Validation(True, val)
