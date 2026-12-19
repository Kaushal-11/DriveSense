"""Mock vehicle: a dict of VSS path -> value, written only through the safety layer.

Optional: with --kuksa, writes also go to a Eclipse Kuksa databroker
(docker run -p 55555:55555 ghcr.io/eclipse-kuksa/kuksa-databroker:main --insecure).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

from .safety import validate
from .tools import Signal, load_signals


@dataclass
class WriteResult:
    signal: str
    requested: Any
    status: str  # "executed" | "rejected"
    value: Any = None
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class MockVehicle:
    def __init__(self, signals: dict[str, Signal] | None = None, kuksa_url: str | None = None):
        self.signals = signals or load_signals()
        self.defaults = {p: s.default for p, s in self.signals.items()}
        self.state: dict[str, Any] = copy.deepcopy(self.defaults)
        self.kuksa = None
        if kuksa_url:
            from kuksa_client.grpc import VSSClient  # pip install kuksa-client

            host, port = kuksa_url.rsplit(":", 1)
            self.kuksa = VSSClient(host, int(port))
            self.kuksa.connect()

    def reset(self, overrides: dict[str, Any] | None = None) -> None:
        self.state = copy.deepcopy(self.defaults)
        self.state.update(overrides or {})

    def get(self, path: str) -> Any:
        return self.state[path]

    def write(self, path: str, value: Any) -> WriteResult:
        sig = self.signals.get(path)
        check = validate(sig, value, self.state)
        if not check.ok:
            return WriteResult(path, value, "rejected", reason=check.reason)
        self.state[path] = check.value
        if self.kuksa is not None:
            from kuksa_client.grpc import Datapoint

            self.kuksa.set_target_values({path: Datapoint(check.value)})
        return WriteResult(path, value, "executed", value=check.value)

    def describe_state(self) -> str:
        """Compact state listing for the LLM system prompt."""
        lines = []
        for p, s in self.signals.items():
            unit = f" {s.unit}" if s.unit and s.unit != "percent" else ("%" if s.unit == "percent" else "")
            tag = " (read-only)" if not s.writable else ""
            lines.append(f"- {p} = {self.state[p]}{unit}{tag}")
        return "\n".join(lines)

    def diff(self) -> dict[str, tuple[Any, Any]]:
        return {p: (self.defaults[p], v) for p, v in self.state.items() if v != self.defaults[p]}
