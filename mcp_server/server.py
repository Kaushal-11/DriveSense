"""MCP server for DriveSense: vehicle signals + driver memory as tools.

Tools: read_signal, set_signal (VSS range + safety check), recall_memory, write_memory, recommend,
plus list_signals and vehicle_state so a client can see what exists and what is set.

    python -m mcp_server.server                       # stdio, for Claude Desktop / MCP Inspector
    python -m mcp_server.server --http --port 8103    # streamable HTTP at http://localhost:8103/mcp
    npx @modelcontextprotocol/inspector python -m mcp_server.server

Uses Postgres if DRIVESENSE_DSN is set, otherwise the in-memory store (see memory/service.py).
"""
from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from memory import service

server = MCPServer(
    "drivesense",
    instructions=(
        "In-car assistant tools. Vehicle signals use COVESA VSS paths (call list_signals first). "
        "set_signal is checked against the VSS limits and the vehicle state, so a rejected call is normal. "
        "Driver ids look like 'd01'. Use recall_memory before acting on vague requests like 'I'm cold'."
    ),
)


@server.tool()
def list_signals() -> list[dict]:
    """All VSS signals of the mock vehicle with type, unit, limits and whether they can be written."""
    out = []
    for s in service.get_vehicle().signals.values():
        out.append({"path": s.path, "type": s.type, "datatype": s.datatype, "unit": s.unit, "min": s.min,
                    "max": s.max, "allowed": s.allowed, "writable": s.writable})
    return out


@server.tool()
def read_signal(path: str) -> dict:
    """Current value of a VSS signal, e.g. Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature."""
    v = service.get_vehicle()
    if path not in v.state:
        return {"path": path, "error": "unknown signal"}
    return {"path": path, "value": v.get(path)}


@server.tool()
def vehicle_state() -> dict:
    """All current signal values, plus the same as a short text listing (what the vehicle agent puts
    in its LLM prompt)."""
    v = service.get_vehicle()
    return {"state": dict(v.state), "text": v.describe_state()}


@server.tool()
def set_signal(path: str, value: Any) -> dict:
    """Set a VSS actuator. Rejected if the value is outside the VSS range or not allowed in the current
    state (e.g. opening the trunk while driving). Returns status 'executed' or 'rejected' with a reason."""
    return service.get_vehicle().write(path, value).to_dict()


@server.tool()
def recall_memory(user_id: str, query: str, time: str | None = None, purpose: str | None = None,
                  k: int = 5) -> list[dict]:
    """Memories about the driver that are relevant to a request (e.g. 'I'm cold' -> temperature, seat heating).
    time is ISO format (default now), purpose is 'commute' or 'leisure'."""
    return [{"key": m["key"], "value": m["value"], "context": m["context"], "text": m["text"],
             "confidence": m["confidence"], "seen_on_trips": m["n_support"], "id": m["id"]}
            for m in service.recall(user_id, query, time, purpose, k)]


@server.tool()
def write_memory(user_id: str, key: str, value: Any, evidence: str, context: str | None = None) -> dict:
    """Store something the driver said about themselves ('remember that I like 21 degrees').
    evidence = what the driver said. Health or other sensitive information is refused.
    Keys: hvac.temperature, seat.position, seat.heating, ambient.color, media.volume, media.content,
    drive.mode, charging.limit, language, has_dog."""
    try:
        m = service.write_memory(user_id, key, value, context, evidence)
    except ValueError as e:
        return {"stored": False, "reason": str(e)}
    return {"stored": True, "id": m.id, "text": m.text}


@server.tool()
def recommend(user_id: str, time: str | None = None, purpose: str | None = None) -> list[dict]:
    """Settings this driver probably wants right now, from their memories, each checked against the VSS limits.
    Only 'applicable' ones can be applied with set_signal."""
    return service.recommend(user_id, time, purpose)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8103)
    args = ap.parse_args()
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
