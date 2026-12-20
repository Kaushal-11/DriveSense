"""A2A vehicle agent: handles a driver's command, personalised with what the memory agent knows.

For every command:
  1. ask the memory agent (A2A, skill "recall") what is known about this driver for this request
  2. read the current vehicle state through MCP (vehicle_state)
  3. let the LLM pick tool calls, with the state and the memories in the prompt
  4. run each call through MCP set_signal, which checks it against the VSS limits first

So "I'm cold" from a driver who usually has 21 °C becomes set_signal(HVAC temperature, 21), and a
value outside the VSS range still gets rejected no matter what the memory or the LLM said.

The LLM sees the same per-signal tools as in Part 2 (vehicle/tools.py); MCP is how the calls reach
the car. --mcp picks how to reach the MCP server:
  inproc               import it into this process (default; one process, simplest)
  stdio                start `python -m mcp_server.server` as a subprocess
  http://host:8103/mcp a running `python -m mcp_server.server --http`

    python -m agents.memory_agent --port 8101
    python -m agents.vehicle_agent --port 8102 --memory-agent http://localhost:8101 \
        --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager

from mcp import Client, StdioServerParameters

from vehicle.agent import SYSTEM_TEMPLATE, add_backend_args, make_backend
from vehicle.tools import build_tools, load_signals, tool_index

from .a2a_util import AgentLink, JsonExecutor, build_app, load_card

DEFAULT_URL = "http://localhost:8102"

# The system prompt is the same for every request: rules + tools. vLLM can then reuse its cache for
# that whole prefix (~3k tokens with the 40 tools) and only has to read the state, the memories and
# the command. With the state in the system prompt every request started differently and paid the
# full prompt again.
SYSTEM = SYSTEM_TEMPLATE.split("Current vehicle state:")[0].rstrip() + """

About the driver:
- Use what you know about the driver for personal or vague requests ("the way I like it", "my usual
  seat", "I'm cold"): set the value they usually use instead of guessing.
- A value the driver says now always wins over a remembered one.
- Never move a setting the opposite way from what the driver asked: if they are cold and their usual
  temperature is not above the current one, make it warmer than now instead.
- Reply in the driver's language if you know it.
- The current vehicle state and what you know about the driver come with each request."""

USER_TEMPLATE = """Current vehicle state:
{state}

{memory}

Driver: {command}"""


def mcp_target(spec: str):
    if spec == "inproc":
        from mcp_server.server import server
        return server
    if spec == "stdio":
        return StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"])
    return spec   # a URL, streamable HTTP


def _tool_json(result) -> dict:
    """MCP tool results come back as text content holding JSON."""
    text = result.content[0].text if result.content else "{}"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}


class PersonalVehicleAgent:
    """Use as `async with PersonalVehicleAgent(...) as agent: await agent.handle(...)`.

    memory=None turns personalisation off (the baseline in eval/personalization_eval.py).
    """

    def __init__(self, backend, memory: AgentLink | None, mcp="inproc", k: int = 5):
        self.backend = backend
        self.memory = memory
        self.mcp_spec = mcp
        self.k = k
        signals = load_signals()
        self.tools = build_tools(signals)
        self.by_tool = tool_index(signals)
        self._stack = AsyncExitStack()
        self.mcp: Client | None = None

    async def __aenter__(self, wait_s: float = 60):
        target = mcp_target(self.mcp_spec) if isinstance(self.mcp_spec, str) else self.mcp_spec
        deadline = time.monotonic() + wait_s
        while True:   # the MCP server may still be starting (docker-compose, Kubernetes)
            try:
                self.mcp = await self._stack.enter_async_context(Client(target))
                return self
            except Exception:
                if time.monotonic() > deadline:
                    raise
                await asyncio.sleep(2)

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    async def context(self, user_id: str, command: str, when: str | None, purpose: str | None) -> dict | None:
        if self.memory is None:
            return None
        try:
            return await self.memory.ask({"skill": "recall", "user_id": user_id, "request": command,
                                          "time": when, "purpose": purpose, "k": self.k})
        except Exception as e:
            # no memory agent is no reason to ignore the driver: carry on without personalisation
            return {"error": f"memory agent unreachable: {type(e).__name__}"}

    async def handle(self, user_id: str, command: str, when: str | None = None,
                     purpose: str | None = None) -> dict:
        t0 = time.perf_counter()
        ctx = await self.context(user_id, command, when, purpose)
        t_mem = time.perf_counter()

        state = _tool_json(await self.mcp.call_tool("vehicle_state", {}))
        memory = ctx["prompt"] if ctx and "error" not in ctx else "Nothing known about this driver."
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER_TEMPLATE.format(state=state["text"], memory=memory,
                                                                     command=command)}]

        t_llm = time.perf_counter()
        raw_calls, reply = await asyncio.to_thread(self.backend, messages, self.tools)
        t_llm_done = time.perf_counter()
        usage = dict(getattr(self.backend, "last_usage", {}) or {})

        calls = []
        for call in raw_calls:
            sig = self.by_tool.get(call.get("name", ""))
            args = call.get("arguments") or {}
            if sig is None:
                calls.append({"signal": call.get("name", "?"), "requested": args, "status": "rejected",
                              "reason": "unknown tool"})
            elif "value" not in args:
                calls.append({"signal": sig.path, "requested": args, "status": "rejected",
                              "reason": "missing 'value' argument"})
            else:
                calls.append(_tool_json(await self.mcp.call_tool("set_signal", {"path": sig.path,
                                                                                "value": args["value"]})))
        t1 = time.perf_counter()
        return {
            "user_id": user_id, "command": command, "reply": reply, "calls": calls, "raw_calls": raw_calls,
            "memories_used": (ctx or {}).get("memories", []),
            "memory_error": (ctx or {}).get("error"), "usage": usage,
            "latency_ms": {"memory": round((t_mem - t0) * 1000, 1), "llm": round((t_llm_done - t_llm) * 1000, 1),
                           "total": round((t1 - t0) * 1000, 1)},
        }


class VehicleExecutor(JsonExecutor):
    def __init__(self, agent: PersonalVehicleAgent):
        self.agent = agent

    async def handle(self, req: dict) -> dict:
        if req.get("skill", "command") != "command":
            return {"error": f"unknown skill {req.get('skill')!r}, use command"}
        command = req.get("command") or req.get("text")
        if not command or "user_id" not in req:
            return {"error": "user_id and command are required"}
        return await self.agent.handle(req["user_id"], command, req.get("time"), req.get("purpose"))


def create_app(agent: PersonalVehicleAgent, url: str = DEFAULT_URL):
    @asynccontextmanager
    async def lifespan(app):
        async with agent:   # one MCP session for the life of the server
            yield

    return build_app(load_card("vehicle_agent", url), VehicleExecutor(agent), "DriveSense vehicle agent",
                     lifespan=lifespan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-agent", default="http://localhost:8101",
                    help="memory agent URL, or 'none' to run without personalisation")
    ap.add_argument("--mcp", default="inproc", help="inproc, stdio or an MCP URL (see module docstring)")
    ap.add_argument("--user", help="run one command and exit instead of serving, e.g. --user d01")
    ap.add_argument("--command", help="the command for --user")
    ap.add_argument("--time", help="ISO time for --user (default now)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8102)
    ap.add_argument("--public-url")
    add_backend_args(ap)
    args = ap.parse_args()

    memory = None if args.memory_agent == "none" else AgentLink(args.memory_agent)
    agent = PersonalVehicleAgent(make_backend(args), memory, args.mcp)

    if args.user:
        async def once():
            async with agent:
                return await agent.handle(args.user, args.command, args.time)
        print(json.dumps(asyncio.run(once()), indent=2, ensure_ascii=False))
        return

    import uvicorn
    uvicorn.run(create_app(agent, args.public_url or f"http://localhost:{args.port}"),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
