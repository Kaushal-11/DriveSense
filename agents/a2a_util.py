"""Small helpers around the a2a-sdk so the two agents don't repeat the same setup.

Both agents talk JSON: the request is one data part ({"skill": ..., ...}) and so is the answer.
Agent cards live in agents/cards/*.json; the URL in a card is replaced at startup by the one the
agent actually runs on.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import get_data_parts, get_message_text, new_data_part, new_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import add_a2a_routes_to_fastapi, create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCard, Role, SendMessageRequest
from fastapi import FastAPI
from google.protobuf.json_format import MessageToDict, ParseDict

CARDS = Path(__file__).resolve().parent / "cards"
logging.getLogger("httpx").setLevel(logging.WARNING)   # one INFO line per A2A call otherwise


def load_card(name: str, url: str | None = None) -> AgentCard:
    data = json.loads((CARDS / f"{name}.json").read_text(encoding="utf-8"))
    if url:
        for iface in data["supportedInterfaces"]:
            iface["url"] = url
    return ParseDict(data, AgentCard())


def card_dict(card: AgentCard) -> dict:
    return MessageToDict(card)


def read_request(context: RequestContext) -> dict:
    """The JSON payload of an incoming message. A plain text message is accepted too if it is JSON."""
    msg = context.message
    data = get_data_parts(msg.parts) if msg else []
    if data and isinstance(data[0], dict):
        return data[0]
    text = get_message_text(msg) if msg else ""
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}
    return out if isinstance(out, dict) else {"text": text}


async def reply(event_queue: EventQueue, context: RequestContext, payload: dict) -> None:
    await event_queue.enqueue_event(new_message([new_data_part(payload)], context_id=context.context_id))


class JsonExecutor(AgentExecutor):
    """Subclasses implement `handle(request: dict) -> dict`. Errors go back as {"error": ...}."""

    async def handle(self, request: dict) -> dict:  # pragma: no cover
        raise NotImplementedError

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        try:
            payload = await self.handle(read_request(context))
        except Exception as e:  # the caller should see what went wrong, not a dead connection
            payload = {"error": f"{type(e).__name__}: {e}"}
        await reply(event_queue, context, payload)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        pass  # every request finishes in one step, nothing to cancel


def build_app(card: AgentCard, executor: AgentExecutor, title: str, lifespan=None) -> FastAPI:
    app = FastAPI(title=title, lifespan=lifespan)
    handler = DefaultRequestHandlerV2(agent_executor=executor, task_store=InMemoryTaskStore(), agent_card=card)
    add_a2a_routes_to_fastapi(app, agent_card_routes=create_agent_card_routes(card),
                              jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"))
    return app


class AgentLink:
    """Client side: send a JSON request to another agent and get its JSON answer.

    Pass `app` to talk to an agent in the same process (tests, eval) instead of over the network.
    """

    def __init__(self, url: str, app: FastAPI | None = None, timeout: float = 60):
        self.url = url.rstrip("/")
        transport = httpx.ASGITransport(app=app) if app is not None else None
        self._http = httpx.AsyncClient(transport=transport, timeout=timeout)
        self._client = None
        self.card: AgentCard | None = None

    async def _connect(self):
        if self._client is None:
            # read the card ourselves so the caller can look at it (skills, version)
            r = await self._http.get(f"{self.url}/.well-known/agent-card.json")
            r.raise_for_status()
            self.card = ParseDict(r.json(), AgentCard(), ignore_unknown_fields=True)
            # talk to the URL we were given, not the one in the card: behind a port-forward, a load
            # balancer or another network the card's own address (e.g. a cluster DNS name) isn't reachable
            target = AgentCard()
            target.CopyFrom(self.card)
            for iface in target.supported_interfaces:
                iface.url = self.url
            self._client = await create_client(target, client_config=ClientConfig(httpx_client=self._http,
                                                                                  streaming=False))
        return self._client

    async def ask(self, payload: dict[str, Any]) -> dict:
        client = await self._connect()
        msg = new_message([new_data_part(payload)], role=Role.ROLE_USER)
        async for resp in client.send_message(SendMessageRequest(message=msg)):
            if resp.HasField("message"):
                data = get_data_parts(resp.message.parts)
                if data:
                    return data[0]
        return {"error": "no answer from agent"}

    async def close(self) -> None:
        await self._http.aclose()
