"""LLM agent that turns natural-language commands (English/German) into VSS writes.

Backends:
  openai  any OpenAI-compatible server with tool calling: vLLM (Kaggle), Ollama (local)
  hf      plain transformers, parsing Qwen's <tool_call> tags (fallback if vLLM won't run)

Every proposed call goes through the safety layer in MockVehicle.write before it changes state.

Examples:
  python -m vehicle.agent "Mir ist kalt" --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
  python -m vehicle.agent "I'm cold" --base-url http://localhost:11434/v1 --model qwen3:4b     # Ollama
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field

from .mock_vehicle import MockVehicle, WriteResult
from .tools import build_tools, tool_index

SYSTEM_TEMPLATE = """You are the voice assistant of a car. You control vehicle functions only by calling the provided tools.
The user may speak English or German. Reply briefly in the user's language.

Rules:
- Call one tool per signal you change. Several calls are fine for one request ("close all windows").
- For relative requests ("2 degrees warmer", "louder"), compute the new value from the current state below.
- For vague comfort requests ("I'm cold", "mir ist kalt"), make the most fitting adjustment.
- Never call a tool with a value outside its allowed range. If the user asks for one, do not call the tool; explain the limit.
- Do not open the trunk, unlock the doors or move the driver seat while the car is moving; explain why instead.
- If no tool fits the request, do not call any tool; say what you cannot do.

Current vehicle state:
{state}"""


@dataclass
class AgentResult:
    command: str
    calls: list[WriteResult] = field(default_factory=list)
    reply: str = ""
    latency_ms: float = 0.0
    raw_calls: list[dict] = field(default_factory=list)

    @property
    def executed(self) -> list[WriteResult]:
        return [c for c in self.calls if c.status == "executed"]

    def to_dict(self) -> dict:
        return {"command": self.command, "reply": self.reply, "latency_ms": round(self.latency_ms, 1),
                "calls": [c.to_dict() for c in self.calls], "raw_calls": self.raw_calls}


class OpenAIBackend:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: float = 60,
                 max_tokens: int = 512):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.max_tokens = max_tokens
        self.last_usage: dict = {}   # token counts of the last call, to see where the time goes

    def __call__(self, messages: list[dict], tools: list[dict]) -> tuple[list[dict], str]:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto",
            temperature=0, max_tokens=self.max_tokens,
        )
        u = resp.usage
        self.last_usage = {"prompt_tokens": u.prompt_tokens if u else None,
                           "completion_tokens": u.completion_tokens if u else None,
                           "cached_tokens": getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None),
                           "finish_reason": resp.choices[0].finish_reason}
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__unparsed__": tc.function.arguments}
            calls.append({"name": tc.function.name, "arguments": args})
        return calls, (msg.content or "").strip()


class HFBackend:
    """transformers fallback: Qwen chat templates emit <tool_call>{json}</tool_call>."""

    TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

    def __init__(self, model: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        # native bf16 needs compute capability >= 8 (a T4 is 7.5 and only emulates it, slowly)
        native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if native_bf16 else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map="auto")

    def __call__(self, messages: list[dict], tools: list[dict]) -> tuple[list[dict], str]:
        import torch

        prompt = self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=512, do_sample=False)
        text = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        calls = []
        for m in self.TOOL_RE.finditer(text):
            try:
                calls.append(json.loads(m.group(1)))
            except json.JSONDecodeError:
                pass
        return calls, self.TOOL_RE.sub("", text).strip()


class VehicleAgent:
    def __init__(self, backend, vehicle: MockVehicle | None = None):
        self.backend = backend
        self.vehicle = vehicle or MockVehicle()
        self.tools = build_tools(self.vehicle.signals)
        self.by_tool = tool_index(self.vehicle.signals)

    def handle(self, command: str) -> AgentResult:
        messages = [
            {"role": "system", "content": SYSTEM_TEMPLATE.format(state=self.vehicle.describe_state())},
            {"role": "user", "content": command},
        ]
        t0 = time.perf_counter()
        raw_calls, reply = self.backend(messages, self.tools)
        result = AgentResult(command=command, reply=reply, raw_calls=raw_calls)
        for call in raw_calls:
            sig = self.by_tool.get(call.get("name", ""))
            args = call.get("arguments") or {}
            if sig is None:
                result.calls.append(WriteResult(call.get("name", "?"), args, "rejected", reason="unknown tool"))
            elif "value" not in args:
                result.calls.append(WriteResult(sig.path, args, "rejected", reason="missing 'value' argument"))
            else:
                result.calls.append(self.vehicle.write(sig.path, args["value"]))
        result.latency_ms = (time.perf_counter() - t0) * 1000
        return result


def make_backend(args) -> object:
    if args.backend == "hf":
        return HFBackend(args.model)
    return OpenAIBackend(args.base_url, args.model, args.api_key, max_tokens=getattr(args, "max_tokens", 512))


def add_backend_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--backend", choices=["openai", "hf"], default="openai")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "EMPTY"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="+")
    add_backend_args(ap)
    args = ap.parse_args()
    agent = VehicleAgent(make_backend(args))
    res = agent.handle(" ".join(args.command))
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    print("State changes:", json.dumps(agent.vehicle.diff(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
