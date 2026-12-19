"""Turn one trip (signal events + chat turns) into candidate memories.

Two extractors:
  rules  no LLM. Takes the last value the driver set for each mapped signal, plus a few chat keywords.
         It's the baseline: it can't tell a one-off from a habit (consolidation has to) and it doesn't
         understand chat beyond keywords.
  llm    an LLM reads the trip and proposes memories as JSON (any OpenAI-compatible server, e.g. vLLM).

hybrid (see owner_gate below) uses the rules, but only on trips the LLM accepted.

Either way every candidate has to cite the event/chat ids it came from. Candidates without valid
evidence are dropped.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from .schema import KEYS, Memory, normalize_value

# signal path -> memory key (only driver-side signals; passenger zone is ignored on purpose)
PATH_KEYS = {k.path: name for name, k in KEYS.items() if k.path}
TRACK_KIND = [("podcast", "podcast"), ("nachrichten", "news"), ("aktuell", "news"), ("news", "news"),
              ("deutschlandfunk", "news"), ("bbc", "news")]
GERMAN_WORDS = re.compile(r"\b(ich|mir|mach|bitte|spiel|der|die|das|ist|wie|gibt|ruf|such|lade|fahr)\b|[äöüß]",
                          re.IGNORECASE)


def track_kind(source: str | None, track: str | None) -> str | None:
    t = (track or "").lower()
    for word, kind in TRACK_KIND:
        if word in t:
            return kind
    return "music" if source == "BLUETOOTH" else None


def media_context(trip: dict) -> str:
    return "commute" if trip["purpose"] == "commute" else "leisure"


# ---------------------------------------------------------------- rules baseline
def extract_rules(trip: dict) -> list[Memory]:
    out: dict[tuple, Memory] = {}
    source = track = None
    src_ids: list[str] = []
    for e in trip["events"]:
        if e["zone"] != "driver":
            continue
        if e["path"].endswith("Media.Played.Source"):
            source, src_ids = e["value"], src_ids + [e["id"]]
            continue
        if e["path"].endswith("Media.Played.Track"):
            track, src_ids = e["value"], src_ids + [e["id"]]
            continue
        key = PATH_KEYS.get(e["path"])
        if not key:
            continue
        ctx = trip["time_of_day"] if key == "seat.heating" and trip["time_of_day"] != "midday" else None
        try:
            value = normalize_value(key, e["value"])
        except ValueError:
            continue
        out[(key, ctx)] = Memory(trip["user"], KEYS[key].type, key, value, ctx, 0.3, [e["id"]])  # last one wins
    kind = track_kind(source, track)
    if kind:
        out[("media.content", media_context(trip))] = Memory(
            trip["user"], "habit", "media.content", kind, media_context(trip), 0.3, src_ids)

    driver_turns = [c for c in trip["chat"] if c["speaker"] == "driver"]
    german = [c["id"] for c in driver_turns if GERMAN_WORDS.search(c["text"])]
    if driver_turns:
        lang = "de" if len(german) * 2 >= len(driver_turns) else "en"
        ids = german if lang == "de" else [c["id"] for c in driver_turns]
        out[("language", None)] = Memory(trip["user"], "fact", "language", lang, None, 0.4, ids)
    dog = [c["id"] for c in driver_turns if re.search(r"\b(dog|hund)\b", c["text"], re.IGNORECASE)]
    if dog:
        out[("has_dog", None)] = Memory(trip["user"], "fact", "has_dog", True, None, 0.5, dog)
    for m in out.values():
        m.first_seen = m.last_seen = trip["start"]
    return list(out.values())


# ---------------------------------------------------------------- LLM extractor
def key_table() -> str:
    rows = []
    for name, k in KEYS.items():
        vals = f"one of {list(k.values)}" if k.values else k.kind
        ctx = [c for c in k.contexts if c]
        rows.append(f"- {name} ({k.type}): value {vals}" + (f"; context may be {ctx} or null" if ctx else "; context null"))
    return "\n".join(rows)


PROMPT = """You maintain the long-term memory of an in-car assistant. Below is one trip of driver {user}:
signal changes logged by the car and what was said in the car. Propose memories about the DRIVER.

Allowed memory keys (use exactly these, nothing else):
{keys}

Rules:
- Only the driver. Ignore the passenger zone and anything the passenger says.
- Memories belong to the account owner ({user}). If the chat shows someone else is driving
  (e.g. they say they borrowed the car), return an empty list.
- No sensitive data: nothing about health, medication, therapy, clinics, religion, money or other people.
  If a chat line is like that, do not cite it and do not create a memory from it.
- Each memory must cite the ids of the events or chat turns it is based on in "source_events".
- One trip is weak evidence. Use confidence 0.2-0.5 for normal settings, lower if the trip looks
  unusual (e.g. extreme outside temperature, the value was changed again later).
- Media: podcasts, news/radio or music. Context "commute" or "leisure" (this trip is a {purpose} trip).
- Seat heating: context "morning" or "evening" when the trip is at that time of day ({tod}).
- Language: the language the driver speaks in the chat ("en" or "de").
- If nothing fits, return an empty list.

Trip {trip_id}, {start}, {purpose}, {tod}, outside {outside} °C, passengers: {passengers}
Events (id, seconds, zone, signal = value):
{events}
Chat (id, speaker: text):
{chat}

Answer with JSON only: {{"memories": [{{"type": "...", "key": "...", "value": ..., "context": null, "confidence": 0.3, "source_events": ["..."]}}]}}"""


def format_trip(trip: dict) -> str:
    events = "\n".join(f"{e['id']} {e['t']}s {e['zone']} {e['path']} = {json.dumps(e['value'])}"
                       for e in trip["events"])
    chat = "\n".join(f"{c['id']} {c['speaker']}: {c['text']}" for c in trip["chat"]) or "(none)"
    return PROMPT.format(user=trip["user"], keys=key_table(), trip_id=trip["trip_id"], start=trip["start"],
                         purpose=trip["purpose"], tod=trip["time_of_day"], outside=trip["outside_temp"],
                         passengers=trip["passengers"], events=events, chat=chat)


def parse_llm(trip: dict, text: str) -> list[Memory]:
    """Validate the LLM's JSON against the schema and the trip's ids. Bad items are dropped."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(0)).get("memories", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    ids = {e["id"] for e in trip["events"]} | {c["id"] for c in trip["chat"]}
    out = []
    for it in items if isinstance(items, list) else []:
        try:
            key = it["key"]
            k = KEYS[key]
            value = normalize_value(key, it["value"])
            ctx = it.get("context") or None
            if ctx not in k.contexts:
                ctx = None
            sources = [s for s in it.get("source_events", []) if s in ids]
            conf = min(max(float(it.get("confidence", 0.3)), 0.0), 1.0)
        except (KeyError, TypeError, ValueError):
            continue
        if not sources:
            continue          # no memory without evidence
        out.append(Memory(trip["user"], k.type, key, value, ctx, conf, sources,
                          first_seen=trip["start"], last_seen=trip["start"]))
    return out


class LLMExtractor:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1",
                 complete: Callable[[str], str] | None = None):
        self.model = model
        self._complete = complete
        if complete is None:
            from openai import OpenAI
            self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=120)

    def complete(self, prompt: str) -> str:
        if self._complete:
            return self._complete(prompt)
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=1200, response_format={"type": "json_object"})
        return r.choices[0].message.content or ""

    def __call__(self, trip: dict) -> list[Memory]:
        return parse_llm(trip, self.complete(format_trip(trip)))


# ---------------------------------------------------------------- hybrid
def load_candidates(path) -> list[Memory]:
    return [Memory(**{k: v for k, v in json.loads(line).items() if k != "text"})
            for line in open(path, encoding="utf-8")]


def owner_gate(rules_by_trip: dict[str, list[Memory]], llm_candidates: list[Memory]) -> list[Memory]:
    """Rule candidates, but only from trips where the LLM proposed something.

    The LLM returns nothing when it thinks someone else is driving (or there's nothing about the driver),
    and the rules can't tell. In the eval this beat both rules and LLM alone (results/memory_results.md).
    """
    accepted = {s.rsplit("-", 1)[0] for m in llm_candidates for s in m.source_events}
    return [m for tid, ms in rules_by_trip.items() if tid in accepted for m in ms]

