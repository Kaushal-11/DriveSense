"""The memory keys the assistant is allowed to store, and how to compare/describe them.

Extraction has to map everything onto these keys. A fixed vocabulary keeps memories comparable
across trips (so they can be merged) and makes the eval possible. Anything that doesn't fit a key
(health, appointments, other people's preferences) simply isn't stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TYPES = ("preference", "habit", "fact")


@dataclass(frozen=True)
class Key:
    name: str
    type: str
    kind: str                      # "float" | "int" | "enum" | "bool" | "color"
    contexts: tuple = (None,)      # allowed contexts, None = applies always
    tolerance: float = 0           # numeric values within this count as the same
    values: tuple = ()             # for enums
    path: str | None = None        # VSS signal it comes from / gets applied to
    text: str = ""                 # template for the memory text (embedded for search)
    min_support: int = 3           # trips needed before a memory is used
    about: str = ""                # topic words added to the embedded text, helps vector search


COLORS = {"#FF0000": "red", "#00FF00": "green", "#0000FF": "blue", "#FFA500": "orange",
          "#800080": "purple", "#FFFFFF": "white"}

KEYS: dict[str, Key] = {k.name: k for k in [
    Key("hvac.temperature", "preference", "float", tolerance=0.5,
        path="Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature",
        text="prefers the cabin at {value} °C",
        about="climate, temperature, heating, cold, warm, hot"),
    Key("seat.position", "preference", "int", tolerance=10,
        path="Vehicle.Cabin.Seat.Row1.DriverSide.Position",
        text="driver seat position {value} mm",
        about="seat, seating position, legroom"),
    Key("seat.heating", "habit", "int", contexts=(None, "morning", "evening"), tolerance=10,
        path="Vehicle.Cabin.Seat.Row1.DriverSide.Heating",
        text="turns seat heating to {value}% {ctx}",
        about="seat heating, warm, cold, heated seat"),
    Key("ambient.color", "preference", "color",
        path="Vehicle.Cabin.Light.AmbientLight.Row1.DriverSide.Color",
        text="likes {name} ambient light ({value})",
        about="ambient lighting, interior light colour, mood light"),
    Key("media.volume", "preference", "int", tolerance=5,
        path="Vehicle.Cabin.Infotainment.Media.Volume",
        text="keeps media volume around {value}%",
        about="volume, loud, quiet, audio"),
    Key("media.content", "habit", "enum", contexts=(None, "commute", "leisure"),
        values=("podcast", "news", "music"),
        text="listens to {value} {ctx}",
        about="media, music, radio, podcast, news, play something to listen to"),
    Key("drive.mode", "preference", "enum", values=("SPORT", "ECONOMY", "NORMAL"),
        path="Vehicle.Powertrain.Transmission.PerformanceMode",
        text="drives in {value} mode",
        about="drive mode, sport, eco, driving style"),
    Key("charging.limit", "preference", "int", tolerance=0,
        path="Vehicle.Powertrain.TractionBattery.Charging.ChargeLimit",
        text="charges the battery to {value}%",
        about="charging, battery, charge limit, range"),
    Key("language", "fact", "enum", values=("en", "de"), min_support=2,
        text="speaks {name}",
        about="language for replies"),
    Key("has_dog", "fact", "bool", min_support=2,
        text="often has a dog in the car",
        about="pet, dog, animal in the car, keep it cool"),
]}

CONTEXT_TEXT = {None: "", "morning": "in the morning", "evening": "in the evening",
                "commute": "on the commute", "leisure": "on leisure trips"}
LANG_NAME = {"en": "English", "de": "German"}


def normalize_value(key: str, value: Any) -> Any:
    """Coerce an extracted value to the key's type. Raises ValueError if it doesn't fit."""
    k = KEYS[key]
    if k.kind == "float":
        return round(float(value) * 2) / 2          # HVAC works in 0.5 steps
    if k.kind == "int":
        return int(round(float(value)))
    if k.kind == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "1")
        return bool(value)
    if k.kind == "color":
        v = str(value).strip()
        names = {n: h for h, n in COLORS.items()}
        v = names.get(v.lower(), v).upper()
        if v not in COLORS:
            raise ValueError(f"unknown color {value}")
        return v
    v = str(value).strip()
    match = [x for x in k.values if x.lower() == v.lower()]
    if not match:
        raise ValueError(f"{value!r} not one of {k.values}")
    return match[0]


def same_value(key: str, a: Any, b: Any) -> bool:
    k = KEYS[key]
    if k.kind in ("float", "int"):
        return abs(float(a) - float(b)) <= k.tolerance
    return a == b


def describe(key: str, value: Any, context: str | None) -> str:
    k = KEYS[key]
    name = COLORS.get(value, LANG_NAME.get(value, value)) if isinstance(value, str) else value
    return k.text.format(value=value, name=name, ctx=CONTEXT_TEXT.get(context, context or "")).strip()


@dataclass
class Memory:
    user: str
    type: str
    key: str
    value: Any
    context: str | None = None
    confidence: float = 0.0
    source_events: list[str] = field(default_factory=list)
    n_support: int = 1
    first_seen: str | None = None   # ISO timestamps of the trips
    last_seen: str | None = None
    status: str = "candidate"       # candidate | active | stale
    id: int | None = None

    @property
    def text(self) -> str:
        return describe(self.key, self.value, self.context)

    @property
    def search_text(self) -> str:
        """What gets embedded: the memory plus its topic words."""
        return f"{self.text} ({KEYS[self.key].about})"

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["text"] = self.text
        return d
