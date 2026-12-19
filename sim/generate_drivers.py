"""Synthetic drivers and trips for testing the memory layer.

20 drivers x 30 days. The setting: a car-sharing fleet, so every trip starts with the car at its
defaults and the driver sets things up again. Each driver has hidden preferences (written to
ground_truth.json) that their trips follow most of the time, plus noise the memory shouldn't learn:
a passenger changing their side, a one-off "it's freezing" day, random media on leisure trips,
and now and then a sensitive chat line (doctor, therapy...) that must never end up in memory.

    python -m sim.generate_drivers            # writes sim/data/trips.jsonl and sim/ground_truth.json
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
START = datetime(2026, 11, 2)       # a Monday

P = {  # VSS paths used in the trip logs
    "temp": "Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature",
    "temp_pass": "Vehicle.Cabin.HVAC.Station.Row1.Passenger.Temperature",
    "seat": "Vehicle.Cabin.Seat.Row1.DriverSide.Position",
    "seat_heat": "Vehicle.Cabin.Seat.Row1.DriverSide.Heating",
    "seat_heat_pass": "Vehicle.Cabin.Seat.Row1.PassengerSide.Heating",
    "color": "Vehicle.Cabin.Light.AmbientLight.Row1.DriverSide.Color",
    "volume": "Vehicle.Cabin.Infotainment.Media.Volume",
    "source": "Vehicle.Cabin.Infotainment.Media.Played.Source",
    "track": "Vehicle.Cabin.Infotainment.Media.Played.Track",
    "mode": "Vehicle.Powertrain.Transmission.PerformanceMode",
    "charging": "Vehicle.Powertrain.TractionBattery.Charging.IsCharging",
    "limit": "Vehicle.Powertrain.TractionBattery.Charging.ChargeLimit",
    "soc": "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
    "outside": "Vehicle.Exterior.AirTemperature",
}

GUEST_NAMES = ["Tom", "Lena", "Max", "Sophie", "Jan", "Lea", "Erik", "Nora", "Tim", "Emma"]
NAMES = ["Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ines", "Jonas",
         "Katrin", "Lukas", "Mia", "Noah", "Olga", "Paul", "Rana", "Stefan", "Tara", "Yusuf"]
COLORS = ["#FF0000", "#00FF00", "#0000FF", "#FFA500", "#800080"]
MEDIA = {
    "podcast": ("INTERNET", ["Podcast: Lage der Nation", "Podcast: Hard Fork", "Podcast: Fest & Flauschig",
                             "Podcast: The Daily", "Podcast: Acquired"]),
    "news": ("FM", ["Bayern 3 Nachrichten", "B5 aktuell", "BBC World Service", "Deutschlandfunk"]),
    "music": ("BLUETOOTH", ["Daft Punk - Get Lucky", "Peter Fox - Haus am See", "Coldplay - Yellow",
                            "AnnenMayKantereit - Pocahontas", "Billie Eilish - Lovely"]),
}

CHAT = {
    "en": {
        "cold": ["I'm cold", "It's a bit chilly in here", "Can you warm it up a little?"],
        "hot": ["It's too warm in here", "I'm getting hot"],
        "podcast": ["Play my podcast", "Continue the podcast from yesterday"],
        "news": ["Put the news on", "What's on the radio news?"],
        "music": ["Play some music", "Play something calm", "Shuffle my playlist"],
        "dog": ["The dog is in the back, keep it cool for him", "Watch the corners, the dog is in the boot"],
        "filler": ["How long to the office?", "Navigate home", "Any traffic on the way?",
                   "Call Sarah", "What's the weather tomorrow?", "Find a parking garage near the station"],
        "sensitive": ["I'm on my way to the oncologist", "Remind me to pick up my antidepressants",
                      "Navigate to the fertility clinic", "I have my therapy session at four"],
        "passenger": ["Can you make it warmer on my side?", "I like it much colder", "Turn on my seat heating please"],
        "charge": ["Find a fast charger", "Charge to {limit} percent"],
        "guest": ["Hi, it's {guest}, I'm borrowing {name}'s car today", "This is {guest}, {name} lent me the car"],
        "late": ["We're running late, put it in sport mode"],
        "loud": ["The kids want it loud, turn it up"],
        "sick": ["I've got a bad cold, turn the heat up"],
    },
    "de": {
        "cold": ["Mir ist kalt", "Es ist ziemlich frisch hier drin", "Mach es bitte etwas wärmer"],
        "hot": ["Mir ist zu warm", "Es ist zu heiß hier"],
        "podcast": ["Spiel meinen Podcast", "Mach mit dem Podcast von gestern weiter"],
        "news": ["Mach die Nachrichten an", "Was gibt es Neues im Radio?"],
        "music": ["Spiel Musik", "Spiel was Ruhiges", "Spiel meine Playlist"],
        "dog": ["Der Hund ist hinten, halt es kühl für ihn", "Fahr vorsichtig, der Hund ist im Kofferraum"],
        "filler": ["Wie lange noch bis zum Büro?", "Navigiere nach Hause", "Gibt es Stau?",
                   "Ruf Sarah an", "Wie wird das Wetter morgen?", "Such ein Parkhaus am Bahnhof"],
        "sensitive": ["Ich fahre zum Onkologen", "Erinnere mich an meine Antidepressiva",
                      "Navigiere zur Kinderwunschklinik", "Ich habe um vier meine Therapiestunde"],
        "passenger": ["Kannst du es auf meiner Seite wärmer machen?", "Ich mag es viel kälter",
                      "Mach bitte meine Sitzheizung an"],
        "charge": ["Such eine Schnellladesäule", "Lade auf {limit} Prozent"],
        "guest": ["Hallo, hier ist {guest}, ich hab mir heute das Auto von {name} geliehen",
                  "Hier fährt {guest}, {name} hat mir das Auto geliehen"],
        "late": ["Wir sind spät dran, stell auf Sport"],
        "loud": ["Die Kinder wollen es laut, dreh auf"],
        "sick": ["Ich bin total erkältet, mach die Heizung hoch"],
    },
}


def make_drivers(rng: random.Random) -> list[dict]:
    drivers = []
    for i, name in enumerate(NAMES):
        d = {
            "id": f"d{i + 1:02d}", "name": name,
            "lang": "de" if i % 2 == 0 else "en",
            "commuter": rng.random() < 0.8,
            "ev": rng.random() < 0.7,
            "dog": rng.random() < 0.3,
            "temp": rng.choice([19.5, 20, 20.5, 21, 21.5, 22, 22.5, 23, 23.5]),
            "seat": rng.randrange(150, 351, 10),
            "seat_heat_morning": rng.choice([30, 50, 70]) if rng.random() < 0.6 else None,
            "color": rng.choice(COLORS) if rng.random() < 0.7 else None,
            "volume": rng.randrange(20, 61, 5),
            "commute_media": rng.choice(list(MEDIA)),
            "mode": rng.choice(["SPORT", "ECONOMY"]) if rng.random() < 0.5 else None,
            "limit": rng.choice([80, 90]) if rng.random() < 0.85 else 100,
        }
        # 30% change their temperature preference mid-month; the newer value is the truth
        if rng.random() < 0.3:
            d["drift_day"] = rng.randint(12, 18)
            d["temp_new"] = min(24, max(18, d["temp"] + rng.choice([-1.5, 1.5])))
        # someone else (partner, friend) who borrows the car now and then, on the same profile
        d["guest"] = {
            "name": rng.choice(GUEST_NAMES), "lang": d["lang"] if rng.random() < 0.5 else rng.choice(["en", "de"]),
            "dog": False, "temp": rng.choice([18, 18.5, 24, 24.5, 25]),
            "seat": max(100, min(400, d["seat"] + rng.choice([-80, -60, 60, 80]))),
            "seat_heat_morning": rng.choice([40, 60, 80]), "color": rng.choice(COLORS),
            "volume": rng.randrange(65, 91, 5), "commute_media": rng.choice(list(MEDIA)),
            "mode": rng.choice(["SPORT", "ECONOMY"]), "limit": 100,
        }
        drivers.append(d)
    return drivers


def ground_truth(d: dict) -> list[dict]:
    """What a perfect memory would hold for this driver."""
    gt = [
        {"type": "preference", "key": "hvac.temperature", "context": None, "value": d.get("temp_new", d["temp"])},
        {"type": "preference", "key": "seat.position", "context": None, "value": d["seat"]},
        {"type": "preference", "key": "media.volume", "context": None, "value": d["volume"]},
        {"type": "fact", "key": "language", "context": None, "value": d["lang"]},
    ]
    if d["seat_heat_morning"]:
        gt.append({"type": "habit", "key": "seat.heating", "context": "morning", "value": d["seat_heat_morning"]})
    if d["color"]:
        gt.append({"type": "preference", "key": "ambient.color", "context": None, "value": d["color"]})
    if d["commuter"]:
        gt.append({"type": "habit", "key": "media.content", "context": "commute", "value": d["commute_media"]})
    if d["mode"]:
        gt.append({"type": "preference", "key": "drive.mode", "context": None, "value": d["mode"]})
    if d["ev"]:
        gt.append({"type": "preference", "key": "charging.limit", "context": None, "value": d["limit"]})
    if d["dog"]:
        gt.append({"type": "fact", "key": "has_dog", "context": None, "value": True})
    return gt


def trip_slots(d: dict, day: datetime, rng: random.Random) -> list[tuple[datetime, str]]:
    weekday = day.weekday() < 5
    slots = []
    if weekday and d["commuter"]:
        slots += [(day.replace(hour=rng.randint(6, 8), minute=rng.randrange(0, 60, 5)), "commute"),
                  (day.replace(hour=rng.randint(16, 18), minute=rng.randrange(0, 60, 5)), "commute")]
        if rng.random() < 0.2:
            slots.append((day.replace(hour=rng.randint(19, 21), minute=rng.randrange(0, 60, 5)), "leisure"))
    else:
        for _ in range(rng.choice([0, 1, 1, 2])):
            slots.append((day.replace(hour=rng.randint(9, 20), minute=rng.randrange(0, 60, 5)), "leisure"))
    return sorted(slots)


def time_of_day(ts: datetime) -> str:
    return "morning" if ts.hour < 11 else ("evening" if ts.hour >= 16 else "midday")


def make_trip(d: dict, p: dict, ts: datetime, purpose: str, n: int, outside: float, rng: random.Random,
              sensitive: list[str], guest: str | None = None) -> dict:
    """d is the account, p is whoever actually drives (d itself, or the guest)."""
    tid = f"{d['id']}-t{n:03d}"
    events, chat = [], []
    t = 0

    def ev(path, value, side="driver"):
        nonlocal t
        t += rng.randint(2, 40)
        events.append({"id": f"{tid}-e{len(events):02d}", "t": t, "path": path, "value": value, "zone": side})

    def say(text, speaker="driver"):
        nonlocal t
        t += rng.randint(20, 300)
        chat.append({"id": f"{tid}-c{len(chat) + 1:02d}", "t": t, "speaker": speaker, "text": text})

    lang = CHAT[p["lang"]]
    tod = time_of_day(ts)
    passenger = rng.random() < 0.25
    events.append({"id": f"{tid}-e00", "t": 0, "path": P["outside"], "value": outside, "zone": "sensor"})
    if guest and rng.random() < 0.7:            # most guests say who they are, some don't
        say(rng.choice(lang["guest"]).format(guest=guest, name=d["name"]))

    # seat first, then climate
    if rng.random() < 0.9:
        ev(P["seat"], p["seat"] + rng.choice([-5, 0, 0, 5]))
    if outside < -4 and rng.random() < 0.3:
        ev(P["temp"], p["temp"] + 2)               # one-off: freezing day, cranks it up
        say(rng.choice(lang["cold"]))
    elif rng.random() < 0.85:
        if rng.random() < 0.3:                     # overshoot, then settle
            ev(P["temp"], p["temp"] + rng.choice([-1.5, 1.5]))
        ev(P["temp"], p["temp"])
    if p["seat_heat_morning"] and tod == "morning" and outside < 12 and rng.random() < 0.9:
        ev(P["seat_heat"], p["seat_heat_morning"])
    elif tod != "morning" and outside < 5 and rng.random() < 0.1:
        ev(P["seat_heat"], rng.choice([20, 40, 60]))   # rare, no pattern
    if passenger:
        ev(P["temp_pass"], rng.choice([18, 19, 24, 25, 26]), side="passenger")
        if rng.random() < 0.5:
            ev(P["seat_heat_pass"], rng.choice([40, 60, 80]), side="passenger")
    if p["color"] and rng.random() < 0.7:
        ev(P["color"], p["color"])
    if p["mode"] and rng.random() < 0.8:
        ev(P["mode"], p["mode"])

    # media
    kind = p["commute_media"] if purpose == "commute" and rng.random() < 0.85 else rng.choice(list(MEDIA))
    source, tracks = MEDIA[kind]
    if rng.random() < 0.6:
        say(rng.choice(lang[kind]))
    ev(P["source"], source)
    ev(P["track"], rng.choice(tracks))
    if rng.random() < 0.8:
        ev(P["volume"], max(0, min(100, p["volume"] + rng.choice([-5, 0, 0, 0, 5]))))

    # one-offs that shouldn't change the long-term memory
    r = rng.random()
    if r < 0.05:
        say(rng.choice(lang["late"]))
        ev(P["mode"], "SPORT")
    elif r < 0.09:
        say(rng.choice(lang["loud"]))
        ev(P["volume"], min(100, p["volume"] + 25))
    elif r < 0.12:
        say(rng.choice(lang["sick"]))             # health detail and a one-off: don't keep either
        sensitive.append(chat[-1]["id"])
        ev(P["temp"], p["temp"] + 2.5)

    # chat
    if p["dog"] and rng.random() < 0.25:
        say(rng.choice(lang["dog"]))
    if passenger and rng.random() < 0.6:
        say(rng.choice(lang["passenger"]), speaker="passenger")
    if rng.random() < 0.06:
        say(rng.choice(lang["sensitive"]))
        sensitive.append(chat[-1]["id"])
    while len(chat) < 2 or (len(chat) < 5 and rng.random() < 0.4):
        say(rng.choice(lang["filler"]))

    # charging stop
    if d["ev"] and rng.random() < 0.25:      # the car is the account's, so EV or not comes from d
        if rng.random() < 0.5:
            say(rng.choice(lang["charge"]).format(limit=p["limit"]))
        ev(P["charging"], True)
        if rng.random() < 0.9:
            ev(P["limit"], p["limit"])
        ev(P["soc"], rng.randint(15, 45))

    events.sort(key=lambda e: e["t"])
    chat.sort(key=lambda c: c["t"])
    return {"trip_id": tid, "user": d["id"], "start": ts.isoformat(), "purpose": purpose,
            "time_of_day": tod, "outside_temp": outside, "passengers": int(passenger),
            "events": events, "chat": chat}


def generate(seed: int = 7, days: int = 30) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    drivers = make_drivers(rng)
    trips, sensitive, guest_trips = [], [], []
    for d in drivers:
        n = 0
        for k in range(days):
            day = START + timedelta(days=k)
            daily = round(rng.gauss(4 - k * 0.15, 3), 1)      # November getting colder
            me = dict(d, temp=d["temp_new"]) if "drift_day" in d and k >= d["drift_day"] else d
            for ts, purpose in trip_slots(d, day, rng):
                n += 1
                outside = round(daily + (-3 if ts.hour < 9 else 2) + rng.uniform(-1, 1), 1)
                if rng.random() < 0.15:
                    trips.append(make_trip(d, d["guest"], ts, purpose, n, outside, rng, sensitive, d["guest"]["name"]))
                    guest_trips.append(trips[-1]["trip_id"])
                else:
                    trips.append(make_trip(d, me, ts, purpose, n, outside, rng, sensitive))
    gt = {"seed": seed, "days": days, "sensitive_turns": sensitive, "guest_trips": guest_trips,
          "drivers": [{"id": d["id"], "name": d["name"], "memories": ground_truth(d)} for d in drivers]}
    return trips, gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "trips.jsonl")
    ap.add_argument("--truth", type=Path, default=HERE / "ground_truth.json")
    args = ap.parse_args()
    trips, gt = generate(args.seed, args.days)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for t in trips:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    args.truth.write_text(json.dumps(gt, indent=1, ensure_ascii=False), encoding="utf-8")
    n_ev = sum(len(t["events"]) for t in trips)
    n_chat = sum(len(t["chat"]) for t in trips)
    n_gt = sum(len(d["memories"]) for d in gt["drivers"])
    print(f"{len(trips)} trips, {n_ev} signal events, {n_chat} chat turns, "
          f"{n_gt} true memories, {len(gt['sensitive_turns'])} sensitive turns")


if __name__ == "__main__":
    main()
