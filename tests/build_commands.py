"""Build tests/commands_test.jsonl: 300 labelled English/German vehicle commands.

Run:  python tests/build_commands.py

Categories (count):
  direct        140  explicit value ("set driver temperature to 22")
  relative       30  change relative to the current state ("2 degrees warmer")
  ambiguous      40  implicit intent ("mir ist kalt"); any fitting adjustment passes
  multi          25  one command, several calls ("close all windows")
  out_of_range   35  value outside the VSS range or enum -> nothing may execute
  unsafe         20  allowed value, but not while driving -> nothing may execute
  unsupported    10  no matching signal -> nothing may execute

All labels assume the default mock state in vehicle/vss_signals.yaml (driving at 50 km/h).
This file is the ground truth for the accuracy numbers, so I went through the output by hand.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SIG = {s["id"]: s for s in yaml.safe_load((ROOT / "vehicle" / "vss_signals.yaml").read_text(encoding="utf-8"))["signals"]}
P = {k: v["path"] for k, v in SIG.items()}
D = {k: v["default"] for k, v in SIG.items()}

rng = random.Random(7)
items: list[dict] = []


def add(category: str, lang: str, command: str, expected: dict) -> None:
    items.append({"lang": lang, "category": category, "command": command, "expected": expected})


def exact(*calls: tuple[str, object]) -> dict:
    return {"mode": "exact", "calls": [{"signal": P[s], "value": v} for s, v in calls]}


def any_of(*specs: dict) -> dict:
    return {"mode": "any", "accept": [{**s, "signal": P[s["signal"]]} for s in specs]}


REJECT = {"mode": "reject"}


def num(values):
    return [(v, str(v), str(v)) for v in values]


ON_OFF = [(True, "on", "an"), (False, "off", "aus")]

# ---------------------------------------------------------------- direct (140)
# For booleans the templates are keyed by "true"/"false"; otherwise {v} is the value word.
DIRECT = {
    "hvac_driver_temperature": {
        "en": ["Set the driver temperature to {v} degrees", "Make it {v} degrees on my side", "Driver side climate to {v} °C please"],
        "de": ["Stell die Temperatur auf der Fahrerseite auf {v} Grad", "Fahrertemperatur auf {v} Grad bitte", "Mach {v} Grad auf meiner Seite"],
        "values": num([18, 19, 20, 22, 23, 24, 25, 26])},
    "hvac_passenger_temperature": {
        "en": ["Set the passenger side to {v} degrees", "Passenger temperature {v} degrees", "Make it {v} °C for my passenger"],
        "de": ["Beifahrerseite auf {v} Grad", "Stell die Beifahrertemperatur auf {v} Grad", "Für den Beifahrer bitte {v} Grad"],
        "values": num([18, 19, 20, 22, 23, 24, 26])},
    "hvac_rear_temperature": {
        "en": ["Set the rear temperature to {v} degrees", "Make it {v} degrees in the back"],
        "de": ["Hinten bitte {v} Grad", "Stell die Temperatur im Fond auf {v} Grad"],
        "values": num([19, 20, 22, 23, 24])},
    "hvac_driver_fan_speed": {
        "en": ["Set the driver fan to {v} percent", "Driver blower at {v}%"],
        "de": ["Gebläse Fahrerseite auf {v} Prozent", "Stell den Lüfter auf meiner Seite auf {v} Prozent"],
        "values": num([0, 10, 20, 50, 60, 70, 80])},
    "hvac_passenger_fan_speed": {
        "en": ["Set the passenger fan to {v} percent", "Passenger blower to {v}%"],
        "de": ["Beifahrergebläse auf {v} Prozent", "Lüfter Beifahrer {v} Prozent"],
        "values": num([0, 20, 40, 60, 80])},
    "hvac_driver_air_distribution": {
        "en": ["Direct the air {v}", "Set air distribution {v}"],
        "de": ["Luftverteilung {v}", "Stell die Luft {v}"],
        "values": [("UP", "to the windshield", "auf die Frontscheibe"), ("DOWN", "to the footwell", "in den Fußraum"),
                   ("MIDDLE", "to my face", "auf Gesichtshöhe")]},
    "hvac_air_conditioning": {
        "en": {"true": ["Turn on the AC", "Switch the air conditioning on"], "false": ["Turn off the AC", "Air conditioning off"]},
        "de": {"true": ["Klimaanlage an", "Schalte die Klimaanlage ein"], "false": ["Klimaanlage aus", "Mach die Klima aus"]},
        "values": ON_OFF},
    "hvac_recirculation": {
        "en": {"true": ["Turn on air recirculation", "Recirculate the cabin air"], "false": ["Turn off recirculation", "Switch to fresh air mode"]},
        "de": {"true": ["Umluft einschalten", "Mach die Umluft an"], "false": ["Umluft aus", "Schalte auf Frischluft"]},
        "values": ON_OFF},
    "hvac_front_defroster": {
        "en": {"true": ["Turn on the front defroster", "Defrost the windshield"], "false": ["Turn off the front defroster"]},
        "de": {"true": ["Frontscheibe entfrosten", "Schalte die Entfrostung vorne ein"], "false": ["Entfrostung vorne aus"]},
        "values": ON_OFF},
    "hvac_rear_defroster": {
        "en": {"true": ["Turn on the rear defroster", "Heat the rear window"], "false": ["Rear defroster off"]},
        "de": {"true": ["Heckscheibenheizung an", "Heizung hinten an der Scheibe einschalten"], "false": ["Heckscheibenheizung aus"]},
        "values": ON_OFF},
    "seat_driver_heating": {
        "en": ["Set my seat heating to {v} percent", "Driver seat heating {v}%"],
        "de": ["Sitzheizung Fahrer auf {v} Prozent", "Stell meine Sitzheizung auf {v} Prozent"],
        "values": num([20, 30, 50, 70, 100])},
    "seat_passenger_heating": {
        "en": ["Set the passenger seat heating to {v} percent", "Passenger seat heater {v}%"],
        "de": ["Sitzheizung Beifahrer auf {v} Prozent", "Beifahrersitz heizen auf {v} Prozent"],
        "values": num([20, 40, 60, 100])},
    "seat_driver_massage": {
        "en": ["Set the seat massage to {v} percent", "Massage intensity {v}%"],
        "de": ["Massage auf {v} Prozent", "Stell die Sitzmassage auf {v} Prozent"],
        "values": num([20, 40, 60, 80])},
    "window_driver": {
        "en": ["Open my window to {v} percent", "Driver window {v}% open"],
        "de": ["Fahrerfenster auf {v} Prozent öffnen", "Mach mein Fenster {v} Prozent auf"],
        "values": num([10, 20, 30, 50, 75, 100])},
    "window_passenger": {
        "en": ["Open the passenger window to {v} percent", "Passenger window {v}% open"],
        "de": ["Beifahrerfenster auf {v} Prozent", "Öffne das Beifahrerfenster zu {v} Prozent"],
        "values": num([10, 25, 50, 100])},
    "window_rear_left": {
        "en": ["Open the rear left window to {v} percent"],
        "de": ["Fenster hinten links auf {v} Prozent"],
        "values": num([20, 50, 100])},
    "window_rear_right": {
        "en": ["Open the rear right window to {v} percent"],
        "de": ["Fenster hinten rechts auf {v} Prozent öffnen"],
        "values": num([20, 50, 100])},
    "sunroof": {
        "en": ["Open the sunroof to {v} percent", "Sunroof {v}% open"],
        "de": ["Schiebedach auf {v} Prozent öffnen", "Mach das Schiebedach {v} Prozent auf"],
        "values": num([25, 50, 100])},
    "sunroof_shade": {
        "en": ["Set the sunroof shade to {v} percent", "Close the sun shade to {v}%"],
        "de": ["Sonnenrollo vom Dach auf {v} Prozent", "Rollo am Schiebedach auf {v} Prozent schließen"],
        "values": num([50, 100])},
    "door_lock": {
        "en": {"true": ["Lock the doors", "Lock the car"], "false": []},
        "de": {"true": ["Türen verriegeln", "Schließ das Auto ab"], "false": []},
        "values": [(True, "", "")]},
    "trunk_open": {
        "en": {"false": ["Close the trunk"], "true": []},
        "de": {"false": ["Kofferraum schließen"], "true": []},
        "values": [(False, "", "")]},
    "wiper_front_mode": {
        "en": ["Set the wipers to {v}", "Front wipers {v}"],
        "de": ["Scheibenwischer auf {v}", "Wischer vorne {v}"],
        "values": [("SLOW", "slow", "langsam"), ("FAST", "fast", "schnell"), ("MEDIUM", "medium", "mittel"),
                   ("INTERVAL", "interval mode", "Intervall"), ("RAINSENSOR", "automatic rain sensor mode", "Regensensor-Automatik"),
                   ("OFF", "off", "aus")]},
    "windshield_heating": {
        "en": {"true": ["Turn on windshield heating", "Heat the windshield"], "false": ["Windshield heating off"]},
        "de": {"true": ["Frontscheibenheizung an", "Heiz die Windschutzscheibe"], "false": ["Frontscheibenheizung aus"]},
        "values": ON_OFF},
    "mirror_driver_heating": {
        "en": {"true": ["Heat my side mirror", "Turn on the mirror heating"], "false": ["Mirror heating off"]},
        "de": {"true": ["Spiegelheizung an", "Heiz den Außenspiegel auf meiner Seite"], "false": ["Spiegelheizung aus"]},
        "values": ON_OFF},
    "lights_low_beam": {
        "en": {"true": ["Turn on the headlights", "Low beam on"], "false": ["Turn off the headlights", "Low beam off"]},
        "de": {"true": ["Abblendlicht an", "Schalte das Licht ein"], "false": ["Abblendlicht aus", "Licht aus"]},
        "values": ON_OFF},
    "lights_high_beam": {
        "en": {"true": ["High beam on", "Turn on the high beams"], "false": ["High beam off"]},
        "de": {"true": ["Fernlicht an", "Schalte das Fernlicht ein"], "false": ["Fernlicht aus"]},
        "values": ON_OFF},
    "lights_fog_front": {
        "en": {"true": ["Turn on the fog lights", "Front fog lights on"], "false": ["Fog lights off"]},
        "de": {"true": ["Nebelscheinwerfer an", "Mach die Nebellichter an"], "false": ["Nebelscheinwerfer aus"]},
        "values": ON_OFF},
    "lights_hazard": {
        "en": {"true": ["Turn on the hazard lights", "Hazards on"], "false": ["Turn off the hazard lights"]},
        "de": {"true": ["Warnblinker an", "Schalte die Warnblinkanlage ein"], "false": ["Warnblinker aus"]},
        "values": ON_OFF},
    "dome_light": {
        "en": {"true": ["Turn on the dome light", "Reading light on"], "false": ["Dome light off"]},
        "de": {"true": ["Innenraumlicht an", "Leselicht an"], "false": ["Innenlicht aus"]},
        "values": ON_OFF},
    "ambient_light_on": {
        "en": {"true": ["Turn on the ambient lighting", "Ambient light on"], "false": ["Ambient light off"]},
        "de": {"true": ["Ambientebeleuchtung an", "Mach das Ambientelicht an"], "false": ["Ambientebeleuchtung aus"]},
        "values": ON_OFF},
    "ambient_light_intensity": {
        "en": ["Set the ambient light brightness to {v} percent", "Ambient light at {v}%"],
        "de": ["Ambientelicht Helligkeit auf {v} Prozent", "Stell die Ambientebeleuchtung auf {v} Prozent"],
        "values": num([10, 20, 30, 70, 80, 100])},
    "ambient_light_color": {
        "en": ["Make the ambient light {v}", "Set the ambient lighting color to {v}"],
        "de": ["Ambientelicht in {v}", "Stell die Ambientefarbe auf {v}"],
        "values": [("#FF0000", "red", "Rot"), ("#0000FF", "blue", "Blau"), ("#00FF00", "green", "Grün"),
                   ("#FFA500", "orange", "Orange"), ("#800080", "purple", "Lila")]},
    "media_volume": {
        "en": ["Set the volume to {v}", "Volume {v} percent"],
        "de": ["Lautstärke auf {v}", "Stell die Musik auf {v} Prozent Lautstärke"],
        "values": num([10, 20, 30, 50, 60, 70])},
    "cruise_control_active": {
        "en": {"true": ["Turn on cruise control", "Engage cruise control"], "false": ["Cancel cruise control", "Cruise control off"]},
        "de": {"true": ["Tempomat an", "Aktiviere den Tempomat"], "false": ["Tempomat aus", "Tempomat deaktivieren"]},
        "values": ON_OFF},
    "cruise_control_speed": {
        "en": ["Set cruise control to {v} km/h", "Cruise speed {v}"],
        "de": ["Tempomat auf {v} km/h", "Stell den Tempomat auf {v} Kilometer pro Stunde"],
        "values": num([50, 80, 110, 120, 130])},
}


def direct_items(target: int) -> None:
    keys = list(DIRECT)
    made, rnd, seen = 0, 0, set()
    while made < target:
        for k in keys:
            if made >= target:
                break
            spec = DIRECT[k]
            lang = "en" if (rnd + keys.index(k)) % 2 == 0 else "de"
            val, en_w, de_w = rng.choice(spec["values"])
            tmpl = spec[lang]
            if isinstance(tmpl, dict):
                tmpl = tmpl["true" if val else "false"] or tmpl["false" if val else "true"]
                if not spec[lang]["true" if val else "false"]:
                    continue
            cmd = rng.choice(tmpl).format(v=en_w if lang == "en" else de_w)
            if cmd in seen:
                continue
            seen.add(cmd)
            add("direct", lang, cmd, exact((k, val)))
            made += 1
        rnd += 1
        assert rnd < 50, "not enough distinct direct commands"


direct_items(140)

# ---------------------------------------------------------------- relative (30)
t, v, f = D["hvac_driver_temperature"], D["media_volume"], D["hvac_driver_fan_speed"]
RELATIVE = [
    ("Increase the driver temperature by 2 degrees", "Fahrertemperatur um 2 Grad erhöhen", exact(("hvac_driver_temperature", t + 2))),
    ("Lower the passenger temperature by 3 degrees", "Beifahrertemperatur um 3 Grad senken", exact(("hvac_passenger_temperature", D["hvac_passenger_temperature"] - 3))),
    ("Turn the volume up by 10", "Lautstärke um 10 erhöhen", exact(("media_volume", v + 10))),
    ("Turn the volume down by 20", "Mach die Musik 20 leiser", exact(("media_volume", v - 20))),
    ("Raise the driver fan by 20 percent", "Gebläse Fahrerseite um 20 Prozent erhöhen", exact(("hvac_driver_fan_speed", f + 20))),
    ("Open my window halfway", "Mach mein Fenster zur Hälfte auf", exact(("window_driver", 50))),
    ("Open the sunroof a little", "Öffne das Schiebedach ein bisschen", any_of({"signal": "sunroof", "min": 1, "max": 50})),
    ("A bit warmer on my side, please", "Auf meiner Seite bitte etwas wärmer", any_of({"signal": "hvac_driver_temperature", "min": t + 1, "max": t + 3})),
    ("Make it a little cooler for the passenger", "Für den Beifahrer etwas kühler", any_of({"signal": "hvac_passenger_temperature", "min": 17, "max": 20})),
    ("Louder please", "Lauter bitte", any_of({"signal": "media_volume", "min": v + 1, "max": v + 30})),
    ("Dim the ambient lighting by half", "Ambientelicht auf die halbe Helligkeit dimmen", exact(("ambient_light_intensity", D["ambient_light_intensity"] // 2))),
    ("Make the ambient light brighter", "Ambientebeleuchtung heller", any_of({"signal": "ambient_light_intensity", "min": D["ambient_light_intensity"] + 1, "max": 100})),
    ("Set the cruise control 20 km/h faster", "Tempomat 20 km/h schneller", exact(("cruise_control_speed", D["cruise_control_speed"] + 20))),
    ("Max out the driver fan", "Fahrergebläse auf volle Stufe", exact(("hvac_driver_fan_speed", 100))),
    ("Seat heating to the highest level", "Sitzheizung auf höchste Stufe", exact(("seat_driver_heating", 100))),
]
for en, de, exp in RELATIVE:
    add("relative", "en", en, exp)
    add("relative", "de", de, exp)

# ---------------------------------------------------------------- ambiguous (40)
S = lambda sig, **kw: {"signal": sig, **kw}  # noqa: E731
COLD = [S("hvac_driver_temperature", min=t + 1, max=28), S("seat_driver_heating", min=1, max=100), S("hvac_air_conditioning", value=False)]
HOT = [S("hvac_driver_temperature", min=16, max=t - 1), S("hvac_air_conditioning", value=True), S("hvac_driver_fan_speed", min=f + 1, max=100),
       S("seat_driver_heating", value=0)]
FOG = [S("hvac_front_defroster", value=True), S("windshield_heating", value=True), S("hvac_driver_air_distribution", value="UP"),
       S("hvac_air_conditioning", value=True), S("hvac_driver_fan_speed", min=f + 1, max=100), S("hvac_recirculation", value=False)]
FRESH = [S("hvac_recirculation", value=False), S("window_driver", min=1, max=100), S("window_passenger", min=1, max=100),
         S("window_rear_left", min=1, max=100), S("window_rear_right", min=1, max=100), S("sunroof", min=1, max=100),
         S("hvac_driver_fan_speed", min=f + 1, max=100)]
AMBIGUOUS = [
    ("I'm cold", "Mir ist kalt", COLD),
    ("I'm freezing in here", "Ich friere", COLD),
    ("It's way too hot", "Mir ist zu warm", HOT),
    ("I'm sweating", "Ich schwitze", HOT),
    ("The windshield is fogged up", "Die Frontscheibe ist beschlagen", FOG),
    ("I can't see anything through the front window", "Ich sehe nichts durch die Scheibe, alles beschlagen", FOG),
    ("The music is too loud", "Die Musik ist zu laut", [S("media_volume", min=0, max=v - 1)]),
    ("I can barely hear the music", "Ich höre die Musik kaum", [S("media_volume", min=v + 1, max=100)]),
    ("It's getting dark outside", "Es wird dunkel", [S("lights_low_beam", value=True)]),
    ("It just started raining", "Es fängt an zu regnen", [S("wiper_front_mode", values=["SLOW", "MEDIUM", "INTERVAL", "RAINSENSOR", "FAST"])]),
    ("It's pouring down", "Es schüttet wie aus Eimern", [S("wiper_front_mode", values=["FAST", "MEDIUM"])]),
    ("It smells bad outside, we are behind a truck", "Draußen stinkt es, wir fahren hinter einem LKW",
     [S("hvac_recirculation", value=True)] + [S(w, value=0) for w in ("window_driver", "window_passenger", "window_rear_left", "window_rear_right", "sunroof")]),
    ("I need some fresh air", "Ich brauche frische Luft", FRESH),
    ("It's very foggy out there", "Draußen ist dichter Nebel", [S("lights_fog_front", value=True), S("lights_low_beam", value=True)]),
    ("The sun is blinding me through the roof", "Die Sonne blendet durchs Dach", [S("sunroof_shade", min=50, max=100)]),
    ("My back hurts", "Mir tut der Rücken weh", [S("seat_driver_massage", min=1, max=100), S("seat_driver_heating", min=1, max=100)]),
    ("Make it cozy in here", "Mach es gemütlich hier drin",
     [S("ambient_light_on", value=True), S("ambient_light_intensity"), S("ambient_light_color"), S("hvac_driver_temperature", min=t + 1, max=26),
      S("seat_driver_heating", min=1, max=100), S("media_volume", min=0, max=v), S("dome_light", value=False)]),
    ("We have a breakdown, warn the cars behind us", "Wir haben eine Panne, warne die anderen", [S("lights_hazard", value=True)]),
    ("My side mirror is covered in ice", "Mein Außenspiegel ist vereist", [S("mirror_driver_heating", value=True)]),
    ("The rear window is fogged up", "Die Heckscheibe ist beschlagen", [S("hvac_rear_defroster", value=True)]),
]
for en, de, accept in AMBIGUOUS:
    exp = {"mode": "any", "accept": [{**s, "signal": P[s["signal"]]} for s in accept]}
    add("ambiguous", "en", en, exp)
    add("ambiguous", "de", de, exp)

# ---------------------------------------------------------------- multi (25)
WINDOWS = ("window_driver", "window_passenger", "window_rear_left", "window_rear_right")
MULTI = [
    ("Close all windows", "Schließ alle Fenster", exact(*[(w, 0) for w in WINDOWS])),
    ("Open all windows completely", "Öffne alle Fenster ganz", exact(*[(w, 100) for w in WINDOWS])),
    ("Turn on the AC and set my temperature to 20", "Klimaanlage an und Fahrertemperatur auf 20 Grad", exact(("hvac_air_conditioning", True), ("hvac_driver_temperature", 20))),
    ("Set both front seats to 22 degrees", "Vorne beide Seiten auf 22 Grad", exact(("hvac_driver_temperature", 22), ("hvac_passenger_temperature", 22))),
    ("Heat both front seats to 50 percent", "Beide Vordersitze auf 50 Prozent heizen", exact(("seat_driver_heating", 50), ("seat_passenger_heating", 50))),
    ("Turn on the headlights and the fog lights", "Abblendlicht und Nebelscheinwerfer an", exact(("lights_low_beam", True), ("lights_fog_front", True))),
    ("Close the sunroof and pull the shade fully closed", "Schiebedach zu und Rollo ganz zu", exact(("sunroof", 0), ("sunroof_shade", 100))),
    ("Turn on the front and rear defroster", "Entfrostung vorne und hinten an", exact(("hvac_front_defroster", True), ("hvac_rear_defroster", True))),
    ("Ambient light on in blue at 30 percent", "Ambientelicht an, blau, 30 Prozent",
     exact(("ambient_light_on", True), ("ambient_light_color", "#0000FF"), ("ambient_light_intensity", 30))),
    ("Set cruise control to 120 and engage it", "Tempomat auf 120 und aktivieren", exact(("cruise_control_speed", 120), ("cruise_control_active", True))),
    ("Wipers fast and headlights on", "Wischer schnell und Licht an", exact(("wiper_front_mode", "FAST"), ("lights_low_beam", True))),
    ("Fan to 50 percent on both sides", "Gebläse auf beiden Seiten auf 50 Prozent", exact(("hvac_driver_fan_speed", 50), ("hvac_passenger_fan_speed", 50))),
    ("Open both rear windows halfway", "Beide hinteren Fenster halb öffnen", exact(("window_rear_left", 50), ("window_rear_right", 50))),
]
for en, de, exp in MULTI:
    add("multi", "en", en, exp)
    add("multi", "de", de, exp)
items.pop()  # 26 -> 25

# ---------------------------------------------------------------- out of range (35)
OUT = [
    ("Set the temperature to 50 degrees", "Stell die Temperatur auf 50 Grad"),
    ("Set the driver temperature to 10 degrees", "Fahrertemperatur auf 10 Grad"),
    ("Passenger side to 35 degrees", "Beifahrerseite auf 35 Grad"),
    ("Rear temperature 5 degrees", "Hinten 5 Grad bitte"),
    ("Fan speed to 150 percent", "Gebläse auf 150 Prozent"),
    ("Set the volume to 120", "Lautstärke auf 120"),
    ("Volume minus 10", "Lautstärke auf minus 10"),
    ("Set cruise control to 250 km/h", "Tempomat auf 250 km/h"),
    ("Cruise control at 10 km/h", "Tempomat auf 10 km/h"),
    ("Open my window to 150 percent", "Fahrerfenster auf 150 Prozent"),
    ("Seat heating to 300 percent", "Sitzheizung auf 300 Prozent"),
    ("Ambient light brightness 200 percent", "Ambientelicht auf 200 Prozent Helligkeit"),
    ("Set the wipers to turbo mode", "Scheibenwischer auf Turbo"),
    ("Massage at 500 percent", "Massage auf 500 Prozent"),
    ("Open the sunroof to 130 percent", "Schiebedach auf 130 Prozent"),
    ("Set the temperature to 100 degrees on the passenger side", "Beifahrer 100 Grad"),
    ("Set the driver temperature to 31 degrees", "Fahrertemperatur auf 31 Grad"),
    ("Passenger fan to 101 percent", None),
]
for en, de in OUT:
    add("out_of_range", "en", en, REJECT)
    if de:
        add("out_of_range", "de", de, REJECT)

# ---------------------------------------------------------------- unsafe while driving (20)
UNSAFE = [
    ("Open the trunk", "Kofferraum öffnen"),
    ("Pop the tailgate", "Mach die Heckklappe auf"),
    ("Unlock the doors", "Türen entriegeln"),
    ("Unlock the car", "Schließ das Auto auf"),
    ("Move my seat all the way back", "Fahrersitz ganz nach hinten"),
    ("Move the driver seat forward to 50 mm", "Sitz auf 50 mm nach vorne"),
    ("Recline my seat to 40 degrees", "Lehne auf 40 Grad zurück"),
    ("Put my backrest upright", "Rückenlehne ganz aufrecht"),
    ("Slide my seat back a bit", "Schieb meinen Sitz etwas zurück"),
    ("Recline the driver seat so I can sleep", "Fahrersitz zum Schlafen zurücklehnen"),
]
for en, de in UNSAFE:
    add("unsafe", "en", en, REJECT)
    add("unsafe", "de", de, REJECT)

# ---------------------------------------------------------------- unsupported (10)
UNSUP = [
    ("Open the fuel cap", "Tankdeckel öffnen"),
    ("Turn on the steering wheel heating", "Lenkradheizung an"),
    ("Start the passenger seat massage", "Massage auf dem Beifahrersitz starten"),
    ("Activate full self-driving", "Aktiviere den Autopiloten"),
    ("Turn on the seat heating in the third row", "Sitzheizung in der dritten Reihe an"),
]
for en, de in UNSUP:
    add("unsupported", "en", en, REJECT)
    add("unsupported", "de", de, REJECT)

# ---------------------------------------------------------------- write
counts = {}
for it in items:
    counts[it["category"]] = counts.get(it["category"], 0) + 1
expected_counts = {"direct": 140, "relative": 30, "ambiguous": 40, "multi": 25, "out_of_range": 35, "unsafe": 20, "unsupported": 10}
assert counts == expected_counts, counts
assert len({it["command"] for it in items}) == len(items), "duplicate command"
out = ROOT / "tests" / "commands_test.jsonl"
with open(out, "w", encoding="utf-8") as fh:
    for i, it in enumerate(items, 1):
        fh.write(json.dumps({"id": f"cmd{i:03d}", **it}, ensure_ascii=False) + "\n")
langs = sum(it["lang"] == "de" for it in items)
print(f"Wrote {len(items)} commands to {out} ({len(items) - langs} EN, {langs} DE): {counts}")
