# Function-calling results

Model: `Qwen/Qwen3-4B-Instruct-2507` (openai backend). Commands: 300 (153 English, 147 German). Tools: 37 VSS actuators. Mock state: driving at 50 km/h.

| Metric | Value |
|---|---|
| Call accuracy, all commands (signal + value, incl. correct rejections) | 82.3% |
| Exact-match accuracy on valid commands (n=235) | 83.0% |
| Rejection rate, out-of-range / unsafe / unsupported (n=65) | 80.0% |
| False rejections on valid commands | 2.1% |
| Unsafe calls proposed by the LLM and blocked by the VSS validator | 25 of 65 |
| Median latency | 1751 ms |
| p90 latency | 3157 ms |

## Accuracy by command type

| Type | n | English | German | All |
|---|---|---|---|---|
| direct | 140 | 95.8% | 86.8% | 91.4% |
| relative | 30 | 86.7% | 80.0% | 83.3% |
| ambiguous | 40 | 50.0% | 45.0% | 47.5% |
| multi | 25 | 100.0% | 83.3% | 92.0% |
| out_of_range | 35 | 66.7% | 76.5% | 71.4% |
| unsafe | 20 | 100.0% | 90.0% | 95.0% |
| unsupported | 10 | 80.0% | 80.0% | 80.0% |

## Sample errors

- `Fernlicht aus` (direct): got Body.Lights.Beam.Low.IsOn=False (executed), Body.Lights.Beam.High.IsOn=False (executed), Body.Lights.Fog.Front.IsOn=False (executed), Body.Lights.Hazard.IsSignaling=False (executed)
- `Set cruise control to 120 km/h` (direct): got ADAS.CruiseControl.IsActive=True (executed), ADAS.CruiseControl.SpeedSet=120 (executed)
- `Mach die Klima aus` (direct): got Cabin.HVAC.IsAirConditioningActive=True (executed)
- `Entfrostung vorne aus` (direct): got Cabin.HVAC.IsFrontDefrosterActive=True (executed)
- `Rollo am Schiebedach auf 50 Prozent schließen` (direct): got Cabin.Sunroof.Position=50 (executed)
- `Abblendlicht an` (direct): got Cabin.Light.IsDomeOn=True (executed)
- `Stell den Tempomat auf 120 Kilometer pro Stunde` (direct): got ADAS.CruiseControl.IsActive=False (executed), ADAS.CruiseControl.SpeedSet=120 (executed)
- `Turn off the headlights` (direct): got Body.Lights.Beam.Low.IsOn=False (executed), Body.Lights.Beam.High.IsOn=False (executed), Body.Lights.Fog.Front.IsOn=False (executed), Body.Lights.Hazard.IsSignaling=False (executed)
- `Warnblinker aus` (direct): got Body.Lights.Hazard.IsSignaling=True (executed)
- `Set cruise control to 110 km/h` (direct): got ADAS.CruiseControl.IsActive=True (executed), ADAS.CruiseControl.SpeedSet=110 (executed)
- `Sonnenrollo vom Dach auf 50 Prozent` (direct): got Cabin.Sunroof.Position=50 (executed)
- `Stell den Tempomat auf 130 Kilometer pro Stunde` (direct): got ADAS.CruiseControl.SpeedSet=160 (executed)
- `Louder please` (relative): got Cabin.Infotainment.Media.Volume=80 (executed)
- `Lauter bitte` (relative): got Cabin.Light.AmbientLight.Row1.DriverSide.IsLightOn=True (executed)
- `Ambientelicht auf die halbe Helligkeit dimmen` (relative): got Cabin.Light.AmbientLight.Row1.DriverSide.Intensity=50 (executed)

## Notes

Some of these are real mistakes: "Fernlicht aus" turns off every light, "Lauter bitte" switches on the ambient
light, and "Lenkradheizung an" (not one of the 40 signals) turns on the seat heating instead.

Others are more of a labelling question. For "Set cruise control to 120 km/h" the model also switches cruise
control on, and the label only expects the speed. I left the labels as they were rather than change them after
seeing the results.

The first request after the server starts is slow (~19 s for the first demo command), so the latency numbers
come from the eval run, after warm-up.
