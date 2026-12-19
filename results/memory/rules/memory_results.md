### rules extractor

| Metric | Value |
|---|---|
| Recall precision (active memories that are true) | 95.0% (152/160) |
| Recall coverage (true preferences found) | 92.7% (152/164) |
| Memories citing a sensitive chat turn | 0 |

| Key | Active | Correct | True | Found |
|---|---|---|---|---|
| ambient.color | 18 | 18 | 18 | 18 |
| charging.limit | 14 | 14 | 17 | 14 |
| drive.mode | 14 | 8 | 8 | 8 |
| has_dog | 11 | 11 | 11 | 11 |
| hvac.temperature | 18 | 18 | 20 | 18 |
| language | 20 | 20 | 20 | 20 |
| media.content | 15 | 14 | 14 | 14 |
| media.volume | 18 | 18 | 20 | 18 |
| seat.heating | 12 | 11 | 16 | 11 |
| seat.position | 20 | 20 | 20 | 20 |

Wrong active memories (first 15):

- d03 drive.mode[None]=ECONOMY (conf 0.696, n=10)
- d04 seat.heating[morning]=60 (conf 0.759, n=5)
- d04 drive.mode[None]=SPORT (conf 0.968, n=13)
- d08 drive.mode[None]=ECONOMY (conf 0.633, n=5)
- d10 drive.mode[None]=ECONOMY (conf 0.723, n=6)
- d12 drive.mode[None]=SPORT (conf 0.921, n=11)
- d14 drive.mode[None]=SPORT (conf 0.91, n=10)
- d17 media.content[leisure]=news (conf 0.621, n=6)

980 trips, 6116 candidates, extraction took 0 s. Before the privacy filter, 62 candidates cited a sensitive chat turn.
