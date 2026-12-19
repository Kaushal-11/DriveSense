### hybrid extractor

| Metric | Value |
|---|---|
| Recall precision (active memories that are true) | 96.8% (153/158) |
| Recall coverage (true preferences found) | 93.3% (153/164) |
| Memories citing a sensitive chat turn | 0 |

| Key | Active | Correct | True | Found |
|---|---|---|---|---|
| ambient.color | 18 | 18 | 18 | 18 |
| charging.limit | 14 | 14 | 17 | 14 |
| drive.mode | 13 | 8 | 8 | 8 |
| has_dog | 11 | 11 | 11 | 11 |
| hvac.temperature | 18 | 18 | 20 | 18 |
| language | 20 | 20 | 20 | 20 |
| media.content | 14 | 14 | 14 | 14 |
| media.volume | 19 | 19 | 20 | 19 |
| seat.heating | 11 | 11 | 16 | 11 |
| seat.position | 20 | 20 | 20 | 20 |

Wrong active memories (first 15):

- d03 drive.mode[None]=ECONOMY (conf 0.613, n=9)
- d04 drive.mode[None]=SPORT (conf 0.88, n=8)
- d10 drive.mode[None]=ECONOMY (conf 0.631, n=5)
- d12 drive.mode[None]=SPORT (conf 0.888, n=9)
- d14 drive.mode[None]=SPORT (conf 0.791, n=6)

980 trips, 5671 candidates, extraction took 0 s. Before the privacy filter, 62 candidates cited a sensitive chat turn.
