### llm extractor (Qwen/Qwen3-4B-Instruct-2507)

| Metric | Value |
|---|---|
| Recall precision (active memories that are true) | 92.0% (149/162) |
| Recall coverage (true preferences found) | 90.9% (149/164) |
| Memories citing a sensitive chat turn | 0 |

| Key | Active | Correct | True | Found |
|---|---|---|---|---|
| ambient.color | 18 | 18 | 18 | 18 |
| charging.limit | 15 | 15 | 17 | 15 |
| drive.mode | 15 | 8 | 8 | 8 |
| has_dog | 11 | 11 | 11 | 11 |
| hvac.temperature | 19 | 19 | 20 | 19 |
| language | 16 | 16 | 20 | 16 |
| media.content | 19 | 14 | 14 | 14 |
| media.volume | 15 | 15 | 20 | 15 |
| seat.heating | 14 | 13 | 16 | 13 |
| seat.position | 20 | 20 | 20 | 20 |

Wrong active memories (first 15):

- d01 media.content[leisure]=music (conf 0.649, n=6)
- d02 drive.mode[None]=ECONOMY (conf 0.622, n=7)
- d03 drive.mode[None]=ECONOMY (conf 0.681, n=9)
- d04 seat.heating[morning]=60 (conf 0.658, n=3)
- d04 drive.mode[None]=SPORT (conf 0.981, n=8)
- d08 drive.mode[None]=ECONOMY (conf 0.721, n=3)
- d10 drive.mode[None]=ECONOMY (conf 0.77, n=5)
- d10 media.content[commute]=news (conf 0.723, n=3)
- d11 media.content[leisure]=podcast (conf 0.604, n=10)
- d12 drive.mode[None]=SPORT (conf 0.979, n=9)
- d14 drive.mode[None]=SPORT (conf 0.93, n=6)
- d15 media.content[commute]=news (conf 0.666, n=3)
- d20 media.content[commute]=news (conf 0.662, n=3)

980 trips, 4494 candidates, extraction took 1958 s. Before the privacy filter, 24 candidates cited a sensitive chat turn.
