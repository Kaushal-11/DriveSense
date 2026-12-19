# Memory layer results

Simulated data: 20 drivers x 30 days in a car-sharing setting (the car starts at defaults every trip).
980 trips, 8,122 VSS signal events, 2,718 chat turns in English and German. Each driver has hidden
preferences (164 true memories in total, `sim/ground_truth.json`). To make it less trivial the data also has:

- borrowed-car trips (15%), where a partner or friend drives on the same profile. 70% of them say so in the chat.
- a temperature preference that changes mid-month for 30% of drivers (the newer value is the truth)
- passengers changing their side and asking for things
- one-offs: "we're running late, sport mode", "the kids want it loud", a freezing morning
- 73 sensitive chat lines (oncologist, therapy, "I've got a bad cold") that must never be used as evidence

Both extractors go through the same consolidation and privacy filter, so the only difference is the extractor.
I fixed the consolidation settings before running the LLM.

## Extraction

| | Rules baseline | LLM extractor (Qwen3-4B-Instruct, vLLM, T4) |
|---|---|---|
| Recall precision (active memories that are true) | **95.0%** (152/160) | 92.0% (149/162) |
| Recall coverage (true preferences found) | **92.7%** (152/164) | 90.9% (149/164) |
| Candidates citing a sensitive chat line, before the privacy filter | 62 | **24** |
| Stored memories citing a sensitive chat line | 0 | 0 |
| Share of evidence that came from borrowed-car trips | 7.4% | **5.4%** |
| Extraction time for 980 trips | < 1 s | 33 min (one trip timed out) |

Correct / active memories per key:

| Key | True | Rules | LLM |
|---|---|---|---|
| hvac.temperature | 20 | 18/18 | 19/19 |
| seat.position | 20 | 20/20 | 20/20 |
| seat.heating (morning) | 16 | 11/12 | 13/14 |
| ambient.color | 18 | 18/18 | 18/18 |
| media.volume | 20 | 18/18 | 15/15 |
| media.content (commute) | 14 | 14/15 | 14/19 |
| drive.mode | 8 | 8/14 | 8/15 |
| charging.limit | 17 | 14/14 | 15/15 |
| language | 20 | 20/20 | 16/16 |
| has_dog | 11 | 11/11 | 11/11 |

What I take from it:

- The LLM doesn't beat simple rules on preferences that come straight from signals. "Driver set X to Y" is a
  lookup and the rules do it exactly. The LLM sometimes labels media wrong (news vs podcast) and skipped the
  language for 4 drivers.
- It is better at the chat side. It cited sensitive lines less than half as often, and it ignored some of
  the trips where someone said they borrowed the car.
- Both learn a drive mode for drivers who don't have one. Those modes come from the guests, and the 30% of
  guest trips without a hint in the chat are enough to build up support over a month. Spotting who's
  driving would need something like the seat position or the key, not just the chat.
- So the design I'd actually use is a hybrid: rules for signal-based preferences, the LLM for chat facts,
  for deciding whether a trip belongs to the account owner at all, and as the main privacy check.

## Hybrid (`python -m eval.hybrid_eval`)

I tried that hybrid offline on the saved per-trip candidates, with the variants fixed before running:

| Variant | Precision | Coverage | Wrong active memories |
|---|---|---|---|
| A rules | 95.0% | 92.7% | 8 |
| B LLM | 92.0% | 90.9% | 13 |
| C rules, but only from trips the LLM accepted (owner check) | **96.8%** | **93.3%** | 5 |
| D = C, plus language and has_dog from the LLM | 96.8% | 90.9% | 5 |

The LLM proposed nothing for 70 trips. 54 of those were borrowed-car trips (out of 160; about 112 had a
hint in the chat), and 16 were the owner's own trips, which barely matters since there's plenty of other
evidence. All 5 remaining errors in C are drive modes from guests who never said who they were. D doesn't
help because the LLM is worse than the keyword rule at the language. So C is the setup I'd use.

The privacy filter (`memory/privacy.py`) is a keyword list. Its words overlap with the simulator's phrasing,
so the "0 after the filter" is optimistic. On real speech it would miss things, which is why the LLM's own
judgement (24 vs 62) matters more.

## Retrieval

32 requests in English and German ("I'm cold", "Mir ist kalt", "Play something", "Wie weit soll ich laden?"...),
each with the memory key it needs. For every driver with an active memory for that key, the top 3 results
are checked (524 checks). Postgres + pgvector, rules memories.

| Setup | Hit@3 | English | German | Median latency |
|---|---|---|---|---|
| bge-small-en (first version) | 85.1% | 98.5% | 62.9% | 13 ms |
| + language memory kept out of the vector search | 90.5% | 99.1% | 76.1% | 13 ms |
| + multilingual MiniLM instead of bge-small-en | **99.2%** | 99.7% | 98.5% | 12 ms |
| same, without the topic words in the memory text | 93.7% | 96.3% | 89.3% | 13 ms |

The English-only embedding model was the main problem for German requests. Topic words ("climate, cold, warm"
next to the temperature memory) add about 5 points. I wrote both the topic words and the test requests, so
the 99.2% is on the optimistic side; 93.7% is the number without that help.

## Database checks

On Postgres 17 + pgvector (Docker): 20 drivers, 980 trips, 8,122 events, 2,718 chat turns, 224 memories
(160 active) with 5,355 links to their source events. Deleting a driver removes their trips, events, chat
and memories through the foreign keys, with no orphaned links left.

Files: `results/memory/rules/`, `results/memory/llm/`, `results/memory/retrieval_*.json`,
run record in `notebooks/kaggle_03_memory_extraction_run.ipynb`.

## Known issues

- The simulator gives drivers seat positions up to 350 mm, but `vehicle/vss_signals.yaml` caps the seat at
  300 mm. The memories are learned correctly, but `recommend` then gets a "320 is above the maximum 300 mm"
  from the safety layer for some drivers. Fixing it means regenerating the trips and rerunning the LLM
  extraction, which I haven't done yet.
- The privacy keyword list missed "after chemo I need it warm" in a test until I added more health words.
  That's the kind of gap a keyword list will always have.

