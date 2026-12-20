# Memory agent + vehicle agent (A2A)

Two A2A agents. The vehicle agent gets a driver's command, asks the memory agent what it knows about
that driver, lets Qwen3-4B (vLLM, Kaggle T4) pick the tool calls, and sends them to the car through the
MCP server, which checks every value against the VSS limits.

Run: [notebooks/kaggle_04_agents_run.ipynb](../notebooks/kaggle_04_agents_run.ipynb). Raw rows for
every request in [agents/personalization_llm_rows.jsonl](agents/personalization_llm_rows.jsonl).

## Test

129 personal requests from the 20 simulated drivers, each in the driver's own language (64 German,
65 English). Things like "set the temperature the way I like it", "Mir ist kalt", "move my seat to my
usual position", "Stell das Ambientelicht auf meine Farbe". Before each request I set the car to a
value far away from the driver's real preference, and afterwards I compare the car state with the
hidden ground truth from the simulator (within 0.5 °C, 10 mm, 10 % or 5 %, colour exact).

Same requests twice: once with the memory agent, once without it (same LLM, same prompt, just no
memories). The memories are the hybrid ones from the memory layer.

5 seat requests are left out because the simulator gave those drivers a seat position above the VSS
maximum of 300 mm (a simulator bug, see memory_results.md).

## Results

| Request | n | with memory agent | without |
|---|---|---|---|
| ambient colour | 18 | 100% | 0% |
| usual seat position | 15 | 100% | 0% |
| usual volume | 20 | 95.0% | 0% |
| "the way I like it" (temperature) | 20 | 90.0% | 0% |
| "I'm cold" | 20 | 95.0% | 55.0% |
| "I'm too warm" | 20 | 100% | 50.0% |
| morning seat heating | 16 | 68.8% | 25.0% |
| all | 129 | 93.0% | 19.4% |

German 95.3%, English 90.8% with the memory agent.

The memory agent had the right value for 90.7% of the requests, and in those cases the vehicle agent
got all of them right. So every miss in this run is a memory miss, not an LLM miss: mostly drivers
who keep seat heating at 30% in the morning (the memory layer didn't pick up those low values) and
the drivers whose temperature preference changed during the month.

Without memory the agent still does something reasonable for "I'm cold" (a few degrees warmer), which
is why that row isn't at 0%. For "the way I like it" it has nothing to go on.

## Latency

Median per request with the memory agent: 2.37 s, of which the memory agent is 14 ms and the LLM
call 2.35 s. Without the memory agent: 1.66 s (the prompt is shorter and more requests end with no
tool call at all).

The first run was much slower, 14.0 s median. Back then the car state and the memories were in the
system prompt, so every request started with different text, and `max_tokens` was 512. For the
second run I moved the state and memories into the user message so the system prompt and the 40
tool definitions are the same every time, and set `max_tokens` to 256. vLLM didn't report cached
token counts, and the first run didn't log tokens, so I can't say how much of the drop came from
which change. In the second run the median request generated 24 tokens and none hit the limit.

The prompt is still ~5.3k tokens, almost all of it tool definitions. That's the main cost on a T4.

## What else showed up

- The first run with the old prompt reached 86.8% with memory (18.6% without). Some of those misses
  were the LLM ignoring a memory it had been given. With the memories next to the command that
  disappeared.
- 16 of 129 requests also changed something nobody asked for, mostly the passenger or rear
  temperature and the AC on temperature requests, and a few times the ambient colour from memory on
  "the way I like it". The scoring only looks at the requested signal, so this doesn't show in the
  accuracy, but in a real car it would be annoying.
- 9 calls went to a tool that doesn't exist (`set_hvac_driver_heating`), all rejected by the agent.
- In the first run the LLM twice sent 19.5 and 23.5 °C. The HVAC signal is int16 in VSS, so the safety
  layer refused and the car didn't change. A memory with half degrees should probably be rounded
  before it goes into the prompt.
