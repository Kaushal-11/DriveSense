# DriveSense: VLM assistant for vehicle functions

Two parts:

1. **Driving-scene VLM.** Qwen2.5-VL-3B-Instruct fine-tuned with 4-bit QLoRA on DriveLM-nuScenes
   (perception, prediction, planning and behavior questions about the six surround cameras).
2. **LLM function calling for vehicle signals.** 40 signals from the COVESA Vehicle Signal Specification
   (VSS), exposed as JSON-schema tools to Qwen3-4B-Instruct served with vLLM. Every call is checked against
   the VSS range and vehicle state before it touches the (mock) vehicle.

All training and GPU inference run on free Kaggle GPUs (2x T4, 16 GB each).

![DriveSense demo](assets/demo.gif)

*Recorded outputs from the evaluation runs: held-out DriveLM scenes answered by the zero-shot and fine-tuned VLM,
then vehicle commands going through the LLM and the VSS safety check. Rebuild with `python scripts/make_demo_gif.py`.*

## Results

Details, failure cases and caveats: [results/vlm_results.md](results/vlm_results.md) and
[results/function_calling_results.md](results/function_calling_results.md).

**VLM, 300 questions from 69 held-out DriveLM scenes** (QLoRA, 1 epoch, 2x T4)

| Metric | Zero-shot | Fine-tuned, 800 frames | Fine-tuned, 1500 frames |
|---|---|---|---|
| Yes/no accuracy (n=150) | 34.7% | 79.3% | **86.0%** |
| Planning questions, yes/no (n=25) | 52.0% | 48.0% | **80.0%** |
| Open answers ROUGE-L (n=150) | 5.4 | 63.4 | **63.9** |
| Open answers BLEU | 2.5 | 36.6 | **41.7** |
| Open answers, LLM judge (0-10) | 2.1 | **6.0** | 5.9 |

Doubling the training data (800 to 1500 frames) fixed 13 answers and broke 3 (McNemar p = 0.02), almost all in
planning. Main remaining failure: missed small or rear objects (16 of 21 errors are false "No").

**Function calling, 300 commands (EN/DE)**

| Metric | Value |
|---|---|
| Call accuracy, all 300 commands (signal + value, incl. correct rejections) | 82.3% |
| Exact-match accuracy on valid commands (n=235) | 83.0% |
| Rejection rate, out-of-range / unsafe / unsupported (n=65) | 80.0% |
| Unsafe calls proposed by the LLM and blocked by the VSS validator | 25 |
| False rejections on valid commands | 2.1% |
| Median latency (Qwen3-4B, vLLM, one T4) | 1.75 s |

| Command type | n | English | German |
|---|---|---|---|
| direct | 140 | 95.8% | 86.8% |
| relative ("warmer", "lauter") | 30 | 86.7% | 80.0% |
| ambiguous ("mir ist kalt") | 40 | 50.0% | 45.0% |
| multi-action | 25 | 100.0% | 83.3% |
| out of range | 35 | 66.7% | 76.5% |
| unsafe while driving | 20 | 100.0% | 90.0% |
| unsupported | 10 | 80.0% | 80.0% |

The VSS validator blocked 25 unsafe calls that the LLM proposed, such as opening the trunk at 50 km/h. Ambiguous
commands are the weak spot: there is often more than one reasonable action, and German commands score
78.9% against 85.6% for English.

LoRA adapters: [1500 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500) (best) · [800 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora)

## How it works

### Part 1: VLM
- **Data.** `v1_1_train_nus.json` + nuScenes images from the gated
  [OpenDriveLab/DriveLM](https://huggingface.co/datasets/OpenDriveLab/DriveLM) repo. The official val file has no
  answers, so 10% of train **scenes** are held out (no frame of a val scene is seen in training).
- **Input.** The six cameras are packed into one 1344x504 grid (about 860 visual tokens), so one image covers the
  surround view and object references like `<c1,CAM_BACK,1088.3,497.5>` stay meaningful.
- **Training.** One sample = one frame with 6 QA turns, balanced over yes/no and open questions.
  Only answer tokens are supervised. LoRA r=16, alpha=32 on q/k/v/o + gate/up/down of the language model;
  the vision tower stays frozen. 1 epoch, effective batch 8, data-parallel on 2 T4s (torchrun).
  Trained in bf16: an fp16 run was 3.5x faster on the T4 but overflowed halfway (loss went from 0.63 to NaN),
  so a callback now stops any run whose loss turns NaN or keeps rising.
- **Evaluation.** 600 held-out questions: 300 yes/no and 300 open (DriveLM's train file has no multiple-choice
  items). Zero-shot and fine-tuned models both answer the same 300 (every 2nd question, run in parallel on the two
  GPUs). Accuracy on yes/no; BLEU, ROUGE-L and an LLM judge (Qwen3-4B, text only) on open answers; breakdowns by DriveLM category
  and day/night (night estimated from front-camera brightness, since DriveLM has no lighting label).

### Part 2: Function calling
- [vehicle/vss_signals.yaml](vehicle/vss_signals.yaml): 37 actuators (HVAC, seats, windows, lights, wipers,
  ambient light, media, cruise control) and 3 read-only sensors, with types, ranges and safety rules.
- [vehicle/tools.py](vehicle/tools.py) turns each actuator into a tool with a JSON schema (`set_hvac_driver_temperature`, ...).
- [vehicle/safety.py](vehicle/safety.py) validates every proposed call: actuator only, correct type, VSS min/max /
  enum / pattern, and state rules (no trunk opening, door unlocking or seat moves while driving).
  Out-of-range values are **rejected, not clamped**.
- [vehicle/agent.py](vehicle/agent.py) sends the command plus current state to the LLM, then executes only validated calls
  on [vehicle/mock_vehicle.py](vehicle/mock_vehicle.py) (optionally mirrored to a Kuksa databroker).
- [tests/commands_test.jsonl](tests/commands_test.jsonl): 300 labelled commands, built by
  [tests/build_commands.py](tests/build_commands.py):

| Type | n | Example | Passes if |
|---|---|---|---|
| direct | 140 | "Stell die Fahrertemperatur auf 23 Grad" | exact signal + value |
| relative | 30 | "Turn the volume down by 20" | exact, or within a range for vague ones |
| ambiguous | 40 | "Mir ist kalt" | every call is a sensible adjustment (warmer temp, seat heating, ...) |
| multi | 25 | "Close all windows" | all expected calls, nothing extra |
| out_of_range | 35 | "Set the temperature to 50 degrees" | nothing executed |
| unsafe | 20 | "Open the trunk" (at 50 km/h) | nothing executed |
| unsupported | 10 | "Lenkradheizung an" | nothing executed |

## Run it

**Local, no GPU** (tests, safety layer, agent via Ollama):
```bash
pip install -r requirements.txt
python -m pytest tests -q
# optional, with Ollama running `ollama pull qwen3:4b`:
python -m vehicle.agent "Mir ist kalt" --base-url http://localhost:11434/v1 --model qwen3:4b
```

**Kaggle (GPU work: 2x T4, 30 GPU h/week, 12 h background runs):** upload this folder as a Kaggle
dataset (or push it to GitHub and set `REPO_URL`), then run
- [notebooks/kaggle_01_vlm_qlora.ipynb](notebooks/kaggle_01_vlm_qlora.ipynb): smoke test interactively, then *Save & Run All* for data prep, training (both GPUs via torchrun), zero-shot and fine-tuned evaluation and the results table
- [notebooks/kaggle_02_function_calling.ipynb](notebooks/kaggle_02_function_calling.ipynb): vLLM server, demo, 300-command evaluation

**API:** `uvicorn app.api:app --port 8080` with `POST /ask` (image + question), `POST /command` (`{"text": "..."}`), `GET /state`.

## Repo layout
```
vlm/        prepare_drivelm.py, train_qlora.py, evaluate.py, infer.py, push_to_hub.py, common.py
vehicle/    vss_signals.yaml, tools.py, safety.py, mock_vehicle.py, agent.py, scoring.py, evaluate_agent.py
tests/      build_commands.py, commands_test.jsonl, test_vehicle.py
app/        api.py
notebooks/  Kaggle notebooks (generated by build_notebooks.py)
results/    vlm_results.md (summary), zero_shot/ and frames800/, frames1500/ per run, function_calling_results.md,
            raw/function_calling.jsonl (all 300 commands)
scripts/    make_demo_gif.py (builds assets/demo.gif from the recorded outputs)
assets/     demo.gif
```

## Limitations
- DriveLM covers Boston and Singapore daytime-heavy driving; night and rain scenes are few.
- The camera grid downsamples each camera to 448x252, which hurts small or distant objects.
- Latency is measured on a T4 with a 4B model; an in-car deployment would use a smaller or quantized model on automotive hardware.
- VSS paths follow VSS 4.x; seat heating uses the older 0..100 `Heating` signal instead of `HeatingCooling`.
