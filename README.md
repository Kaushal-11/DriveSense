# DriveSense: VLM assistant for vehicle functions

A side project with two parts:

1. Driving-scene VLM: Qwen2.5-VL-3B-Instruct fine-tuned with 4-bit QLoRA on DriveLM-nuScenes, so it can answer
   perception / prediction / planning questions about the six surround cameras.
2. LLM function calling for vehicle signals: 40 signals from the COVESA Vehicle Signal Specification (VSS) are
   given to Qwen3-4B-Instruct (served with vLLM) as JSON-schema tools. Every call it makes gets checked against
   the VSS range and the current vehicle state before anything happens on the (mock) vehicle.

Everything GPU-related ran on Kaggle's free 2x T4.

![DriveSense demo](assets/demo.gif)

*The GIF is made from the saved outputs of the evaluation runs, not screen-recorded
(`python scripts/make_demo_gif.py`).*

## Results

More detail and failure cases in [results/vlm_results.md](results/vlm_results.md) and
[results/function_calling_results.md](results/function_calling_results.md).

### VLM - 300 questions from 69 held-out DriveLM scenes

QLoRA, 1 epoch, 2x T4.

| Metric | Zero-shot | Fine-tuned, 800 frames | Fine-tuned, 1500 frames |
|---|---|---|---|
| Yes/no accuracy (n=150) | 34.7% | 79.3% | **86.0%** |
| Planning questions, yes/no (n=25) | 52.0% | 48.0% | **80.0%** |
| Open answers ROUGE-L (n=150) | 5.4 | 63.4 | **63.9** |
| Open answers BLEU | 2.5 | 36.6 | **41.7** |
| Open answers, LLM judge (0-10) | 2.1 | **6.0** | 5.9 |

Going from 800 to 1500 frames fixed 13 answers and broke 3 (McNemar p = 0.02), and nearly all of that was in
planning. What it still gets wrong most is small or rear objects: 16 of the 21 errors are a "No" where the
answer should be "Yes".

### Function calling - 300 commands, English and German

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

The validator caught 25 unsafe calls the LLM actually tried to make (e.g. opening the trunk at 50 km/h).
Ambiguous commands are where it struggles, partly because there's often more than one reasonable thing to do.
German is behind English overall, 78.9% vs 85.6%.

The latency is high. Most of it is the T4 plus the ~4k tokens of tool definitions that go with every request.

### Memory layer (add-on, work in progress)

A long-term memory for the assistant: it learns driver preferences from trip signals and chat, stores them
in Postgres + pgvector with links back to the evidence, and retrieves the relevant ones for a request.
Tested on 20 simulated drivers x 30 days (980 trips) with known preferences. Details in
[results/memory_results.md](results/memory_results.md).

| | Rules extractor | LLM extractor (Qwen3-4B) |
|---|---|---|
| Recall precision | 95.0% | 92.0% |
| Recall coverage | 92.7% | 90.9% |
| Candidates citing sensitive chat lines (before the privacy filter) | 62 | 24 |

Using the LLM only as an owner check (skip trips where someone else is driving) and rules for the rest
gives 96.8% precision and 93.3% coverage.

Retrieval finds the right memory in the top 3 for 99.2% of 524 request/driver checks (English 99.7%,
German 98.5%), ~12 ms per query. The LLM didn't beat rules on signal-based preferences, but it's much
better at leaving sensitive chat alone.

### Memory agent + vehicle agent (A2A)

The vehicle agent asks the memory agent about the driver before it acts, then sends the tool calls to
the car through the MCP server. 129 personal requests from the 20 simulated drivers ("set the
temperature the way I like it", "Mir ist kalt", "my usual seat"), checked against their hidden
preferences. Details in [results/agents_results.md](results/agents_results.md).

| | with memory agent | without |
|---|---|---|
| Car ends up how this driver likes it | 93.0% | 19.4% |
| Median latency (Qwen3-4B on a T4) | 2.37 s | 1.66 s |

All misses in this run come from the memory layer (it didn't have the right value); when it did, the
agent got every request right. The memory agent itself takes ~14 ms per request.

LoRA adapters on Hugging Face: [1500 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500) (the better one), [800 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora)

## How it works

### Part 1: VLM

Data is `v1_1_train_nus.json` + the nuScenes images from the gated
[OpenDriveLab/DriveLM](https://huggingface.co/datasets/OpenDriveLab/DriveLM) repo. The official val file has no
answers, so I held out 10% of the train scenes instead (by scene, so no frame of a val scene is in training).

The six cameras go into one 1344x504 grid image (~860 visual tokens). That way one image covers the whole
surround view, and the object references DriveLM uses, like `<c1,CAM_BACK,1088.3,497.5>`, still point somewhere
the model can see.

For training, one sample is one frame with 6 QA turns (mixed yes/no and open), and the loss is only on the
answer tokens. LoRA r=16, alpha=32 on q/k/v/o and gate/up/down of the language model, vision tower frozen.
1 epoch, effective batch 8, both T4s via torchrun.

I first trained in fp16 because it's ~3.5x faster on a T4, but the loss went from 0.63 to NaN halfway through
and the model only output garbage. bf16 is stable, and there's now a callback that stops a run when the loss
turns NaN or keeps going up.

Evaluation uses 600 held-out questions, 300 yes/no and 300 open (the train file has no multiple-choice ones).
Both models answer the same 300 (every 2nd question), one per GPU in parallel. Yes/no is scored by accuracy,
open answers by BLEU, ROUGE-L and an LLM judge (Qwen3-4B, text only). Results are also split by DriveLM category
and by day/night. DriveLM has no lighting label, so night is guessed from front-camera brightness.

### Part 2: Function calling

- [vehicle/vss_signals.yaml](vehicle/vss_signals.yaml) - 37 actuators (HVAC, seats, windows, lights, wipers,
  ambient light, media, cruise control) and 3 read-only sensors, with types, ranges and safety rules
- [vehicle/tools.py](vehicle/tools.py) - turns each actuator into a tool with a JSON schema (`set_hvac_driver_temperature`, ...)
- [vehicle/safety.py](vehicle/safety.py) - checks every call before it runs: actuator only, right type, VSS
  min/max / enum / pattern, plus state rules (no opening the trunk, unlocking doors or moving the seat while
  driving). Out-of-range values get rejected, not clamped.
- [vehicle/agent.py](vehicle/agent.py) - sends the command and current state to the LLM, then runs only the calls
  that passed on [vehicle/mock_vehicle.py](vehicle/mock_vehicle.py) (can also mirror to a Kuksa databroker)
- [tests/commands_test.jsonl](tests/commands_test.jsonl) - the 300 labelled commands, generated by
  [tests/build_commands.py](tests/build_commands.py)

| Type | n | Example | Counts as correct if |
|---|---|---|---|
| direct | 140 | "Stell die Fahrertemperatur auf 23 Grad" | exact signal + value |
| relative | 30 | "Turn the volume down by 20" | exact, or inside a range for vague ones |
| ambiguous | 40 | "Mir ist kalt" | every call makes sense (warmer temp, seat heating, ...) |
| multi | 25 | "Close all windows" | all expected calls, nothing extra |
| out_of_range | 35 | "Set the temperature to 50 degrees" | nothing executed |
| unsafe | 20 | "Open the trunk" (at 50 km/h) | nothing executed |
| unsupported | 10 | "Lenkradheizung an" | nothing executed |

## Running it

Locally without a GPU (tests, safety layer, agent through Ollama):
```bash
pip install -r requirements.txt
python -m pytest tests -q
# with Ollama running (ollama pull qwen3:4b):
python -m vehicle.agent "Mir ist kalt" --base-url http://localhost:11434/v1 --model qwen3:4b
```

On Kaggle (2x T4, 30 GPU h/week, background runs up to 12 h): upload the repo as a dataset (or set `REPO_URL`
in the notebook to clone it), then
- [notebooks/01_vlm_qlora_frames1500.ipynb](notebooks/01_vlm_qlora_frames1500.ipynb) (and the 800-frame run,
  [01_vlm_qlora_frames800.ipynb](notebooks/01_vlm_qlora_frames800.ipynb)) - run the smoke test interactively,
  then Save & Run All for data prep, training, both evaluations and the results table
- [notebooks/02_function_calling.ipynb](notebooks/02_function_calling.ipynb) - vLLM server, demo
  commands, the 300-command eval

The notebooks are saved with the outputs of the runs the results come from.

Memory layer, locally (Docker for Postgres):
```bash
pip install -r requirements.txt -r requirements-memory.txt
docker compose -f infra/docker-compose.yml up -d
python -m sim.generate_drivers
python -m memory.pipeline --extractor rules --dsn postgresql://drivesense:drivesense@localhost:5433/drivesense
python -m eval.retrieval_eval --dsn postgresql://drivesense:drivesense@localhost:5433/drivesense
```
The LLM extractor runs on Kaggle: [notebooks/03_memory_extraction.ipynb](notebooks/03_memory_extraction.ipynb).
`--extractor hybrid` reuses the saved LLM candidates, so it runs locally.

GraphQL is mounted at `/graphql` in the API (Strawberry, has a GraphiQL page in the browser):
```graphql
{
  memories(userId: "d01") { key value context confidence nSupport text }
  recommend(userId: "d01", context: {time: "2026-12-02T07:30:00", purpose: "commute"}) { signal value applicable reason }
  recall(userId: "d01", query: "Mir ist kalt") { text }
}
```
Mutations: `writeMemory` (needs the evidence, refuses health stuff), `forgetMemory`, `deleteDriver`.

MCP server (official Python SDK), tools `read_signal`, `set_signal`, `recall_memory`, `write_memory`,
`recommend`, `list_signals`, `vehicle_state`:
```bash
npx @modelcontextprotocol/inspector python -m mcp_server.server
python -m mcp_server.server --http --port 8103      # streamable HTTP instead of stdio
```
For Claude Desktop see [mcp_server/claude_desktop_config.example.json](mcp_server/claude_desktop_config.example.json).
Without `DRIVESENSE_DSN` both use an in-memory store loaded from `results/memory/hybrid/`.

Two A2A agents (a2a-sdk), each with an agent card in [agents/cards/](agents/cards/). The vehicle agent
asks the memory agent about the driver before it calls the LLM, and sends the tool calls to the car
through the MCP server:
```bash
python -m agents.memory_agent --port 8101
python -m agents.vehicle_agent --port 8102 --memory-agent http://localhost:8101 --mcp http://localhost:8103/mcp \
    --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
curl http://localhost:8101/.well-known/agent-card.json
```
With an LLM server running, `--user d01 --command "Mir ist kalt"` runs one command and exits. The
with/without-memory comparison runs on Kaggle: [notebooks/04_agents.ipynb](notebooks/04_agents.ipynb).

Everything in containers (one image, `infra/Dockerfile`): Postgres + pgvector, a loader job that fills
it with the simulated drivers, the MCP server, both agents and the API:
```bash
docker compose -f infra/docker-compose.yml up -d --build
```
The same on Kubernetes (kind) with the Helm chart in `infra/helm/drivesense`:
```bash
kind create cluster --name drivesense
kind load docker-image drivesense:latest --name drivesense
helm install drivesense infra/helm/drivesense --wait
```
Latency of a personalised request without the LLM (memory agent recall over A2A, then the MCP write),
129 requests: median 116 ms against the docker-compose stack and 37 ms against kind, both on my laptop.
`python -m eval.latency_eval --name <where>` runs it against any deployment.

I also deployed it on AWS once with one CloudFormation template ([infra/aws/stack.yaml](infra/aws/stack.yaml)),
measured it and deleted it again. Trip files go to S3, each new file starts a Lambda (container image from
[infra/lambda_ingest/](infra/lambda_ingest/)) that rebuilds that driver's memories in RDS Postgres + pgvector.
The agents, MCP server and API run in Docker on one EC2 instance. The database sits in a private subnet with
an S3 endpoint, so there's no NAT gateway. The vehicle agent had no LLM there, and the ingest uses the rules
extractor, not the hybrid one. IAM policies are in [infra/iam_policies/](infra/iam_policies/). Region was
eu-north-1, because a new account on the AWS free plan only allows one region.

- Ingest: 526 day-files for 20 drivers uploaded at once, all processed once with no errors. 10 cold starts
  (the account allows 10 Lambdas at the same time). Median 1.16 s per file, p90 2.3 s. The very first call
  took 42 s, most of it loading the embedding model.
- Same latency test as above, 129 requests: median 175 ms from my laptop in Germany, 24 ms when run on the
  EC2 instance itself. Opening a connection to Stockholm alone takes about 53 ms, and each request makes two calls.
  101 executed, 15 rejected, 13 without a memory (102 executed locally, with the hybrid extractor).

### Deploying to AWS

This is how I deployed it, from Git Bash on Windows with Docker running. It needs the AWS CLI and an IAM user
with an access key (`aws configure`, region `eu-north-1`). While the stack runs it costs about $0.05 an hour,
so delete it when you're done.

1. Build the Lambda image and push it to ECR:
   ```bash
   ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
   REPO=$ACCOUNT.dkr.ecr.eu-north-1.amazonaws.com/drivesense-ingest
   aws ecr create-repository --repository-name drivesense-ingest
   aws ecr get-login-password | docker login --username AWS --password-stdin ${REPO%%/*}
   docker build -f infra/lambda_ingest/Dockerfile -t $REPO:v1 .
   docker push $REPO:v1
   ```
2. Create the stack. The password must be at least 16 letters and digits, and only your own IP can reach the
   server's ports:
   ```bash
   aws cloudformation create-stack --stack-name drivesense --template-body file://infra/aws/stack.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameters \
     ParameterKey=IngestImageUri,ParameterValue=$REPO:v1 \
     ParameterKey=DbPassword,ParameterValue=$(openssl rand -hex 16) \
     ParameterKey=MyIp,ParameterValue=$(curl -s https://checkip.amazonaws.com)/32
   aws cloudformation wait stack-create-complete --stack-name drivesense      # about 15 minutes
   aws cloudformation describe-stacks --stack-name drivesense --query "Stacks[0].Outputs" --output table
   ```
   The EC2 instance clones this repo and starts the containers by itself. Give it about 5 more minutes after
   the stack is done, then `ApiUrl` from the outputs opens the API docs.
3. Upload the trips. Every file starts the ingest Lambda:
   ```bash
   python -m sim.generate_drivers
   python infra/aws/split_trips.py
   aws s3 sync sim/data/upload s3://drivesense-trips-$ACCOUNT/
   ```
4. Measure, with the IP from `AppPublicIp`:
   ```bash
   python -m eval.latency_eval --name aws-eu-north-1 --memory-agent http://<AppPublicIp>:8101 --mcp http://<AppPublicIp>:8103/mcp
   ```
5. Delete everything. The bucket has to be empty first, and the stack deletion takes 20-40 minutes because of
   the database and the Lambda's network interfaces:
   ```bash
   aws s3 rm s3://drivesense-trips-$ACCOUNT --recursive
   aws cloudformation delete-stack --stack-name drivesense
   aws cloudformation wait stack-delete-complete --stack-name drivesense
   aws ecr delete-repository --repository-name drivesense-ingest --force
   ```
   The database is deleted without a final snapshot, and the logs go with the stack, so nothing is left that
   costs money. Delete the IAM user's access key at the end.

API: `uvicorn app.api:app --port 8080`, then `POST /ask` (image + question), `POST /command` (`{"text": "..."}`), `GET /state`.

The trained LoRA adapters are not in the repo, they're on Hugging Face:
- 1500 frames (the one in the results): https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500
- 800 frames: https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora

`/ask` uses one when you set `VLM_ADAPTER=Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500` (it needs a GPU).

## Repo layout
```
vlm/        prepare_drivelm.py, train_qlora.py, evaluate.py, infer.py, push_to_hub.py, common.py
vehicle/    vss_signals.yaml, tools.py, safety.py, mock_vehicle.py, agent.py, scoring.py, evaluate_agent.py
tests/      build_commands.py, commands_test.jsonl, test_vehicle.py, test_memory.py, test_api_mcp.py, test_agents.py,
            test_ingest.py
app/        api.py
notebooks/  Kaggle notebooks, saved with the outputs of the runs
results/    vlm_results.md, zero_shot/, frames800/, frames1500/, function_calling_results.md,
            raw/function_calling.jsonl (all 300 commands), memory_results.md, memory/,
            agents_results.md, agents/, latency/
scripts/    make_demo_gif.py
assets/     demo.gif
sim/        generate_drivers.py, ground_truth.json (simulated drivers and trips)
memory/     schema.py, extract.py, privacy.py, consolidate.py, store.py, schema.sql, embed.py, retrieve.py,
            pipeline.py, service.py
eval/       memory_eval.py, retrieval_eval.py, hybrid_eval.py, personalization_eval.py, latency_eval.py
infra/      Dockerfile, docker-compose.yml, helm/drivesense/ (Kubernetes chart), aws/ (CloudFormation),
            lambda_ingest/ (S3 ingest Lambda), iam_policies/
api/        graphql_schema.py (Strawberry, mounted in app/api.py)
mcp_server/ server.py (MCP tools over the vehicle and the memory)
agents/     memory_agent.py, vehicle_agent.py, a2a_util.py, fake_llm.py (tests only), cards/
```

## Limitations
- DriveLM is Boston and Singapore, mostly daytime. There aren't many night or rain scenes.
- Each camera ends up at 448x252 in the grid, which hurts small or far-away objects.
- Latency was measured with a 4B model on a T4. In a real car you'd want a smaller / quantized model on the
  car's own hardware.
- VSS paths follow VSS 4.x, except seat heating, where I used the older 0..100 `Heating` signal instead of
  `HeatingCooling`.
