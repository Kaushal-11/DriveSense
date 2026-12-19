"""Generate the Kaggle notebooks. Run: python notebooks/build_notebooks.py

Kaggle: 2x T4, 30 GPU h/week, 12 h per session. Long work runs as a background
"Save & Run All" version; everything in /kaggle/working becomes that version's output.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent


def nb(cells: list[tuple[str, str]]) -> dict:
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {
        "cells": out,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 4,
    }


SETUP = r'''
import os, glob, shutil, subprocess, torch
W = '/kaggle/working'
RUN_TYPE = os.environ.get('KAGGLE_KERNEL_RUN_TYPE', 'Interactive')
INTERACTIVE = RUN_TYPE == 'Interactive'
N_GPU = torch.cuda.device_count()
print(f'Run type: {RUN_TYPE} | GPUs: {N_GPU}')

def find(pattern):
    """First match anywhere under the attached inputs (dataset paths differ between accounts)."""
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True))
    return hits[0] if hits else None

# Code: from GitHub (set REPO_URL) or from the uploaded 'drivesense-code' dataset.
REPO_URL = ''   # e.g. 'https://github.com/<you>/drivesense.git' (public repo)
CODE = f'{W}/drivesense'
if REPO_URL:
    !rm -rf $CODE && git clone -q $REPO_URL $CODE
else:
    src = find('vlm/common.py')
    assert src, 'Code not found: Add Input -> your drivesense-code dataset'
    shutil.copytree(os.path.dirname(os.path.dirname(src)), CODE, dirs_exist_ok=True)
os.chdir(CODE)
os.environ['PYTHONPATH'] = CODE   # `python -m vlm...` / `vehicle...` work from any folder
print('Code folder:', CODE)
'''

PIP = r'''
!pip install -q -r requirements-gpu.txt
from kaggle_secrets import UserSecretsClient
try:
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN loaded')
except Exception as e:
    print('HF_TOKEN secret not attached (Add-ons -> Secrets):', e)
'''

VLM = [
    ("markdown", """
# DriveSense Part 1: QLoRA fine-tuning of Qwen2.5-VL-3B on DriveLM-nuScenes (Kaggle)

**Notebook settings (right panel):** Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified Kaggle
account), Add-ons → Secrets → attach `HF_TOKEN`. Input: your `drivesense-code` dataset.

**How to run**
1. *Interactive* (Run All while editing): setup, data preparation and the 5-minute smoke test.
   Training does **not** start here. Read the speed line, set `FRAMES`, then stop the session.
2. *Background*: **Save Version → Save & Run All (Commit)**. Runs everything (data, training on both GPUs,
   zero-shot and fine-tuned evaluation, report) for up to 12 h, even with the browser closed.
   Results appear in the version's **Output** tab.

Attach an earlier version's output as an input to reuse its prepared data (`processed.tar`) and zero-shot
answers (saves ~20 min), or to resume an unfinished run with the same `FRAMES`. Each run writes to its own
`checkpoints/qwen25vl-3b-drivelm-frames<N>/` and `results/frames<N>/`; zero-shot answers stay in `results/zero_shot/`.

The output is kept to a few dozen files (the ~2,000 camera grids are packed into one `processed.tar`).
The last cell also **prints every result file into this notebook**, so the numbers and answers survive even if
the Output tab is empty.
"""),
    ("code", "!nvidia-smi"),
    ("code", SETUP),
    ("code", PIP),
    ("code", r'''
# ---- settings -------------------------------------------------------------
FRAMES = 1500         # training frames (1 epoch). bf16 on 2x T4: 800 ~ 1.9 h, 1500 ~ 3.6 h
RUN_NAME = f'frames{FRAMES}'   # each run gets its own checkpoints/ and results/ folder, so runs can be compared
DTYPE = 'bf16'        # bf16: stable. 'fp16' is ~3.5x faster on a T4 but overflowed in a full run (loss -> NaN).
FULL_RUN = not INTERACTIVE   # training + evaluation only in the background Save & Run All version
HF_REPO = ''          # e.g. f'your-hf-user/qwen2.5-vl-3b-drivelm-qlora-{FRAMES}' (a new repo per run keeps older models)
os.environ['DRIVESENSE_DTYPE'] = DTYPE
LAUNCH = f'torchrun --nproc_per_node {N_GPU}' if N_GPU > 1 else 'python'
print('RUN_NAME =', RUN_NAME, '| FULL_RUN =', FULL_RUN, '| launcher:', LAUNCH, '| dtype:', DTYPE)
'''),
    ("code", r'''
# Reuse results from an earlier version of this notebook if its output is attached (inputs are read-only):
# the prepared data, the zero-shot answers (shared by all runs) and, to resume, this run's own checkpoints.
# Prepared data lives in /tmp during the run (thousands of images) and is saved as one processed.tar at the end.
DATA = '/tmp/processed'
tar = find('processed.tar')
if tar and not os.path.exists(f'{DATA}/val.jsonl'):
    !tar -xf {tar} -C /tmp
    print('Reusing prepared data from', tar)
os.makedirs(f'{W}/results/zero_shot', exist_ok=True)
zs = find('results/zero_shot/predictions.jsonl')
if zs and not os.path.exists(f'{W}/results/zero_shot/predictions.jsonl'):
    for f in glob.glob(os.path.join(os.path.dirname(zs), '*.j*')):
        shutil.copy(f, f'{W}/results/zero_shot/')
HAVE_ZS = os.path.exists(f'{W}/results/zero_shot/predictions.jsonl')
CKPT = f'{W}/checkpoints/qwen25vl-3b-drivelm-{RUN_NAME}'
RES = f'{W}/results/{RUN_NAME}'          # this run's fine-tuned answers, table and comparison
os.makedirs(RES, exist_ok=True)
# Resume only from unfinished checkpoints of the same run name. Older runs (other names) are never touched,
# so their adapter can't be mistaken for this run's.
prev = find(f'checkpoints/qwen25vl-3b-drivelm-{RUN_NAME}')
if prev and (os.path.exists(f'{prev}/FAILED.txt') or not glob.glob(f'{prev}/checkpoint-*')):
    prev = None
if prev and not os.path.exists(CKPT):
    shutil.copytree(prev, CKPT, ignore=shutil.ignore_patterns('adapter'))
    print('Resuming from previous checkpoints:', os.listdir(CKPT))
os.environ.update(W=W, DATA=DATA, CKPT=CKPT, RES=RES)
print('DATA:', DATA, '| zero-shot answers available:', HAVE_ZS, '| results ->', RES)
'''),
    ("markdown", "## 1. Data (~20 min: downloads 3.5 GB of DriveLM images, holds out 10% of scenes, builds camera grids)"),
    ("code", """
if not os.path.exists(f'{DATA}/val.jsonl'):
    !python -m vlm.prepare_drivelm --data-dir /tmp/drivelm --out-dir $DATA --max-train-frames 1500 --qa-per-frame 6 --val-questions 600
"""),
    ("markdown", "## 2. Smoke test (interactive only, about 5 min)\nPrints the precision, the loss (must not be NaN), `Speed: ... s per frame` and time estimates for 500 / 800 / 1000 / 1500 frames."),
    ("code", """
if INTERACTIVE:
    !{LAUNCH} -m vlm.train_qlora --data-dir $DATA --output-dir /tmp/smoke --max-samples 16 --epochs 1 --save-steps 1000
"""),
    ("markdown", "## 3. Training (background run)"),
    ("code", """
if FULL_RUN:
    !{LAUNCH} -m vlm.train_qlora --data-dir $DATA --output-dir $CKPT --max-samples $FRAMES --epochs 1
TRAIN_OK = os.path.exists(f'{CKPT}/adapter/adapter_model.safetensors') and not os.path.exists(f'{CKPT}/FAILED.txt')
if FULL_RUN:
    print('Training OK' if TRAIN_OK else 'TRAINING FAILED: ' + (open(f'{CKPT}/FAILED.txt').read() if os.path.exists(f'{CKPT}/FAILED.txt') else 'no adapter saved'))
"""),
    ("markdown", "If training failed, the fine-tuned evaluation is skipped (zero-shot still runs). The divergence guard stops a broken run within minutes."),
    ("markdown", "## 4. Evaluation (background run)\nFine-tuned and zero-shot on the same 300 held-out questions (every 2nd of 600), one model per GPU at the same time."),
    ("code", r'''
if FULL_RUN:
    procs = []
    zs_cmd = f'python -m vlm.evaluate run --data-dir {DATA} --out {W}/results/zero_shot --subsample 2'
    if not HAVE_ZS and N_GPU > 1:
        procs.append(subprocess.Popen(f'CUDA_VISIBLE_DEVICES=1 {zs_cmd} > {W}/zero_shot.log 2>&1', shell=True))
    if TRAIN_OK:
        !CUDA_VISIBLE_DEVICES=0 python -m vlm.evaluate run --data-dir $DATA --adapter $CKPT/adapter --out $RES/fine_tuned --subsample 2
    for p in procs:
        p.wait()
    if not HAVE_ZS and N_GPU == 1:
        !{zs_cmd}
    if os.path.exists(f'{W}/zero_shot.log'):
        print('---- zero-shot log (end) ----')
        print(''.join(l for l in open(f'{W}/zero_shot.log').readlines() if '/300' not in l)[-3000:])
'''),
    ("markdown", "## 5. Results table and failures"),
    ("code", r'''
import json, collections
if FULL_RUN and TRAIN_OK and os.path.exists(f'{RES}/fine_tuned/predictions.jsonl'):
    !python -m vlm.evaluate report --data-dir $DATA --zero-shot $W/results/zero_shot --fine-tuned $RES/fine_tuned --out $RES/vlm_results.md
for name, path in (('zero_shot', f'{W}/results/zero_shot/predictions.jsonl'),
                   (f'fine_tuned ({RUN_NAME})', f'{RES}/fine_tuned/predictions.jsonl')):
    if not os.path.exists(path):
        continue
    rows = [json.loads(l) for l in open(path)]
    yn = [r for r in rows if r['type'] == 'yesno']
    print(f'==== {name}: answer check ====')
    print('yes/no gold first word:', collections.Counter(r['a'].split()[0] for r in yn))
    print('yes/no pred first word:', collections.Counter((r['pred'].split() or [''])[0] for r in yn).most_common(10))
    wrong = [r for r in rows if r.get('correct') is False]
    print(len(wrong), 'wrong yes/no answers. Examples:')
    for r in wrong[:12]:
        print('night' if r.get('night') else 'day', '|', r['category'], '|', r['q'][:120], '\n  gold:', r['a'], '| pred:', r['pred'][:200], '\n')
'''),
    ("markdown", "## 6. Upload the adapter to Hugging Face (if `HF_REPO` is set)"),
    ("code", """
if HF_REPO and TRAIN_OK and os.path.exists(f'{RES}/vlm_comparison.json'):
    !python -m vlm.push_to_hub --adapter $CKPT/adapter --repo-id $HF_REPO --comparison $RES/vlm_comparison.json --frames $FRAMES
"""),
    ("code", """
# Keep the output small: drop optimizer checkpoints once a good adapter exists, pack the prepared data
# (~2,000 images) into one file, remove the code copy.
if FULL_RUN and TRAIN_OK:
    !rm -rf $CKPT/checkpoint-*
if os.path.exists(f'{DATA}/val.jsonl') and not tar and not os.path.exists(f'{W}/processed.tar'):   # not if reused
    !tar -cf $W/processed.tar -C /tmp processed
os.chdir(W)
!rm -rf $W/drivesense
files = [f for f in glob.glob(f'{W}/**/*', recursive=True) if os.path.isfile(f)]
print(len(files), 'output files,', round(sum(os.path.getsize(f) for f in files) / 1e9, 2), 'GB')
for f in sorted(files):
    print(f'{os.path.getsize(f)/1e6:9.1f} MB  {f[len(W)+1:]}')
"""),
    ("markdown", "## 7. Backup: every result file printed here\nIf the Output tab is empty or lost, copy the numbers and answers from this cell. "
                 "(The adapter weights are binary and can't be printed: set `HF_REPO` to keep a copy on Hugging Face.)"),
    ("code", r'''
def show(path, max_chars=None):
    if os.path.exists(path):
        text = open(path, encoding='utf-8').read()
        print(f'\n######## {path[len(W)+1:]} ########')
        print(text if max_chars is None else text[:max_chars])

show(f'{CKPT}/FAILED.txt')
show(f'{RES}/vlm_results.md')
show(f'{RES}/vlm_comparison.json')
show(f'{W}/results/zero_shot/metrics.json')
show(f'{RES}/fine_tuned/metrics.json')
log = f'{CKPT}/adapter/train_log.json'
if os.path.exists(log):
    print(f'\n######## {log[len(W)+1:]} (loss per logging step) ########')
    for e in json.load(open(log)):
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
show(f'{CKPT}/adapter/adapter_config.json')
show(f'{W}/results/zero_shot/predictions.jsonl')   # all answers, one JSON line per question
show(f'{RES}/fine_tuned/predictions.jsonl')
'''),
]

FC = [
    ("markdown", """
# DriveSense Part 2: function calling for VSS vehicle signals (vLLM, Kaggle)

**Settings:** Accelerator **GPU T4 x2**, Internet **On**. Input: your `drivesense-code` dataset (only one copy of
the code). No secret needed.

Takes about 40 min, so **Run All** interactively is fine (or Save & Run All).
The model is `Qwen/Qwen3-4B-Instruct-2507` in fp16 on one T4, served by vLLM with the Hermes tool-call parser.
If vLLM does not start, the notebook falls back to plain transformers automatically (slower, so latency is not
comparable). The last cell prints every result file into this notebook.
"""),
    ("code", "!nvidia-smi"),
    ("code", SETUP),
    ("code", "!pip install -q vllm openai pyyaml pytest sacrebleu rouge-score"),
    ("code", "!python -m pytest tests -q   # CPU checks: signals, safety layer, labels"),
    ("markdown", "## 1. Start the vLLM server on GPU 0 (2 to 5 min the first time)"),
    ("code", """
import time, urllib.request, json
os.chdir(CODE)
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
os.makedirs(f'{W}/results/raw', exist_ok=True)
server = subprocess.Popen(
    f'CUDA_VISIBLE_DEVICES=0 vllm serve {MODEL} --dtype half --max-model-len 12288 --gpu-memory-utilization 0.88 '
    f'--enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching > {W}/vllm.log 2>&1', shell=True)
BACKEND = 'hf'
for _ in range(150):
    if server.poll() is not None:
        break                       # server process exited: it failed
    try:
        urllib.request.urlopen('http://localhost:8000/v1/models', timeout=2); BACKEND = 'openai'; break
    except Exception:
        time.sleep(5)
if BACKEND == 'openai':
    print('vLLM is up')
else:
    print('vLLM did NOT start; falling back to transformers (BACKEND=hf). End of vllm.log:')
    print(open(f'{W}/vllm.log').read()[-3000:])
    server.terminate()
ARGS = f'--backend {BACKEND} --model {MODEL}'
"""),
    ("markdown", "## 2. Demo: \"Mir ist kalt\""),
    ("code", """!python -m vehicle.agent "Mir ist kalt" {ARGS}"""),
    ("code", """!python -m vehicle.agent "Open the trunk" {ARGS}   # blocked while driving"""),
    ("code", """!python -m vehicle.agent "Set the temperature to 50 degrees" {ARGS}   # out of range: rejected"""),
    ("markdown", "## 3. Evaluate on the 300 labelled commands"),
    ("code", "!python -m vehicle.evaluate_agent {ARGS} --out $W/results/function_calling_results.md --raw $W/results/raw/function_calling.jsonl"),
    ("markdown", "## 4. LLM judge for the Part 1 open answers (vLLM only, ~10 min)\n"
                 "Uses the Part 1 answers that are part of the code upload (`results/zero_shot`, `results/frames800`, `results/frames1500`)."),
    ("code", r'''
if BACKEND == 'openai' and os.path.exists('results/zero_shot/predictions.jsonl'):
    for name in ('zero_shot', 'frames800/fine_tuned', 'frames1500/fine_tuned'):
        if os.path.exists(f'results/{name}/predictions.jsonl'):
            shutil.copytree(f'results/{name}', f'{W}/results/judge/{name}', dirs_exist_ok=True)
            !python -m vlm.evaluate judge --run-dir $W/results/judge/{name} --judge-model $MODEL
    for run in ('frames800', 'frames1500'):
        !python -m vlm.evaluate report --zero-shot $W/results/judge/zero_shot --fine-tuned $W/results/judge/{run}/fine_tuned --out $W/results/judge/{run}/vlm_results.md
else:
    print('Skipping the judge (needs vLLM and the Part 1 results in the code upload).')
'''),
    ("code", "if BACKEND == 'openai':\n    server.terminate()"),
    ("markdown", "## 5. Backup: every result file printed here\nIf the Output tab is empty or lost, copy the results from this cell."),
    ("code", r'''
def show(path):
    if os.path.exists(path):
        print(f'\n######## {path[len(W)+1:]} ########')
        print(open(path, encoding='utf-8').read())

show(f'{W}/results/function_calling_results.md')
for run in ('frames800', 'frames1500'):
    show(f'{W}/results/judge/{run}/vlm_results.md')
for name in ('zero_shot', 'frames800/fine_tuned', 'frames1500/fine_tuned'):
    show(f'{W}/results/judge/{name}/metrics.json')
show(f'{W}/results/raw/function_calling.jsonl')   # every command: calls, validation, reply, latency
os.chdir(W)
!rm -rf $W/drivesense
'''),
]

for name, cells in (("kaggle_01_vlm_qlora.ipynb", VLM), ("kaggle_02_function_calling.ipynb", FC)):
    (HERE / name).write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", name)
