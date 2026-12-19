"""Writes the two Kaggle notebooks. I keep the cells here so they're easier to diff and edit.

    python notebooks/build_notebooks.py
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
    # dataset paths under /kaggle/input change depending on the account, so just search
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True))
    return hits[0] if hits else None

# code comes from the drivesense-code dataset, or from github if REPO_URL is set
REPO_URL = ''   # e.g. https://github.com/Kaushal-11/DriveSense.git
CODE = f'{W}/drivesense'
if REPO_URL:
    !rm -rf $CODE && git clone -q $REPO_URL $CODE
else:
    src = find('vlm/common.py')
    assert src, 'code not found - add the drivesense-code dataset as input'
    shutil.copytree(os.path.dirname(os.path.dirname(src)), CODE, dirs_exist_ok=True)
os.chdir(CODE)
os.environ['PYTHONPATH'] = CODE   # so python -m vlm.xxx works even if the cwd changes
print('code:', CODE)
'''

PIP = r'''
!pip install -q -r requirements-gpu.txt
from kaggle_secrets import UserSecretsClient
try:
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN loaded')
except Exception as e:
    print('no HF_TOKEN secret (Add-ons > Secrets), upload will be skipped:', e)
'''

VLM = [
    ("markdown", """
# Part 1 - QLoRA fine-tuning Qwen2.5-VL-3B on DriveLM-nuScenes

Settings: GPU T4 x2, internet on, `HF_TOKEN` under Add-ons > Secrets, and the `drivesense-code` dataset as input.

How I run it:
1. Run All interactively first. That only does setup, data prep and a short smoke test (no training).
   Check the speed line it prints, pick `FRAMES`, then stop the session.
2. Then Save Version > Save & Run All. The background version does the training on both GPUs plus both
   evaluations. It keeps running with the browser closed (12 h limit).

If you attach the output of an earlier version, it reuses `processed.tar` and the zero-shot answers (saves
~20 min) and can resume an unfinished run with the same `FRAMES`. Every run gets its own
`checkpoints/qwen25vl-3b-drivelm-frames<N>/` and `results/frames<N>/` folder.

Note: my first run had an empty Output tab (too many files, I think), so the camera grids get packed into
one tar now and the last cell prints all result files into the notebook as a backup.
"""),
    ("code", "!nvidia-smi"),
    ("code", SETUP),
    ("code", PIP),
    ("code", r'''
# settings
FRAMES = 1500                  # 1 epoch. on 2x T4 with bf16: 800 frames ~1.9 h, 1500 ~3.6 h
RUN_NAME = f'frames{FRAMES}'
DTYPE = 'bf16'                 # fp16 is ~3.5x faster on T4 but the loss went to NaN around step 80
FULL_RUN = not INTERACTIVE     # only train/eval in the background version
HF_REPO = ''                   # e.g. f'Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-{FRAMES}', leave empty to skip upload
os.environ['DRIVESENSE_DTYPE'] = DTYPE
LAUNCH = f'torchrun --nproc_per_node {N_GPU}' if N_GPU > 1 else 'python'
print(RUN_NAME, '| full run:', FULL_RUN, '|', LAUNCH, '|', DTYPE)
'''),
    ("code", r'''
# reuse stuff from an older version's output if it's attached: prepared data, zero-shot answers, checkpoints
# (data goes to /tmp, not /kaggle/working, so the output doesn't fill up with images)
DATA = '/tmp/processed'
tar = find('processed.tar')
if tar and not os.path.exists(f'{DATA}/val.jsonl'):
    !tar -xf {tar} -C /tmp
    print('reusing data from', tar)
os.makedirs(f'{W}/results/zero_shot', exist_ok=True)
zs = find('results/zero_shot/predictions.jsonl')
if zs and not os.path.exists(f'{W}/results/zero_shot/predictions.jsonl'):
    for f in glob.glob(os.path.join(os.path.dirname(zs), '*.j*')):
        shutil.copy(f, f'{W}/results/zero_shot/')
HAVE_ZS = os.path.exists(f'{W}/results/zero_shot/predictions.jsonl')
CKPT = f'{W}/checkpoints/qwen25vl-3b-drivelm-{RUN_NAME}'
RES = f'{W}/results/{RUN_NAME}'
os.makedirs(RES, exist_ok=True)
# only resume from the same run name, and not from a run that diverged
prev = find(f'checkpoints/qwen25vl-3b-drivelm-{RUN_NAME}')
if prev and (os.path.exists(f'{prev}/FAILED.txt') or not glob.glob(f'{prev}/checkpoint-*')):
    prev = None
if prev and not os.path.exists(CKPT):
    shutil.copytree(prev, CKPT, ignore=shutil.ignore_patterns('adapter'))
    print('resuming from', os.listdir(CKPT))
os.environ.update(W=W, DATA=DATA, CKPT=CKPT, RES=RES)
print('data:', DATA, '| have zero-shot answers:', HAVE_ZS, '| results:', RES)
'''),
    ("markdown", "## 1. Data\nDownloads the DriveLM json + images (3.5 GB), holds out 10% of the scenes and builds the 6-camera grids. ~20 min."),
    ("code", """
if not os.path.exists(f'{DATA}/val.jsonl'):
    !python -m vlm.prepare_drivelm --data-dir /tmp/drivelm --out-dir $DATA --max-train-frames 1500 --qa-per-frame 6 --val-questions 600
"""),
    ("markdown", "## 2. Smoke test (interactive only, ~5 min)\n16 samples. Check that the loss isn't NaN and look at the `Speed:` line to estimate how many frames fit in the time."),
    ("code", """
if INTERACTIVE:
    !{LAUNCH} -m vlm.train_qlora --data-dir $DATA --output-dir /tmp/smoke --max-samples 16 --epochs 1 --save-steps 1000
"""),
    ("markdown", "## 3. Training"),
    ("code", """
if FULL_RUN:
    !{LAUNCH} -m vlm.train_qlora --data-dir $DATA --output-dir $CKPT --max-samples $FRAMES --epochs 1
TRAIN_OK = os.path.exists(f'{CKPT}/adapter/adapter_model.safetensors') and not os.path.exists(f'{CKPT}/FAILED.txt')
if FULL_RUN:
    print('Training OK' if TRAIN_OK else 'TRAINING FAILED: ' + (open(f'{CKPT}/FAILED.txt').read() if os.path.exists(f'{CKPT}/FAILED.txt') else 'no adapter saved'))
"""),
    ("markdown", "If training failed (FAILED.txt), only the zero-shot eval runs."),
    ("markdown", "## 4. Evaluation\nSame 300 held-out questions for both models (every 2nd of the 600). Zero-shot runs on GPU 1 at the same time as the fine-tuned model on GPU 0."),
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
    ("markdown", "## 5. Results + some wrong answers"),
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
    print(f'==== {name} ====')
    print('yes/no gold first word:', collections.Counter(r['a'].split()[0] for r in yn))
    print('yes/no pred first word:', collections.Counter((r['pred'].split() or [''])[0] for r in yn).most_common(10))
    wrong = [r for r in rows if r.get('correct') is False]
    print(len(wrong), 'wrong yes/no answers, e.g.:')
    for r in wrong[:12]:
        print('night' if r.get('night') else 'day', '|', r['category'], '|', r['q'][:120], '\n  gold:', r['a'], '| pred:', r['pred'][:200], '\n')
'''),
    ("markdown", "## 6. Push adapter to HF (only if HF_REPO is set)"),
    ("code", """
if HF_REPO and TRAIN_OK and os.path.exists(f'{RES}/vlm_comparison.json'):
    !python -m vlm.push_to_hub --adapter $CKPT/adapter --repo-id $HF_REPO --comparison $RES/vlm_comparison.json --frames $FRAMES
"""),
    ("code", """
# cleanup so the output stays small: delete optimizer checkpoints, tar the data, remove the code copy
if FULL_RUN and TRAIN_OK:
    !rm -rf $CKPT/checkpoint-*
if os.path.exists(f'{DATA}/val.jsonl') and not tar and not os.path.exists(f'{W}/processed.tar'):
    !tar -cf $W/processed.tar -C /tmp processed
os.chdir(W)
!rm -rf $W/drivesense
files = [f for f in glob.glob(f'{W}/**/*', recursive=True) if os.path.isfile(f)]
print(len(files), 'output files,', round(sum(os.path.getsize(f) for f in files) / 1e9, 2), 'GB')
for f in sorted(files):
    print(f'{os.path.getsize(f)/1e6:9.1f} MB  {f[len(W)+1:]}')
"""),
    ("markdown", "## 7. Print all result files\nBackup in case the Output tab is empty again. (Adapter weights can't be printed, that's what HF_REPO is for.)"),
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
    print(f'\n######## {log[len(W)+1:]} ########')
    for e in json.load(open(log)):
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
show(f'{CKPT}/adapter/adapter_config.json')
show(f'{W}/results/zero_shot/predictions.jsonl')
show(f'{RES}/fine_tuned/predictions.jsonl')
'''),
]

FC = [
    ("markdown", """
# Part 2 - function calling on VSS signals

Settings: GPU T4 x2, internet on, `drivesense-code` dataset as input. No secrets needed.

Takes ~40 min so I just Run All interactively. Model is `Qwen/Qwen3-4B-Instruct-2507` (fp16, one T4) behind
vLLM with the hermes tool parser. If vLLM doesn't come up it falls back to plain transformers - that works
but the latency numbers are then meaningless.
"""),
    ("code", "!nvidia-smi"),
    ("code", SETUP),
    ("code", "!pip install -q vllm openai pyyaml pytest sacrebleu rouge-score"),
    ("code", "!python -m pytest tests -q"),
    ("markdown", "## 1. vLLM server on GPU 0\nTakes 2-5 min to load."),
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
        break   # server died
    try:
        urllib.request.urlopen('http://localhost:8000/v1/models', timeout=2); BACKEND = 'openai'; break
    except Exception:
        time.sleep(5)
if BACKEND == 'openai':
    print('vLLM is up')
else:
    print('vLLM failed, using transformers instead. vllm.log:')
    print(open(f'{W}/vllm.log').read()[-3000:])
    server.terminate()
ARGS = f'--backend {BACKEND} --model {MODEL}'
"""),
    ("markdown", "## 2. Demo commands"),
    ("code", """!python -m vehicle.agent "Mir ist kalt" {ARGS}"""),
    ("code", """!python -m vehicle.agent "Open the trunk" {ARGS}   # blocked while driving"""),
    ("code", """!python -m vehicle.agent "Set the temperature to 50 degrees" {ARGS}   # out of range: rejected"""),
    ("markdown", "## 3. Evaluate on the 300 labelled commands"),
    ("code", "!python -m vehicle.evaluate_agent {ARGS} --out $W/results/function_calling_results.md --raw $W/results/raw/function_calling.jsonl"),
    ("markdown", "## 4. LLM judge for the Part 1 open answers\n"
                 "Reuses the server since it's already running. Reads the Part 1 answers from `results/` in the code upload. ~10 min."),
    ("code", r'''
if BACKEND == 'openai' and os.path.exists('results/zero_shot/predictions.jsonl'):
    for name in ('zero_shot', 'frames800/fine_tuned', 'frames1500/fine_tuned'):
        if os.path.exists(f'results/{name}/predictions.jsonl'):
            shutil.copytree(f'results/{name}', f'{W}/results/judge/{name}', dirs_exist_ok=True)
            !python -m vlm.evaluate judge --run-dir $W/results/judge/{name} --judge-model $MODEL
    for run in ('frames800', 'frames1500'):
        !python -m vlm.evaluate report --zero-shot $W/results/judge/zero_shot --fine-tuned $W/results/judge/{run}/fine_tuned --out $W/results/judge/{run}/vlm_results.md
else:
    print('skipping judge (no vLLM or no Part 1 results)')
'''),
    ("code", "if BACKEND == 'openai':\n    server.terminate()"),
    ("markdown", "## 5. Print all result files (backup)"),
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
show(f'{W}/results/raw/function_calling.jsonl')
os.chdir(W)
!rm -rf $W/drivesense
'''),
]

for name, cells in (("kaggle_01_vlm_qlora.ipynb", VLM), ("kaggle_02_function_calling.ipynb", FC)):
    (HERE / name).write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", name)
