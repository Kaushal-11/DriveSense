"""Upload the LoRA adapter to the Hugging Face Hub with a model card built from the results.

Run `python -m vlm.evaluate report ...` first: it writes vlm_comparison.json (both models scored
on the same questions), which this script reads.

Usage:
  python -m vlm.push_to_hub --adapter $D/checkpoints/qwen25vl-3b-drivelm/adapter \
      --repo-id <your-hf-user>/qwen2.5-vl-3b-drivelm-qlora --comparison $D/results/vlm_comparison.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

CARD = """---
base_model: Qwen/Qwen2.5-VL-3B-Instruct
library_name: peft
license: apache-2.0
tags: [qlora, lora, vision-language, autonomous-driving, drivelm, nuscenes]
---

# Qwen2.5-VL-3B DriveLM QLoRA adapter

A LoRA adapter for [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), trained on
driving-scene QA from [DriveLM-nuScenes](https://huggingface.co/datasets/OpenDriveLab/DriveLM) (perception,
prediction, planning and behavior questions). Part of the DriveSense project.

## Input format
The six nuScenes cameras are packed into one 1344x504 grid (top: front-left, front, front-right; bottom:
back-left, back, back-right). See `vlm/common.py` for the grid builder and system prompt.

## Training
- 4-bit NF4 QLoRA, r={r}, alpha={alpha}, dropout {dropout}, on q/k/v/o and gate/up/down projections of the language model
- {frames} training frames with up to {qpf} QA turns each, {epochs} epoch(s), 2x T4 GPUs (Kaggle)
- Split: 10% of DriveLM train scenes held out (the official val set has no public answers)

## Results (held-out scenes, {n} questions, same questions for both models)
| Metric | Zero-shot | Fine-tuned |
|---|---|---|
| Yes/no accuracy | {zs_yn}% | {ft_yn}% |
| Open answers ROUGE-L | {zs_rl} | {ft_rl} |
| Open answers BLEU | {zs_bleu} | {ft_bleu} |

## Limitations
Research prototype trained on a small subset of nuScenes (Boston and Singapore). Not for use in a real vehicle.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--comparison", type=Path, required=True, help="vlm_comparison.json from `evaluate report`")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--frames", default="800")
    ap.add_argument("--qa-per-frame", default="6")
    ap.add_argument("--epochs", default="1")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    cmp = json.loads(args.comparison.read_text())
    zs, ft = cmp["zero_shot"], cmp["fine_tuned"]
    lora = json.loads((args.adapter / "adapter_config.json").read_text())
    card = CARD.format(
        r=lora["r"], alpha=lora["lora_alpha"], dropout=lora["lora_dropout"],
        frames=args.frames, qpf=args.qa_per_frame, epochs=args.epochs, n=cmp["n"],
        zs_yn=zs["by_type"]["yesno"]["accuracy"], ft_yn=ft["by_type"]["yesno"]["accuracy"],
        zs_rl=zs["by_type"]["open"].get("rougeL"), ft_rl=ft["by_type"]["open"].get("rougeL"),
        zs_bleu=zs["by_type"]["open"].get("bleu"), ft_bleu=ft["by_type"]["open"].get("bleu"),
    )
    (args.adapter / "README.md").write_text(card, encoding="utf-8")
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(args.adapter), repo_id=args.repo_id, ignore_patterns=["train_log.json"])
    print(f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
