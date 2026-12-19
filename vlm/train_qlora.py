"""QLoRA fine-tuning of Qwen2.5-VL-3B-Instruct on DriveLM-nuScenes (fits a 16 GB T4).

Each training sample is one frame (camera grid) with several QA turns, so the image is
encoded once per sample. Only assistant answers are supervised (everything else is -100).

Checkpoints are written every --save-steps; re-running the same command resumes from the
latest one, which matters when a session disconnects.

Multi-GPU (Kaggle has 2 T4s): launch with torchrun. Each GPU holds its own 4-bit copy and
processes different frames (DDP), so training takes about half the time. Gradient
accumulation is divided by the number of GPUs, so the effective batch size stays the same.

Usage:
  python -m vlm.train_qlora --data-dir data/processed --output-dir checkpoints/qwen25vl-3b-drivelm
  torchrun --nproc_per_node 2 -m vlm.train_qlora --data-dir ... --output-dir ...
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .common import build_multiturn
from .infer import BASE_MODEL, compute_dtype, load_model, load_processor

# LoRA on the language model's attention + MLP projections only. The vision tower's
# blocks are named 'visual.blocks.N', so 'layers.N' excludes them.
LORA_TARGETS = r".*layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


class FrameDataset(Dataset):
    def __init__(self, path: Path, image_root: Path):
        self.rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.image_root = image_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        image = Image.open(self.image_root / row["image"]).convert("RGB")
        return {"image": image, "qas": row["qas"]}


class Collator:
    def __init__(self, processor):
        self.processor = processor
        tok = processor.tokenizer
        self.im_start = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant = tok.encode("assistant\n", add_special_tokens=False)

    def mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        labels = torch.full_like(input_ids, -100)
        k = len(self.assistant)
        for b in range(input_ids.size(0)):
            ids = input_ids[b].tolist()
            i = 0
            while i < len(ids):
                if ids[i] == self.im_start and ids[i + 1 : i + 1 + k] == self.assistant:
                    start = j = i + 1 + k
                    while j < len(ids) and ids[j] != self.im_end:
                        j += 1
                    labels[b, start : j + 1] = input_ids[b, start : j + 1]  # answer + <|im_end|>
                    i = j + 1
                else:
                    i += 1
        return labels

    def __call__(self, batch: list[dict]) -> dict:
        texts = [self.processor.apply_chat_template(build_multiturn(x["qas"]), tokenize=False) for x in batch]
        enc = self.processor(text=texts, images=[x["image"] for x in batch], padding=True, return_tensors="pt")
        enc["labels"] = self.mask(enc["input_ids"])
        return enc


def latest_checkpoint(out: Path) -> str | None:
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(cks[-1]) if cks else None


def make_divergence_guard():
    """Trainer callback that stops training when it breaks (fp16 overflow, NaN weights).

    A single NaN grad_norm is normal with fp16 (the step is skipped), so it stops only on a
    NaN/inf loss, on grad_norm == 0 in two logs in a row (nothing is learned any more), or on a
    loss above 2x the best loss in two logs in a row. All GPUs see the same logged values, so
    they stop together.
    """
    import math

    from transformers import TrainerCallback

    class DivergenceGuard(TrainerCallback):
        def __init__(self):
            self.best = math.inf
            self.strikes = 0
            self.reason = None
            self.n_logs = 0

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs or "loss" not in logs:
                return
            loss, gn = logs["loss"], logs.get("grad_norm")
            self.n_logs += 1
            bad = None
            if not math.isfinite(loss):
                bad, self.strikes = f"loss is {loss}", 99
            elif gn is not None and gn == 0.0:
                bad = "grad_norm is 0 (no learning)"
            elif self.n_logs > 3 and loss > 2 * self.best:
                bad = f"loss {loss:.2f} is above 2x the best loss {self.best:.2f}"
            if bad:
                self.strikes += 1
                if self.strikes >= 2:
                    self.reason = f"step {state.global_step}: {bad}"
                    control.should_training_stop = True
                    if state.is_world_process_zero:
                        print(f"STOPPING: training diverged at {self.reason}")
            else:
                self.strikes = 0
                self.best = min(self.best, loss)

    return DivergenceGuard()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--output-dir", type=Path, default=Path("checkpoints/qwen25vl-3b-drivelm"))
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--max-samples", type=int, default=None, help="train on the first N frames only")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    processor = load_processor(args.model)
    processor.tokenizer.padding_side = "right"
    model = load_model(args.model, load_4bit=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    # prepare_model_for_kbit_training upcasts every non-4-bit weight to float32, including the
    # frozen vision encoder (~670M params). It is never trained, so keep it in 16-bit:
    # saves ~1.3 GB on a T4 and runs much faster than float32.
    dtype = compute_dtype()
    for name, module in model.named_modules():
        if name.split(".")[-1] == "visual":
            module.to(dtype)
            print(f"Vision encoder '{name}' kept in {dtype}")
            break
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    ds = FrameDataset(args.data_dir / "train.jsonl", args.data_dir)
    if args.max_samples:
        ds.rows = ds.rows[: args.max_samples]
    collator = Collator(processor)

    # Sanity check: the label mask must supervise some tokens, and only answer tokens.
    probe = collator([ds[0]])
    n_sup = int((probe["labels"] != -100).sum())
    print(f"Sample 0: {probe['input_ids'].shape[1]} tokens, {n_sup} supervised")
    assert n_sup > 0, "label mask found no assistant turns; check the chat template"

    fp16 = compute_dtype() == torch.float16
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    grad_accum = max(1, args.grad_accum // world_size)
    print(f"GPUs: {world_size}, effective batch = {args.batch_size} x {grad_accum} x {world_size}")
    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=grad_accum,
        ddp_find_unused_parameters=False,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        fp16=fp16,
        bf16=not fp16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
    )
    guard = make_divergence_guard()
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collator, callbacks=[guard])
    resume = latest_checkpoint(args.output_dir)
    if resume:
        print(f"Resuming from {resume}")
    out = trainer.train(resume_from_checkpoint=resume)
    if trainer.is_world_process_zero():  # only the first process prints and saves
        loss = out.metrics.get("train_loss", float("nan"))
        print(f"Precision: {dtype}, train loss {loss:.4f}")
        failed = args.output_dir / "FAILED.txt"
        if guard.reason or loss != loss:
            reason = guard.reason or "train loss is NaN"
            failed.write_text(f"Training diverged ({reason}) with {dtype}. This adapter is broken.\n")
            print(f"WARNING: {reason}. The adapter is broken; do not evaluate or upload it. "
                  "Use DRIVESENSE_DTYPE=bf16 or a lower --lr.")
        elif failed.exists():
            failed.unlink()
        sec_per_frame = out.metrics["train_runtime"] / max(1, len(ds) * args.epochs)  # wall time, all GPUs together
        print(f"Speed: {sec_per_frame:.1f} s per frame with {world_size} GPU(s). "
              + ", ".join(f"{n} frames x 1 epoch ~ {n * sec_per_frame / 3600:.1f} h" for n in (500, 800, 1000, 1500)))

        adapter_dir = args.output_dir / "adapter"
        model.save_pretrained(adapter_dir)
        processor.save_pretrained(adapter_dir)
        (adapter_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
        print(f"Saved LoRA adapter to {adapter_dir}")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
