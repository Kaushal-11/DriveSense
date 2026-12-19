"""Evaluate the VLM on the held-out DriveLM questions and build the results table.

  run      generate answers (GPU). Zero-shot: no --adapter. Fine-tuned: --adapter path.
           --subsample 2 evaluates every 2nd question (300 of 600) to save GPU time.
  rescore  recompute metrics from a saved predictions.jsonl (CPU only, no model)
  judge    optional LLM-judge score for open answers, via any OpenAI-compatible endpoint
  report   compare zero-shot vs fine-tuned on the SAME questions, write results/vlm_results.md
           and vlm_comparison.json (CPU only)

Usage (Kaggle):
  python -m vlm.evaluate run --data-dir $D/processed --out $D/results/zero_shot
  python -m vlm.evaluate run --data-dir $D/processed --adapter .../adapter --out $D/results/fine_tuned --subsample 2
  python -m vlm.evaluate report --data-dir $D/processed --zero-shot $D/results/zero_shot \
      --fine-tuned $D/results/fine_tuned --out $D/results/vlm_results.md
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from .common import TILE_H, TILE_W, is_correct

NIGHT_THRESHOLD = 50  # mean brightness (0-255) of the CAM_FRONT tile below which a frame counts as night


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def add_night_flags(rows: list[dict], data_dir: Path | None, threshold: float = NIGHT_THRESHOLD) -> None:
    """DriveLM scene descriptions rarely say 'night', so estimate it from front-camera brightness."""
    if data_dir is None:
        return
    from PIL import Image, ImageStat

    cache: dict[str, float] = {}
    for r in rows:
        path = data_dir / r["image"]
        if r["image"] not in cache:
            if not path.exists():
                continue
            with Image.open(path) as im:
                tile = im.convert("L").crop((TILE_W, 0, 2 * TILE_W, TILE_H))  # CAM_FRONT, top middle
                cache[r["image"]] = ImageStat.Stat(tile).mean[0]
        r["brightness"] = round(cache[r["image"]], 1)
        r["night"] = r["brightness"] < threshold


def text_metrics(preds: list[str], refs: list[str]) -> dict:
    if not preds:
        return {}
    import sacrebleu
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = sum(scorer.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)) / len(preds)
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    return {"rougeL": round(100 * rouge, 2), "bleu": round(bleu, 2)}


def score(rows: list[dict]) -> dict:
    """Accuracy on closed (yes/no, multiple-choice) items, BLEU + ROUGE-L on open answers, with breakdowns."""
    def acc(items):
        closed = [r for r in items if r["correct"] is not None]
        return round(100 * sum(r["correct"] for r in closed) / len(closed), 2) if closed else None

    for r in rows:
        r["correct"] = is_correct(r["pred"], r["a"], r["type"])
    out = {"n": len(rows), "closed_accuracy": acc(rows), "by_type": {}, "by_category": {}, "by_light": {}}
    for t in ("mc", "yesno"):  # DriveLM's train json has no multiple-choice items; mc only appears if present
        items = [r for r in rows if r["type"] == t]
        if items:
            out["by_type"][t] = {"n": len(items), "accuracy": acc(items)}
    open_rows = [r for r in rows if r["type"] == "open"]
    out["by_type"]["open"] = {"n": len(open_rows), **text_metrics([r["pred"] for r in open_rows], [r["a"] for r in open_rows])}
    judged = [r["judge"] for r in open_rows if "judge" in r]
    if judged:
        out["by_type"]["open"]["llm_judge"] = round(sum(judged) / len(judged), 2)
    groups = defaultdict(list)
    for r in rows:
        groups[r["category"]].append(r)
    out["by_category"] = {c: {"n": len(v), "closed_accuracy": acc(v)} for c, v in sorted(groups.items())}
    for name, flag in (("day", False), ("night", True)):
        items = [r for r in rows if bool(r.get("night")) == flag]
        out["by_light"][name] = {"n": len(items), "closed_accuracy": acc(items)}
    return out


def cmd_run(args) -> None:
    from PIL import Image

    from .infer import DriveVLM

    rows = load_jsonl(args.data_dir / "val.jsonl")[:: args.subsample][: args.limit]
    vlm = DriveVLM(args.model, adapter=args.adapter)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        images = [Image.open(args.data_dir / r["image"]).convert("RGB") for r in batch]
        for r, p in zip(batch, vlm.answer(images, [r["q"] for r in batch], args.max_new_tokens)):
            r["pred"] = p
        print(f"{i + len(batch)}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)
    add_night_flags(rows, args.data_dir)
    metrics = score(rows)
    metrics.update({"model": args.model, "adapter": args.adapter, "seconds": round(time.time() - t0)})
    write_jsonl(args.out / "predictions.jsonl", rows)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def cmd_rescore(args) -> None:
    rows = load_jsonl(args.run_dir / "predictions.jsonl")
    add_night_flags(rows, args.data_dir, args.night_threshold)
    metrics_path = args.run_dir / "metrics.json"
    old = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics = {**{k: old[k] for k in ("model", "adapter", "seconds", "judge_model") if k in old}, **score(rows)}
    write_jsonl(args.run_dir / "predictions.jsonl", rows)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


JUDGE_PROMPT = """You grade answers about a driving scene. Compare the candidate answer with the reference.
Score 0-10 for factual agreement with the reference (objects, positions, motion, recommended action).
Reply with the number only.

Question: {q}
Reference: {a}
Candidate: {p}"""


def cmd_judge(args) -> None:
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    path = args.run_dir / "predictions.jsonl"
    rows = load_jsonl(path)
    for r in rows:
        if r["type"] != "open" or "judge" in r:
            continue
        resp = client.chat.completions.create(
            model=args.judge_model, temperature=0, max_tokens=5,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=r["q"], a=r["a"], p=r["pred"])}],
        )
        try:
            r["judge"] = max(0.0, min(10.0, float(resp.choices[0].message.content.strip().split()[0])))
        except (ValueError, IndexError):
            r["judge"] = 0.0
    write_jsonl(path, rows)
    metrics = json.loads((args.run_dir / "metrics.json").read_text())
    metrics.update({k: v for k, v in score(rows).items()})
    metrics["judge_model"] = args.judge_model
    (args.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["by_type"]["open"], indent=2))


def cmd_report(args) -> None:
    """Score both runs on the questions they have in common, so a subsampled run compares fairly."""
    zs_rows = {r["id"]: r for r in load_jsonl(args.zero_shot / "predictions.jsonl")}
    ft_rows = {r["id"]: r for r in load_jsonl(args.fine_tuned / "predictions.jsonl")}
    common = sorted(set(zs_rows) & set(ft_rows))
    # Same id must mean same question (matters if val.jsonl was re-created on another machine).
    mismatched = [i for i in common if zs_rows[i]["q"] != ft_rows[i]["q"] or zs_rows[i]["a"] != ft_rows[i]["a"]]
    if mismatched:
        print(f"WARNING: {len(mismatched)} question ids differ between the two runs and are excluded")
        common = [i for i in common if i not in set(mismatched)]
    if not common:
        raise SystemExit("No common questions: the zero-shot run used a different val.jsonl. Re-run zero-shot.")
    zs_list, ft_list = [zs_rows[i] for i in common], [ft_rows[i] for i in common]
    add_night_flags(zs_list, args.data_dir, args.night_threshold)
    add_night_flags(ft_list, args.data_dir, args.night_threshold)
    zs, ft = score(zs_list), score(ft_list)

    def f(x):
        return "n/a" if x is None else f"{x:.1f}"

    def row(label, a, b):
        delta = "" if a is None or b is None else f"{b - a:+.1f}"
        return f"| {label} | {f(a)} | {f(b)} | {delta} |"

    lines = [
        "# VLM results: Qwen2.5-VL-3B on DriveLM-nuScenes (held-out scenes)", "",
        f"Both models are scored on the same {len(common)} held-out questions, with the same 4-bit base model and prompt.", "",
        "| Metric | Zero-shot | QLoRA fine-tuned | Delta |", "|---|---|---|---|",
    ]
    for t, label in (("yesno", "Yes/no accuracy, %"), ("mc", "Multiple-choice accuracy, %")):
        if t in ft["by_type"]:
            lines.append(row(f"{label} (n={ft['by_type'][t]['n']})", zs["by_type"][t]["accuracy"], ft["by_type"][t]["accuracy"]))
    n_open = ft["by_type"]["open"]["n"]
    lines += [
        row(f"Open answers ROUGE-L (n={n_open})", zs["by_type"]["open"].get("rougeL"), ft["by_type"]["open"].get("rougeL")),
        row("Open answers BLEU", zs["by_type"]["open"].get("bleu"), ft["by_type"]["open"].get("bleu")),
    ]
    if "llm_judge" in zs["by_type"]["open"] and "llm_judge" in ft["by_type"]["open"]:
        lines.append(row("Open answers LLM judge (0-10)", zs["by_type"]["open"]["llm_judge"], ft["by_type"]["open"]["llm_judge"]))
    lines += ["", "## Closed-question accuracy by DriveLM category", "",
              "| Category | n | Zero-shot | Fine-tuned |", "|---|---|---|---|"]
    for c, v in ft["by_category"].items():
        lines.append(f"| {c} | {v['n']} | {f(zs['by_category'][c]['closed_accuracy'])} | {f(v['closed_accuracy'])} |")
    lines += ["", f"## Day vs. night (night = front camera mean brightness < {args.night_threshold}/255)", "",
              "| Lighting | n | Zero-shot | Fine-tuned |", "|---|---|---|---|"]
    for k, v in ft["by_light"].items():
        lines.append(f"| {k} | {v['n']} | {f(zs['by_light'][k]['closed_accuracy'])} | {f(v['closed_accuracy'])} |")
    lines += ["", "## Failure cases", "", "_Fill in from predictions.jsonl: e.g. night scenes, occluded pedestrians, "
              "objects referenced in rear cameras._", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    comparison = {"n": len(common), "zero_shot": zs, "fine_tuned": ft}
    (args.out.parent / "vlm_comparison.json").write_text(json.dumps(comparison, indent=2))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    r.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    r.add_argument("--adapter", default=None)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--subsample", type=int, default=1, help="evaluate every k-th question")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--max-new-tokens", type=int, default=96)
    s = sub.add_parser("rescore")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--data-dir", type=Path, default=None, help="processed dir with grids/, for night flags")
    s.add_argument("--night-threshold", type=float, default=NIGHT_THRESHOLD)
    j = sub.add_parser("judge")
    j.add_argument("--run-dir", type=Path, required=True)
    j.add_argument("--base-url", default="http://localhost:8000/v1")
    j.add_argument("--api-key", default="EMPTY")
    j.add_argument("--judge-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p = sub.add_parser("report")
    p.add_argument("--zero-shot", type=Path, required=True)
    p.add_argument("--fine-tuned", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=None, help="processed dir with grids/, for night flags")
    p.add_argument("--night-threshold", type=float, default=NIGHT_THRESHOLD)
    p.add_argument("--out", type=Path, default=Path("results/vlm_results.md"))
    args = ap.parse_args()
    {"run": cmd_run, "rescore": cmd_rescore, "judge": cmd_judge, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
