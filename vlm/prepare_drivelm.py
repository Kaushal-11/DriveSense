"""Download DriveLM-nuScenes, hold out 10% of scenes, and write train/val files.

The official DriveLM val json has no answers, so validation comes from scenes held out
of v1_1_train_nus.json (split by scene, so no frame of a val scene is seen in training).

Output (in --out-dir):
  grids/<frame_token>.jpg   six cameras packed into one 1344x504 image
  train.jsonl               one line per frame: {"image", "qas": [{q, a, type, category}]}
  val.jsonl                 one line per question: {"image", "q", "a", "type", "category", "night"}
  stats.json

Usage (Kaggle):
  python -m vlm.prepare_drivelm --data-dir /tmp/drivelm --out-dir /kaggle/working/processed
"""
from __future__ import annotations

import argparse
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .common import CAMERAS, make_camera_grid, question_type

HF_REPO = "OpenDriveLab/DriveLM"
QA_FILE = "v1_1_train_nus.json"
IMG_ZIP = "drivelm_nus_imgs_train.zip"
CATEGORIES = ("perception", "prediction", "planning", "behavior")


def download(data_dir: Path, token: str | None) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    qa_path = Path(hf_hub_download(HF_REPO, QA_FILE, repo_type="dataset", local_dir=data_dir, token=token))
    img_dir = data_dir / "images"
    marker = img_dir / ".extracted"
    if not marker.exists():
        zip_path = Path(hf_hub_download(HF_REPO, IMG_ZIP, repo_type="dataset", local_dir=data_dir, token=token))
        print(f"Extracting {zip_path.name} (3.5 GB, a few minutes)...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(img_dir)
        marker.touch()
        zip_path.unlink()  # free disk space
    return qa_path, img_dir


def index_images(img_dir: Path) -> dict[str, str]:
    """Map image file name -> full path. DriveLM image_paths are relative ('../nuscenes/samples/...')."""
    index = {}
    for root, _, files in os.walk(img_dir):
        for f in files:
            if f.endswith(".jpg"):
                index[f] = os.path.join(root, f)
    print(f"Indexed {len(index)} images")
    return index


def collect_frames(data: dict, index: dict[str, str]) -> tuple[list[dict], int]:
    frames, missing = [], 0
    for scene_token, scene in data.items():
        desc = scene.get("scene_description", "") or ""
        for frame_token, frame in scene["key_frames"].items():
            paths = {}
            for cam in CAMERAS:
                p = frame.get("image_paths", {}).get(cam)
                if p and os.path.basename(p) in index:
                    paths[cam] = index[os.path.basename(p)]
            if len(paths) < len(CAMERAS):
                missing += 1
                continue
            qas = []
            for cat in CATEGORIES:
                for qa in frame["QA"].get(cat, []):
                    q, a = qa.get("Q", "").strip(), qa.get("A", "").strip()
                    if q and a:
                        qas.append({"q": q, "a": a, "type": question_type(q, a), "category": cat})
            if qas:
                frames.append({
                    "scene": scene_token, "frame": frame_token, "paths": paths, "qas": qas,
                    "night": "night" in desc.lower(),
                })
    return frames, missing


def balanced_sample(qas: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Round-robin over question types so MC, yes/no and open answers are all represented."""
    by_type = defaultdict(list)
    for qa in qas:
        by_type[qa["type"]].append(qa)
    for v in by_type.values():
        rng.shuffle(v)
    out, types = [], sorted(by_type)
    while len(out) < k and any(by_type.values()):
        for t in types:
            if by_type[t] and len(out) < k:
                out.append(by_type[t].pop())
    rng.shuffle(out)
    return out


def save_grid(frame: dict, grid_dir: Path) -> str:
    rel = f"grids/{frame['frame']}.jpg"
    path = grid_dir.parent / rel
    if not path.exists():
        make_camera_grid(frame["paths"]).save(path, quality=90)
    return rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/drivelm"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-train-frames", type=int, default=1500)
    ap.add_argument("--qa-per-frame", type=int, default=6)
    ap.add_argument("--val-questions", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    qa_path, img_dir = download(args.data_dir, args.hf_token)
    data = json.loads(qa_path.read_text(encoding="utf-8"))
    frames, missing = collect_frames(data, index_images(img_dir))
    print(f"{len(frames)} frames with all 6 cameras ({missing} skipped for missing images)")

    scenes = sorted({f["scene"] for f in frames})
    rng.shuffle(scenes)
    val_scenes = set(scenes[: max(1, int(len(scenes) * args.val_frac))])
    train_frames = [f for f in frames if f["scene"] not in val_scenes]
    val_frames = [f for f in frames if f["scene"] in val_scenes]

    grid_dir = args.out_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)

    rng.shuffle(train_frames)
    train_frames = train_frames[: args.max_train_frames]
    with open(args.out_dir / "train.jsonl", "w", encoding="utf-8") as fh:
        for f in train_frames:
            rec = {"image": save_grid(f, grid_dir), "frame": f["frame"],
                   "qas": balanced_sample(f["qas"], args.qa_per_frame, rng)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Val: equal number of mc / yesno / open questions, spread over frames.
    pool = defaultdict(list)
    for f in val_frames:
        for qa in f["qas"]:
            pool[qa["type"]].append((f, qa))
    per_type = args.val_questions // max(1, len(pool))
    val_items = []
    for t, items in sorted(pool.items()):
        rng.shuffle(items)
        val_items.extend(items[:per_type])
    with open(args.out_dir / "val.jsonl", "w", encoding="utf-8") as fh:
        for i, (f, qa) in enumerate(val_items):
            rec = {"id": i, "image": save_grid(f, grid_dir), "frame": f["frame"], "night": f["night"], **qa}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "scenes_total": len(scenes), "val_scenes": len(val_scenes),
        "train_frames": len(train_frames), "train_qas": sum(min(len(f["qas"]), args.qa_per_frame) for f in train_frames),
        "val_frames": len(val_frames), "val_questions": len(val_items),
        "val_by_type": Counter(qa["type"] for _, qa in val_items),
        "val_by_category": Counter(qa["category"] for _, qa in val_items),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
