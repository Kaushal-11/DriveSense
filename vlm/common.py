"""Shared helpers for the DriveLM VLM pipeline: camera grid, prompts, answer parsing."""
from __future__ import annotations

import re

from PIL import Image, ImageDraw

# The six nuScenes cameras are packed into one 3x2 grid, so the 3B model sees the
# whole surround view in a single image (about 860 visual tokens).
CAMERA_GRID = [
    ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"],
    ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"],
]
CAMERAS = [c for row in CAMERA_GRID for c in row]
TILE_W, TILE_H = 448, 252  # 1600x900 camera frames scaled to 28%
GRID_W, GRID_H = TILE_W * 3, TILE_H * 2

SYSTEM_PROMPT = (
    "You are a driving assistant that answers questions about the scene around the ego vehicle. "
    "The image is a 3x2 grid of the six surround cameras. Top row, left to right: CAM_FRONT_LEFT, "
    "CAM_FRONT, CAM_FRONT_RIGHT. Bottom row: CAM_BACK_LEFT, CAM_BACK, CAM_BACK_RIGHT. "
    "Objects are referenced as <id,camera,x,y>, where x,y are pixel coordinates in the original "
    "1600x900 image of that camera. Answer concisely. For multiple-choice questions answer with "
    "the option letter only. For yes/no questions start with Yes or No."
)


def make_camera_grid(paths: dict[str, str]) -> Image.Image:
    """Paste the six camera images into one labelled grid image."""
    grid = Image.new("RGB", (GRID_W, GRID_H))
    draw = ImageDraw.Draw(grid)
    for r, row in enumerate(CAMERA_GRID):
        for c, cam in enumerate(row):
            x, y = c * TILE_W, r * TILE_H
            path = paths.get(cam)
            if path:
                with Image.open(path) as im:
                    grid.paste(im.convert("RGB").resize((TILE_W, TILE_H), Image.BILINEAR), (x, y))
            draw.rectangle([x, y, x + 7 * len(cam), y + 13], fill=(0, 0, 0))
            draw.text((x + 3, y + 1), cam, fill=(255, 230, 0))
    return grid


_MC_RE = re.compile(r"following options|\bA\.\s.+\bB\.\s", re.I | re.S)


def first_word(text: str) -> str:
    m = re.match(r"\s*([A-Za-z]+)", text or "")
    return m.group(1).lower() if m else ""


def question_type(question: str, answer: str) -> str:
    """Classify a DriveLM QA pair as 'mc', 'yesno' or 'open'."""
    if _MC_RE.search(question):
        return "mc"
    if first_word(answer) in ("yes", "no"):
        return "yesno"
    return "open"


def parse_choice(text: str) -> str | None:
    """Extract an option letter A-D from a model answer."""
    text = (text or "").strip()
    m = re.match(r"\(?([A-D])\b", text)
    if m:
        return m.group(1)
    m = re.search(r"answer is:?\s*\(?([A-D])\b", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-D])\b", text)
    return m.group(1) if m else None


def is_correct(pred: str, gold: str, qtype: str) -> bool | None:
    """Exact-answer correctness for closed questions; None for open questions."""
    if qtype == "mc":
        return parse_choice(pred) is not None and parse_choice(pred) == parse_choice(gold)
    if qtype == "yesno":
        return first_word(pred) == first_word(gold)
    return None


def build_messages(question: str, answer: str | None = None) -> list[dict]:
    """Chat messages for one image + question (and optional answer)."""
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def build_multiturn(qas: list[dict]) -> list[dict]:
    """One image, several QA turns: the image is encoded once per training sample."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    for i, qa in enumerate(qas):
        content = [{"type": "text", "text": qa["q"]}]
        if i == 0:
            content.insert(0, {"type": "image"})
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": qa["a"]}]})
    return msgs
