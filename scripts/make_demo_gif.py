"""Build assets/demo.gif from recorded evaluation outputs (no GPU, no model calls).

VLM part: held-out DriveLM questions with the answers stored in results/*/predictions.jsonl and the
camera grids in data/processed/grids (created by vlm/prepare_drivelm.py).
Vehicle part: the demo commands as printed in notebooks/kaggle_02_function_calling_run.ipynb.

    python scripts/make_demo_gif.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "demo.gif"
W, H = 1280, 720
VLM_IDS = [396, 286]          # question ids in the held-out set
COMMANDS = ["Mir ist kalt", "Open the trunk", "Set the temperature to 50 degrees"]

BG, PANEL, TEXT, MUTED = (17, 24, 39), (31, 41, 55), (243, 244, 246), (156, 163, 175)
GREEN, RED, BLUE, AMBER = (52, 211, 153), (248, 113, 113), (96, 165, 250), (251, 191, 36)


def font(name: str, size: int, fallback: str = "DejaVuSans.ttf") -> ImageFont.FreeTypeFont:
    for f in (name, f"C:/Windows/Fonts/{name}", fallback):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE = font("segoeuib.ttf", 34, "DejaVuSans-Bold.ttf")
F_H = font("segoeuib.ttf", 24, "DejaVuSans-Bold.ttf")
F = font("segoeui.ttf", 22)
F_SMALL = font("segoeui.ttf", 17)
F_MONO = font("consola.ttf", 22, "DejaVuSansMono.ttf")
F_BIG = font("segoeuib.ttf", 40, "DejaVuSans-Bold.ttf")


def canvas(section: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((24, 14), "DriveSense", font=F_H, fill=TEXT)
    d.text((170, 17), section, font=F_SMALL, fill=MUTED)
    d.text((W - 24, H - 10), "Recorded outputs from the evaluation runs, not a live recording",
           font=F_SMALL, fill=MUTED, anchor="rd")
    return im, d


def wrap(d: ImageDraw.ImageDraw, text: str, f, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        test = f"{cur} {word}".strip()
        if d.textlength(test, font=f) <= width:
            cur = test
        else:
            lines.append(cur)
            cur = word
    return lines + [cur] if cur else lines


# ---------------------------------------------------------------- slides
def title_slide() -> list[tuple[Image.Image, int]]:
    im, d = canvas("")
    d.text((W // 2, 250), "DriveSense", font=font("segoeuib.ttf", 64, "DejaVuSans-Bold.ttf"),
           fill=TEXT, anchor="mm")
    d.text((W // 2, 330), "1. A driving-scene VLM: Qwen2.5-VL-3B, QLoRA fine-tuned on DriveLM-nuScenes",
           font=F, fill=BLUE, anchor="mm")
    d.text((W // 2, 370), "2. An LLM that controls vehicle functions through 40 COVESA VSS signals, with a safety check",
           font=F, fill=AMBER, anchor="mm")
    return [(im, 3500)]


def vlm_slides(preds: dict[str, dict[int, dict]]) -> list[tuple[Image.Image, int]]:
    frames = []
    for qid in VLM_IDS:
        ft = preds["ft"][qid]
        grid = Image.open(ROOT / "data" / "processed" / ft["image"]).convert("RGB")
        grid = grid.resize((1120, 420), Image.LANCZOS)
        stages = []
        for stage in range(3):
            im, d = canvas("Part 1 · scene question on six surround cameras (held-out scene)")
            im.paste(grid, ((W - 1120) // 2, 56))
            y = 490
            d.text((80, y), "Q:", font=F_H, fill=MUTED)
            d.text((120, y), ft["q"], font=F_H, fill=TEXT)
            y += 46
            rows = [("Zero-shot base model", preds["zs"][qid]["pred"], RED, "wrong"),
                    ("Fine-tuned (QLoRA, 1500 frames)", ft["pred"], GREEN, "correct")]
            for label, ans, color, verdict in rows[:stage]:
                d.text((80, y), label, font=F, fill=MUTED)
                d.text((440, y), ans, font=F_H, fill=color)
                d.text((W - 80, y), verdict, font=F, fill=color, anchor="ra")
                y += 40
            if stage == 2:
                d.text((80, y), "Reference answer", font=F, fill=MUTED)
                d.text((440, y), ft["a"], font=F, fill=TEXT)
            stages.append((im, 1800 if stage < 2 else 4200))
        frames += stages
    return frames


def vehicle_slides(results: dict[str, dict]) -> list[tuple[Image.Image, int]]:
    frames = []
    for cmd in COMMANDS:
        r = results[cmd]
        for stage in range(3):
            im, d = canvas("Part 2 · voice command to vehicle function (Qwen3-4B + VSS safety check)")
            d.text((80, 80), "Driver:", font=F_H, fill=MUTED)
            d.text((190, 72), f"\u201c{cmd}\u201d", font=F_BIG, fill=TEXT)
            y = 160
            if stage >= 1:
                d.rounded_rectangle((60, y, W - 60, y + 230), 12, fill=PANEL)
                d.text((84, y + 14), "LLM tool calls  \u2192  VSS range and safety check", font=F_H, fill=BLUE)
                yy = y + 60
                if not r["calls"]:
                    d.text((84, yy), "no tool call", font=F_MONO, fill=MUTED)
                    yy += 34
                for c in r["calls"]:
                    sig = c["signal"].replace("Vehicle.", "")
                    d.text((84, yy), f"{sig} = {json.dumps(c['requested'])}", font=F_MONO, fill=TEXT)
                    ok = c["status"] == "executed"
                    d.text((W - 84, yy), "executed" if ok else "BLOCKED", font=F_MONO,
                           fill=GREEN if ok else RED, anchor="ra")
                    yy += 34
                    if not ok and c.get("reason"):
                        for line in wrap(d, c["reason"], F_SMALL, W - 200):
                            d.text((110, yy), line, font=F_SMALL, fill=RED)
                            yy += 24
                if r.get("reply"):
                    for line in wrap(d, "Assistant: " + r["reply"], F, W - 170)[:3]:
                        d.text((84, yy + 6), line, font=F, fill=AMBER)
                        yy += 30
            if stage >= 2:
                y2 = 420
                d.rounded_rectangle((60, y2, W - 60, y2 + 230), 12, fill=PANEL)
                d.text((84, y2 + 14), "Mock vehicle state (car driving at 50 km/h)", font=F_H, fill=BLUE)
                yy = y2 + 60
                if not r["changes"]:
                    d.text((84, yy), "unchanged: nothing unsafe or out of range was executed", font=F_MONO, fill=GREEN)
                for sig, (old, new) in r["changes"].items():
                    d.text((84, yy), sig.replace("Vehicle.", ""), font=F_MONO, fill=TEXT)
                    d.text((W - 84, yy), f"{json.dumps(old)} \u2192 {json.dumps(new)}", font=F_MONO,
                           fill=GREEN, anchor="ra")
                    yy += 34
            frames.append((im, 1600 if stage < 2 else 4500))
    return frames


def results_slide(fc_md: str) -> list[tuple[Image.Image, int]]:
    im, d = canvas("Measured results")
    def metric(pattern: str) -> str:
        m = re.search(pattern, fc_md)
        return m.group(1) if m else "?"
    rows = [
        ("VLM yes/no accuracy, 150 held-out questions", "34.7%  \u2192  86.0%", BLUE),
        ("VLM open answers, ROUGE-L", "5.4  \u2192  63.9", BLUE),
        ("Vehicle commands, call accuracy (300, EN + DE)", metric(r"Call accuracy, all commands[^|]*\| ([\d.]+%)"), AMBER),
        ("Unsafe / out-of-range commands rejected", metric(r"Rejection rate[^|]*\| ([\d.]+%)"), AMBER),
        ("Unsafe LLM calls blocked by the VSS check", metric(r"blocked by the VSS validator \| (\d+) of"), AMBER),
        ("Median command latency (one T4 GPU, vLLM)", metric(r"Median latency \| (\d+ ms)"), AMBER),
    ]
    y = 140
    for label, value, color in rows:
        d.text((120, y), label, font=F, fill=TEXT)
        d.text((W - 120, y - 6), value, font=F_BIG, fill=color, anchor="ra")
        y += 80
    return [(im, 5000)]


# ---------------------------------------------------------------- data
def load_preds() -> dict[str, dict[int, dict]]:
    def load(p):
        return {r["id"]: r for r in map(json.loads, open(ROOT / p, encoding="utf-8"))}
    return {"zs": load("results/zero_shot/predictions.jsonl"),
            "ft": load("results/frames1500/fine_tuned/predictions.jsonl")}


def load_vehicle_outputs() -> dict[str, dict]:
    nb = json.load(open(ROOT / "notebooks" / "kaggle_02_function_calling_run.ipynb", encoding="utf-8"))
    out = {}
    for cell in nb["cells"]:
        src = "".join(cell.get("source", ""))
        cmd = next((c for c in COMMANDS if f'vehicle.agent "{c}"' in src), None)
        if not cmd:
            continue
        text = "".join("".join(o.get("text", "")) for o in cell.get("outputs", []))
        body, _, changes = text.partition("State changes:")
        result = json.loads(body[body.index("{"):])
        result["changes"] = json.loads(changes)
        out[cmd] = result
    missing = set(COMMANDS) - set(out)
    assert not missing, f"demo outputs not found in the run notebook: {missing}"
    return out


def main() -> None:
    frames = (title_slide() + vlm_slides(load_preds()) + vehicle_slides(load_vehicle_outputs())
              + results_slide((ROOT / "results" / "function_calling_results.md").read_text(encoding="utf-8")))
    OUT.parent.mkdir(exist_ok=True)
    images = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im, _ in frames]
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=[t for _, t in frames],
                   loop=0, optimize=True)
    total = sum(t for _, t in frames) / 1000
    print(f"wrote {OUT.relative_to(ROOT)}: {len(frames)} frames, {total:.0f} s, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
