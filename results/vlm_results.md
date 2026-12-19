# VLM results: Qwen2.5-VL-3B on DriveLM-nuScenes (held-out scenes)

All models answer the same 300 held-out questions (150 yes/no, 150 open) from 69 scenes never seen in
training, with the same 4-bit base model and prompt. QLoRA: r=16, alpha=32, 1 epoch, bf16, 2x T4 (Kaggle).

| Metric | Zero-shot | Fine-tuned, 800 frames | Fine-tuned, 1500 frames |
|---|---|---|---|
| Yes/no accuracy, % (n=150) | 34.7 | 79.3 | **86.0** |
| Open answers ROUGE-L (n=150) | 5.4 | 63.4 | **63.9** |
| Open answers BLEU | 2.5 | 36.6 | **41.7** |
| Open answers, LLM judge (0-10) | 2.1 | **6.0** | 5.9 |
| Open answers, exact match (n=150) | 0 | 57 | 56 |
| Training time (2x T4) | - | 1.9 h | 3.4 h |
| Final training loss (mean over the epoch) | - | 0.55 | 0.46 |

Adapters: [800 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora) ·
[1500 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500).
Per-run tables, answers and loss curves: [frames800/](frames800/), [frames1500/](frames1500/),
zero-shot answers in [zero_shot/](zero_shot/).

## Yes/no accuracy by DriveLM category

| Category | n | Zero-shot | 800 frames | 1500 frames |
|---|---|---|---|---|
| perception | 64 | 53.1 | 82.8 | 85.9 |
| planning | 25 | 52.0 | 48.0 | **80.0** |
| prediction | 61 | 8.2 | 88.5 | 88.5 |
| night scenes (front camera brightness < 50) | 11 | 27.3 | 72.7 | 72.7 |

## 800 vs. 1500 frames (same questions, paired)

- Going from 800 to 1500 frames fixed 13 yes/no answers and broke 3 (exact McNemar test, p = 0.02), so the
  +6.7 point gain is unlikely to be noise, even on 150 questions.
- Almost all of the gain is in **planning**: "Is X an object the ego vehicle should consider?" went from 7/20 to
  16/20. Perception rose slightly and prediction was unchanged. Planning needs the most context (which objects
  matter for the ego car), and it benefited most from more examples.
- Open answers barely moved (ROUGE-L +0.5, exact match 57 vs. 56); BLEU rose 5 points. The answer style was
  already learned at 800 frames.
- Night accuracy did not change (8/11 in both runs); more daytime-heavy data does not fix night scenes.

## What the numbers mean

- **Zero-shot fails mostly on format and bias.** It answers "Yes" 89 times when only 71 answers are yes, and 25 of
  150 yes/no answers are not yes/no at all (for "Is X a traffic sign or a road barrier?" it replies
  "road barrier"). That explains its 8% on prediction questions.
- **Part of the prediction gain is learning DriveLM's answer priors.** For "Is X a traffic sign or a road
  barrier?" 20 of 21 gold answers are "No"; for "Would X be in the moving direction of the ego vehicle?" 16 of
  20 are "No". A constant "No" scores about as well on these templates as both fine-tuned models.
- **Both fine-tuned models lean towards "No"** (800: 54, 1500: 59 predicted "Yes" against 71 gold "Yes").
- **ROUGE-L is inflated by DriveLM's short, templated answers** ("Low.", "None, no, none."), which the models
  learned to copy.
- **The LLM judge agrees that the open answers improved, but did not separate the two fine-tuned runs** (6.0 vs.
  5.9). The judge is Qwen3-4B-Instruct (text only): it compares each answer with the reference answer on a 0-10
  scale, without seeing the image. It is a rough check on meaning that does not depend on exact wording, not a
  measure of visual correctness.

## Failure cases (1500 frames, 21 wrong yes/no answers)

| Failure | Evidence |
|---|---|
| **Missed objects (false "No")**: 16 of 21 errors | "Are there traffic cones to the front / back left / back of the ego car?" all answered "No" (gold "Yes"); also missed moving trucks and buses behind the car, barriers to the back right, and motorcycles without riders. Small objects and objects in the rear cameras are missed most. |
| Moving-direction prediction | "Would X be in the moving direction of the ego vehicle?" 4 of 20 wrong, all false "No". |
| Which objects matter for planning | "Is X an object the ego vehicle should consider?" 4 of 20 wrong, in both directions. |
| Night scenes | "Is there any traffic element in the front view?" at night: "No, there are no traffic elements" (gold "Yes"). Night accuracy stays at 73% vs. 87% by day. |
| Collision reasoning | "What actions can lead to a collision with X (behind the car)?" answered "Back up." where the gold says no action leads to a collision. |

## Caveats

- Base model: `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b8`, loaded in 4-bit NF4.
- Validation set = held-out scenes from DriveLM's train file (the official val file has no answers).
- The 800- and 1500-frame runs were compared on the same questions used to report results; there is no
  separate test set.
- 150 yes/no questions: a single question is 0.7 points; night (n=11) and planning (n=25) results are noisy.
- DriveLM's train file has no multiple-choice questions, so only yes/no and open answers are scored.
