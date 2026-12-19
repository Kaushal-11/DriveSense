# VLM results: Qwen2.5-VL-3B on DriveLM-nuScenes (held-out scenes)

All three models answer the same 300 questions (150 yes/no, 150 open) from 69 scenes that weren't used for
training, with the same 4-bit base model and the same prompt. QLoRA r=16, alpha=32, 1 epoch, bf16, 2x T4 on Kaggle.

| Metric | Zero-shot | Fine-tuned, 800 frames | Fine-tuned, 1500 frames |
|---|---|---|---|
| Yes/no accuracy, % (n=150) | 34.7 | 79.3 | **86.0** |
| Open answers ROUGE-L (n=150) | 5.4 | 63.4 | **63.9** |
| Open answers BLEU | 2.5 | 36.6 | **41.7** |
| Open answers, LLM judge (0-10) | 2.1 | **6.0** | 5.9 |
| Open answers, exact match (n=150) | 0 | 57 | 56 |
| Training time (2x T4) | - | 1.9 h | 3.4 h |
| Final training loss (mean over the epoch) | - | 0.55 | 0.46 |

Adapters: [800 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora),
[1500 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500).
Per-run tables, all answers and loss logs are in [frames800/](frames800/), [frames1500/](frames1500/) and
[zero_shot/](zero_shot/).

## Yes/no accuracy by DriveLM category

| Category | n | Zero-shot | 800 frames | 1500 frames |
|---|---|---|---|---|
| perception | 64 | 53.1 | 82.8 | 85.9 |
| planning | 25 | 52.0 | 48.0 | **80.0** |
| prediction | 61 | 8.2 | 88.5 | 88.5 |
| night scenes (front camera brightness < 50) | 11 | 27.3 | 72.7 | 72.7 |

## 800 vs 1500 frames

Same questions, so I compared the answers pair by pair. 1500 frames fixed 13 yes/no answers and broke 3. With
an exact McNemar test that's p = 0.02, so the +6.7 points are probably not just noise, even with only 150
questions.

Almost all of the gain is planning. "Is X an object the ego vehicle should consider?" went from 7/20 to 16/20.
Perception went up a bit and prediction didn't change. My guess is that planning needs the most context
(which objects actually matter for the ego car), so it gained the most from extra examples.

The open answers barely changed (ROUGE-L +0.5, exact match 57 vs 56). BLEU went up 5 points. The answer style
was already learned at 800 frames.

Night stayed at 8/11 in both runs. More of the same mostly-daytime data doesn't help there.

## Notes on the numbers

The zero-shot model mostly fails on format and bias. It says "Yes" 89 times when only 71 answers are yes, and
25 of the 150 yes/no answers aren't yes/no at all (for "Is X a traffic sign or a road barrier?" it just says
"road barrier"). That's why it gets 8% on prediction.

Part of the prediction gain is just learning DriveLM's priors. For "Is X a traffic sign or a road barrier?"
20 of 21 gold answers are "No", and for "Would X be in the moving direction of the ego vehicle?" it's 16 of 20.
Always answering "No" would score about as well as either fine-tuned model on those two templates.

Both fine-tuned models lean towards "No" (54 and 59 predicted "Yes" vs 71 in the gold answers).

ROUGE-L looks better than it is because DriveLM's open answers are short and templated ("Low.",
"None, no, none.") and the models learned to copy the templates.

The LLM judge also says the open answers got much better, but it can't tell the two fine-tuned runs apart
(6.0 vs 5.9). The judge is Qwen3-4B-Instruct, text only: it compares each answer to the reference on a 0-10
scale without seeing the image. So it checks meaning without caring about exact wording, but it can't check
whether the answer is visually right.

## Where the 1500-frame model fails (21 wrong yes/no answers)

| Failure | Examples |
|---|---|
| Missed objects (false "No"), 16 of 21 | "Are there traffic cones to the front / back left / back of the ego car?" all answered "No" (gold "Yes"). Also missed moving trucks and buses behind the car, barriers to the back right, and motorcycles without riders. Mostly small objects and things in the rear cameras. |
| Moving-direction prediction | "Would X be in the moving direction of the ego vehicle?" 4 of 20 wrong, all false "No". |
| Which objects matter for planning | "Is X an object the ego vehicle should consider?" 4 of 20 wrong, both ways. |
| Night | "Is there any traffic element in the front view?" at night: "No, there are no traffic elements" (gold "Yes"). Night accuracy is 73% vs 87% during the day. |
| Collision reasoning | "What actions can lead to a collision with X (behind the car)?" answered "Back up." when the gold answer is that no action leads to a collision. |

## Caveats

- Base model: `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b8`, loaded in 4-bit NF4.
- The val set is held-out scenes from DriveLM's train file, because the official val file has no answers.
- I compared 800 vs 1500 frames on the same questions I report results on. There's no separate test set.
- With 150 yes/no questions, one question is 0.7 points. Night (n=11) and planning (n=25) are noisy.
- DriveLM's train file has no multiple-choice questions, so only yes/no and open answers are scored.
