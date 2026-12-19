# VLM results: Qwen2.5-VL-3B on DriveLM-nuScenes (held-out scenes)

Both models are scored on the same 300 held-out questions, with the same 4-bit base model and prompt.

| Metric | Zero-shot | QLoRA fine-tuned | Delta |
|---|---|---|---|
| Yes/no accuracy, % (n=150) | 34.7 | 86.0 | +51.3 |
| Open answers ROUGE-L (n=150) | 5.4 | 63.9 | +58.5 |
| Open answers BLEU | 2.5 | 41.7 | +39.2 |

## Closed-question accuracy by DriveLM category

| Category | n | Zero-shot | Fine-tuned |
|---|---|---|---|
| perception | 130 | 53.1 | 85.9 |
| planning | 63 | 52.0 | 80.0 |
| prediction | 107 | 8.2 | 88.5 |

## Day vs. night (night = front camera mean brightness < 50/255)

| Lighting | n | Zero-shot | Fine-tuned |
|---|---|---|---|
| day | 276 | 35.2 | 87.0 |
| night | 24 | 27.3 | 72.7 |

## Failure cases

_Fill in from predictions.jsonl: e.g. night scenes, occluded pedestrians, objects referenced in rear cameras._
