"""Load Qwen2.5-VL-3B (4-bit, optional LoRA adapter) and answer questions about camera grids."""
from __future__ import annotations

import os

import torch
from PIL import Image

from .common import GRID_H, GRID_W, build_messages

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = GRID_W * GRID_H  # keep the grid at full resolution (~860 visual tokens)


def compute_dtype() -> torch.dtype:
    """float16 on T4 (compute capability 7.5), bfloat16 on Ampere or newer.

    torch.cuda.is_bf16_supported() returns True on a T4 because PyTorch can *emulate* bf16,
    but emulated bf16 is far slower than the T4's native fp16 tensor cores, so check the
    hardware instead. Override with DRIVESENSE_DTYPE=fp16|bf16 (e.g. if fp16 gives a NaN loss).
    """
    forced = os.environ.get("DRIVESENSE_DTYPE", "auto").lower()
    if forced in ("fp16", "float16"):
        return torch.float16
    if forced in ("bf16", "bfloat16"):
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_processor(model_id: str = BASE_MODEL):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)


def load_model(model_id: str = BASE_MODEL, load_4bit: bool = True):
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    dtype = compute_dtype()
    quant = None
    if load_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head"],  # keep the vision tower in 16-bit
        )
    # One whole model per GPU. With Kaggle's 2 T4s, "auto" would split the model across both
    # (slow); under torchrun each process gets its own GPU via LOCAL_RANK.
    device_map = {"": int(os.environ.get("LOCAL_RANK", 0))} if torch.cuda.is_available() else "cpu"
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=quant, torch_dtype=dtype, device_map=device_map, attn_implementation="sdpa"
    )


class DriveVLM:
    def __init__(self, model_id: str = BASE_MODEL, adapter: str | None = None, load_4bit: bool = True):
        self.processor = load_processor(model_id)
        self.processor.tokenizer.padding_side = "left"
        self.model = load_model(model_id, load_4bit)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    @torch.inference_mode()
    def answer(self, images: list[Image.Image], questions: list[str], max_new_tokens: int = 96) -> list[str]:
        texts = [
            self.processor.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True)
            for q in questions
        ]
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        out = out[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]
