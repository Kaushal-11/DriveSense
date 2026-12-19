"""Text embeddings for memory search.

Uses fastembed (ONNX on CPU, no torch needed). Default is a multilingual MiniLM because drivers talk
German and English; I started with bge-small-en and German requests only found the right memory 63% of
the time. Set DRIVESENSE_EMBED_MODEL to try another 384-dim model. If fastembed isn't installed it falls
back to a hashed bag-of-words vector, which is only good enough for the tests.
"""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

import numpy as np

DIM = 384
MODEL = os.environ.get("DRIVESENSE_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@lru_cache(maxsize=1)
def _model():
    try:
        from fastembed import TextEmbedding
    except ImportError:
        return None
    return TextEmbedding(MODEL)


def _hashed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for w in re.findall(r"[a-zäöüß0-9]+", text.lower()):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def embed(texts: list[str], fake: bool = False) -> np.ndarray:
    model = None if fake else _model()
    if model is None:
        return np.stack([_hashed(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)
    vecs = np.array(list(model.embed(texts)), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def backend() -> str:
    return "fastembed:" + MODEL if _model() is not None else "hashed bag-of-words (fallback)"
