"""Frozen sentence embeddings, description chunking and pooling (Step 4)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from text import html_word_spans


class Embedder:
    """Frozen sentence-transformers model with an on-disk cache keyed by text hash."""

    def __init__(self, model_name: str, batch_size: int = 128, max_seq_length: int = 512,
                 cache_dir: Path | None = None, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        from config import get_device
        device = device or get_device()
        kw = {"torch_dtype": torch.float16} if device == "cuda" else {}
        self.model = SentenceTransformer(model_name, device=device, model_kwargs=kw)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()
        self.cache_dir = cache_dir
        self._cache: dict[str, np.ndarray] = {}
        self._load_cache()

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if self.cache_dir and (self.cache_dir / "keys.json").exists():
            keys = json.loads((self.cache_dir / "keys.json").read_text())
            arr = np.load(self.cache_dir / "embs.npy")
            self._cache = dict(zip(keys, arr))

    def save_cache(self) -> None:
        if not self.cache_dir:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = list(self._cache)
        (self.cache_dir / "keys.json").write_text(json.dumps(keys))
        np.save(self.cache_dir / "embs.npy", np.stack([self._cache[k] for k in keys]).astype(np.float16))

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised embeddings; empty strings map to the zero vector."""
        keys = [self._key(t) for t in texts]
        todo = list({k: t for k, t in zip(keys, texts) if t.strip() and k not in self._cache}.items())
        if todo:
            embs = self.model.encode([t for _, t in todo], batch_size=self.batch_size,
                                     normalize_embeddings=True, show_progress_bar=len(todo) > 2000)
            for (k, _), e in zip(todo, embs):
                self._cache[k] = e.astype(np.float32)
        zero = np.zeros(self.dim, dtype=np.float32)
        return np.stack([self._cache[k].astype(np.float32) if t.strip() else zero for k, t in zip(keys, texts)])


def word_chunks(n_words: int, size: int) -> list[tuple[int, int]]:
    """Consecutive word-index ranges of at most `size` words."""
    return [(i, min(i + size, n_words)) for i in range(0, n_words, size)]


def chunk_texts(raw: str, size: int, keep: np.ndarray | None = None) -> list[str]:
    """Text of each chunk of HTML words; with `keep`, words where keep is False are dropped."""
    ws = html_word_spans(raw)
    out = []
    for a, b in word_chunks(len(ws), size):
        out.append(" ".join(raw[ws[i][0]:ws[i][1]] for i in range(a, b) if keep is None or keep[i]))
    return out


def weighted_pool(embs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean of chunk embeddings, re-normalised; zero vector if all weights are 0."""
    if len(embs) == 0 or weights.sum() <= 1e-9:
        return np.zeros(embs.shape[1] if embs.ndim == 2 else 0, dtype=np.float32)
    v = (embs * weights[:, None]).sum(0) / weights.sum()
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v).astype(np.float32)


def chunk_weights(p_junk: np.ndarray, size: int) -> np.ndarray:
    """Chunk weight = mean (1 - p_junk) of its words."""
    return np.array([float(np.mean(1 - p_junk[a:b])) for a, b in word_chunks(len(p_junk), size)])


def title_filter_weights(chunk_embs: np.ndarray, title_emb: np.ndarray, tau: float) -> np.ndarray:
    """1 for chunks whose cosine similarity to the title is >= tau, else 0 (no tagger)."""
    if len(chunk_embs) == 0:
        return np.zeros(0)
    return (chunk_embs @ title_emb >= tau).astype(float)
