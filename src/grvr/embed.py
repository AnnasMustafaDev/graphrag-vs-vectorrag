"""Text embeddings through the OpenAI API, cached on disk. Every pipeline uses the same embedder."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import openai

from grvr.config import EmbedConfig
from grvr.llm.base import DiskCache, price
from grvr.types import Usage


class Embedder:
    def __init__(self, cfg: EmbedConfig, cache_dir: Path | None = None):
        self.model = cfg.model
        self.batch_size = cfg.batch_size
        self._client = openai.OpenAI(max_retries=5)
        self._cache = DiskCache(cache_dir / "embed.sqlite") if cache_dir else None
        self.total = Usage()  # embedding spend, reported next to LLM spend
        self._lock = threading.Lock()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-normalised vectors, one row per text, so a dot product is cosine similarity."""
        out: list[list[float] | None] = [None] * len(texts)
        todo: list[int] = []
        for i, t in enumerate(texts):
            hit = self._cache.get(self._key(t)) if self._cache else None
            if hit:
                out[i] = json.loads(hit)
            else:
                todo.append(i)
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=[texts[i] for i in batch])
            with self._lock:
                self.total.add(
                    Usage(
                        input_tokens=resp.usage.total_tokens,
                        calls=1,
                        cost_usd=price(self.model, resp.usage.total_tokens, 0),
                    )
                )
            for i, item in zip(batch, resp.data, strict=True):
                out[i] = item.embedding
                if self._cache:
                    self._cache.put(self._key(texts[i]), json.dumps(item.embedding))
        arr = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)
