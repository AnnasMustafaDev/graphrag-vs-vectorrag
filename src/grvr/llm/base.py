"""One small interface over every model provider, with a disk cache and token/cost accounting.

Cached results keep the usage of the original call, so a rerun reports the same cost as the first run.
Latency measurements are taken with the cache off (see runner.py).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from grvr.config import LLMConfig
from grvr.types import Usage

# USD per million tokens (input, output). Check the providers' pricing pages before publishing results.
# A model missing here is reported at $0, so add it before a real run.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def price(model: str, input_tokens: int, output_tokens: int) -> float:
    inp, out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * inp + output_tokens * out) / 1_000_000


class LLMResult(BaseModel):
    text: str
    usage: Usage
    cached: bool = False

    def parsed(self) -> dict:
        return json.loads(self.text)


class Provider(Protocol):
    model: str

    def complete(self, system: str, prompt: str, schema: dict | None) -> LLMResult: ...


class DiskCache:
    """A tiny SQLite key-value store; safe to share between threads."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (key, value))
            self._db.commit()


class LLM:
    """The object pipelines use. Wraps a provider with caching and running usage totals."""

    def __init__(self, provider: Provider, cache: DiskCache | None = None):
        self.provider = provider
        self.cache = cache
        self.total = Usage()
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.provider.model

    def complete(self, system: str, prompt: str, schema: dict | None = None) -> LLMResult:
        key = hashlib.sha256(
            json.dumps([self.provider.model, system, prompt, schema], sort_keys=True).encode()
        ).hexdigest()
        if self.cache and (hit := self.cache.get(key)):
            result = LLMResult.model_validate_json(hit)
            result.cached = True
        else:
            result = self.provider.complete(system, prompt, schema)
            if self.cache:
                self.cache.put(key, result.model_dump_json())
        with self._lock:
            self.total.add(result.usage)
        return result


def make_llm(cfg: LLMConfig, cache_dir: Path | None) -> LLM:
    if cfg.provider == "openai":
        from grvr.llm.openai_provider import OpenAIProvider

        provider: Provider = OpenAIProvider(cfg)
    elif cfg.provider == "anthropic":
        from grvr.llm.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider(cfg)
    elif cfg.provider == "fake":
        from grvr.llm.fake import FakeProvider

        provider = FakeProvider()
    else:
        raise ValueError(f"Unknown LLM provider {cfg.provider!r}; use openai, anthropic or fake")
    cache = DiskCache(cache_dir / "llm.sqlite") if cache_dir else None
    return LLM(provider, cache)
