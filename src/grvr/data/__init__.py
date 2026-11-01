"""Dataset loaders. Every source becomes the same Dataset (a Corpus plus Questions)."""

from __future__ import annotations

import random

from grvr.config import DataConfig
from grvr.types import Dataset


def load_dataset(cfg: DataConfig) -> Dataset:
    if cfg.source == "fixture":
        from grvr.data.fixture import fixture_dataset

        ds = fixture_dataset()
    elif cfg.source.startswith("hipporag2:"):
        from grvr.data.hipporag2 import load_hipporag2

        ds = load_hipporag2(cfg.source.split(":", 1)[1])
    else:
        raise ValueError(f"Unknown data source {cfg.source!r}")
    return subsample(ds, cfg.max_questions, cfg.seed)


def subsample(ds: Dataset, n: int | None, seed: int) -> Dataset:
    """Keep n questions (seeded). The corpus stays whole, so the distractor passages remain."""
    if n is None or n >= len(ds.questions):
        return ds
    questions = random.Random(seed).sample(ds.questions, n)
    return Dataset(corpus=ds.corpus, questions=questions)
