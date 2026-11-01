"""Loader for the HippoRAG 2 benchmark release (huggingface.co/datasets/osunlp/HippoRAG_2).

Phase 1 work: download the files, confirm their fields, and map them to Corpus and Questions here.
"""

from __future__ import annotations

from grvr.types import Dataset


def load_hipporag2(subset: str) -> Dataset:
    raise NotImplementedError(
        f"The HippoRAG 2 loader ({subset}) arrives in Phase 1. Use data.source: fixture for now."
    )
