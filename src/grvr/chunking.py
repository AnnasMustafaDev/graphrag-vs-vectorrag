"""Two ways to cut passages into searchable chunks. Chunks never cross passage boundaries, so every chunk
points back to exactly one passage (and its gold label)."""

from __future__ import annotations

import re

import numpy as np
from pydantic import BaseModel

from grvr.embed import Embedder
from grvr.types import Passage

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


class Chunk(BaseModel):
    id: str
    passage_id: str
    text: str


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def fixed_chunks(passages: list[Passage], words: int = 128, overlap: int = 32) -> list[Chunk]:
    """Sliding windows of `words` words with `overlap` words shared between neighbours."""
    chunks = []
    step = words - overlap
    for p in passages:
        tokens = f"{p.title}. {p.text}".split()
        starts = range(0, max(1, len(tokens) - overlap), step)
        for n, start in enumerate(starts):
            chunks.append(
                Chunk(id=f"{p.id}:f{n}", passage_id=p.id, text=" ".join(tokens[start : start + words]))
            )
    return chunks


def semantic_chunks(
    passages: list[Passage], embedder: Embedder, threshold: float = 0.35, max_words: int = 128
) -> list[Chunk]:
    """Group consecutive sentences while they stay on the same topic.

    A new chunk starts when the cosine similarity between neighbouring sentences drops below `threshold`
    (a topic shift) or when the chunk would grow past `max_words`. With text-embedding-3-small, neighbouring
    sentences in the dev corpus have a median similarity of 0.44 (25th percentile 0.34), so 0.35 splits only
    at clear topic changes; 0.55 would cut most passages into one-sentence chunks.
    """
    sentences_per_passage = [split_sentences(p.text) or [p.text] for p in passages]
    flat = [s for sents in sentences_per_passage for s in sents]
    vectors = embedder.embed(flat)
    chunks, cursor = [], 0
    for p, sents in zip(passages, sentences_per_passage, strict=True):
        vecs = vectors[cursor : cursor + len(sents)]
        cursor += len(sents)
        groups: list[list[str]] = [[sents[0]]]
        for i in range(1, len(sents)):
            similar = float(np.dot(vecs[i - 1], vecs[i])) >= threshold
            size = sum(len(s.split()) for s in groups[-1]) + len(sents[i].split())
            if similar and size <= max_words:
                groups[-1].append(sents[i])
            else:
                groups.append([sents[i]])
        for n, group in enumerate(groups):
            # the title keeps each chunk anchored to its subject ("He was born ..." alone is ambiguous)
            chunks.append(Chunk(id=f"{p.id}:s{n}", passage_id=p.id, text=f"{p.title}. {' '.join(group)}"))
    return chunks
