"""P1 (naive) and P2 (strong) vector retrieval.

Both rank chunks, then hand over the chunks' whole parent passages in rank order. Gold labels are per
passage, so recall is measured the same way for every pipeline, graph pipelines included.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from grvr.chunking import Chunk, fixed_chunks, semantic_chunks
from grvr.pipelines.base import Pipeline, register
from grvr.rerank import rerank
from grvr.types import Dataset, Passage, Question, Retrieved
from grvr.vector_index import chunk_count, vector_search, write_chunks, write_passages

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def passages_in_order(passage_ids: list[str], passages: dict[str, Passage]) -> list[Passage]:
    seen, out = set(), []
    for pid in passage_ids:
        if pid not in seen and pid in passages:
            seen.add(pid)
            out.append(passages[pid])
    return out


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: each list gives an item 1 / (k + rank); the scores are summed."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


class _VectorBase(Pipeline):
    method = "fixed"

    def make_chunks(self, dataset: Dataset) -> list[Chunk]:
        raise NotImplementedError

    def index(self, dataset: Dataset) -> None:
        self.corpus = dataset.corpus.name
        self.passages = dataset.corpus.by_id()
        self.chunks = {c.id: c for c in self.make_chunks(dataset)}
        store = self.s.store
        if chunk_count(store, self.method, self.corpus) != len(self.chunks):  # skip work already in Neo4j
            write_passages(store, dataset.corpus)
            chunk_list = list(self.chunks.values())
            write_chunks(
                store,
                self.method,
                self.corpus,
                chunk_list,
                self.s.embedder.embed([c.text for c in chunk_list]),
            )

    def search(self, question: Question, k: int) -> list[dict]:
        vec = self.s.embedder.embed([question.text])[0]
        return vector_search(self.s.store, self.method, self.corpus, vec, k)


@register
class NaiveVector(_VectorBase):
    """P1: fixed-size chunks, dense search, top-k. The common tutorial setup."""

    name = "naive"
    method = "fixed"

    def make_chunks(self, dataset: Dataset) -> list[Chunk]:
        return fixed_chunks(dataset.corpus.passages)

    def retrieve(self, question: Question) -> Retrieved:
        hits = self.search(question, k=self.cfg.retrieval.top_k * 4)
        ranked = passages_in_order([h["passage_id"] for h in hits], self.passages)
        return self.fit_budget(ranked[: self.cfg.retrieval.top_k])


@register
class StrongVector(_VectorBase):
    """P2: semantic chunks, BM25 + dense fused with RRF, then an LLM reranker. A production-grade baseline."""

    name = "hybrid"
    method = "semantic"
    candidates = 30

    def make_chunks(self, dataset: Dataset) -> list[Chunk]:
        return semantic_chunks(dataset.corpus.passages, self.s.embedder)

    def index(self, dataset: Dataset) -> None:
        super().index(dataset)
        self.chunk_ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[c].text) for c in self.chunk_ids])

    def retrieve(self, question: Question) -> Retrieved:
        dense = [h["chunk_id"] for h in self.search(question, k=50)]
        scores = self.bm25.get_scores(tokenize(question.text))
        sparse = [self.chunk_ids[i] for i in scores.argsort()[::-1][:50]]
        fused = rrf([dense, sparse])[: self.candidates]
        order = rerank(self.s.llm, question.text, [self.chunks[c].text for c in fused])
        ranked = passages_in_order([self.chunks[fused[i]].passage_id for i in order], self.passages)
        return self.fit_budget(ranked[: self.cfg.retrieval.top_k])
