"""Chunks and their embeddings in Neo4j, one label and one vector index per chunking method.

(:Passage {id, title, text, corpus})
(:Chunk:FixedChunk | :Chunk:SemanticChunk {id, text, corpus, embedding})-[:PART_OF]->(:Passage)
"""

from __future__ import annotations

import numpy as np

from grvr.chunking import Chunk
from grvr.store import Store
from grvr.types import Corpus

LABELS = {"fixed": "FixedChunk", "semantic": "SemanticChunk"}
BATCH = 500


def index_name(method: str) -> str:
    return f"{method}_chunk_embedding"


def write_passages(store: Store, corpus: Corpus) -> None:
    store.setup_schema()
    rows = [{"id": p.id, "title": p.title, "text": p.text} for p in corpus.passages]
    for start in range(0, len(rows), BATCH):
        store.run(
            "UNWIND $rows AS r MERGE (p:Passage {id: r.id}) SET p.title = r.title, p.text = r.text, p.corpus = $corpus",
            rows=rows[start : start + BATCH],
            corpus=corpus.name,
        )


def chunk_count(store: Store, method: str, corpus: str) -> int:
    label = LABELS[method]
    return store.run(f"MATCH (c:{label} {{corpus: $corpus}}) RETURN count(c) AS n", corpus=corpus)[0]["n"]


def write_chunks(store: Store, method: str, corpus: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
    label = LABELS[method]
    store.run(
        f"CREATE VECTOR INDEX {index_name(method)} IF NOT EXISTS FOR (c:{label}) ON (c.embedding) "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(vectors.shape[1])}, "
        "`vector.similarity_function`: 'cosine'}}"
    )
    rows = [
        {"id": c.id, "pid": c.passage_id, "text": c.text, "vec": v.tolist()}
        for c, v in zip(chunks, vectors, strict=True)
    ]
    for start in range(0, len(rows), BATCH):
        store.run(
            f"UNWIND $rows AS r MERGE (c:Chunk:{label} {{id: r.id}}) "
            "SET c.text = r.text, c.corpus = $corpus, c.embedding = r.vec "
            "WITH c, r MATCH (p:Passage {id: r.pid}) MERGE (c)-[:PART_OF]->(p)",
            rows=rows[start : start + BATCH],
            corpus=corpus,
        )
    store.run("CALL db.awaitIndexes(300)")


def vector_search(store: Store, method: str, corpus: str, vector: np.ndarray, k: int) -> list[dict]:
    """Top-k chunks of one corpus by cosine similarity: [{chunk_id, passage_id, text, score}, ...]."""
    return store.run(
        "CALL db.index.vector.queryNodes($index, $fetch, $vec) YIELD node, score "
        "WHERE node.corpus = $corpus "
        "MATCH (node)-[:PART_OF]->(p:Passage) "
        "RETURN node.id AS chunk_id, p.id AS passage_id, node.text AS text, score "
        "ORDER BY score DESC LIMIT $k",
        index=index_name(method),
        fetch=k * 3,  # the index is shared by all corpora; over-fetch, then keep this corpus
        vec=vector.tolist(),
        corpus=corpus,
        k=k,
    )
