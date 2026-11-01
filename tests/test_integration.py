"""Needs Neo4j (docker compose up -d) and OPENAI_API_KEY (makes a few cheap API calls). Run: pytest -m integration"""

import pytest

from grvr.cli import load_env
from grvr.config import load_config

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def cfg():
    load_env()
    return load_config("configs/dev.yaml")


def test_neo4j_reachable_with_gds(cfg):
    from grvr.store import Store

    store = Store(cfg.neo4j)
    try:
        assert "Neo4j" in store.ping()
        assert store.has_gds()
    finally:
        store.close()


def test_embeddings_are_unit_length(cfg, tmp_path):
    from grvr.embed import Embedder

    vecs = Embedder(cfg.embed, tmp_path).embed(["Kestrel is a port city.", "Dalby"])
    assert vecs.shape[0] == 2
    assert abs(float((vecs[0] ** 2).sum()) - 1.0) < 1e-3


def test_local_model_answers_from_context(cfg, tmp_path):
    from grvr.answer import answer
    from grvr.data.fixture import fixture_dataset
    from grvr.llm import make_llm
    from grvr.types import Retrieved

    ds = fixture_dataset()
    llm = make_llm(cfg.llm, tmp_path)
    q = next(q for q in ds.questions if q.id == "q4")
    result = answer(llm, q, Retrieved(passages=[ds.corpus.by_id()["p7"]]))
    assert "flower" in result.text.lower()
