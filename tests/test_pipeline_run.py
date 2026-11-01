"""End to end with the fake model: config -> dataset -> pipeline -> answer -> metrics -> summary files."""

import json

import pytest

from grvr.config import load_config
from grvr.data import load_dataset
from grvr.pipelines import Services, available, get_pipeline
from grvr.runner import run
from grvr.types import Passage, Question, QuestionType


@pytest.fixture
def smoke_cfg(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.results_dir = tmp_path / "results"
    cfg.cache_dir = tmp_path / "cache"
    return cfg


def test_oracle_is_registered():
    assert "oracle" in available()


def test_oracle_returns_gold_passages(smoke_cfg):
    ds = load_dataset(smoke_cfg.data)
    oracle = get_pipeline("oracle", Services(smoke_cfg))
    oracle.index(ds)
    q1 = next(q for q in ds.questions if q.id == "q1")
    assert [p.id for p in oracle.retrieve(q1).passages] == ["p1", "p2", "p4"]


def test_context_budget_is_respected(smoke_cfg):
    smoke_cfg.retrieval.context_token_budget = 10  # about 40 characters
    oracle = get_pipeline("oracle", Services(smoke_cfg))
    long = [Passage(id=f"x{i}", title="t", text="y" * 30) for i in range(3)]
    assert len(oracle.fit_budget(long).passages) == 1


def test_full_run_writes_rows_and_summary(smoke_cfg):
    ds = load_dataset(smoke_cfg.data)
    rows = run(smoke_cfg, ds)
    out = smoke_cfg.results_dir / "smoke"
    assert (out / "oracle.jsonl").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["meta"]["questions"] == len(ds.questions)
    multi = next(r for r in rows if r["value"] == "multi_hop")
    assert multi["recall@5"] == 1.0  # the oracle always retrieves the gold passages


def test_unknown_pipeline_names_the_options(smoke_cfg):
    with pytest.raises(ValueError, match="oracle"):
        get_pipeline("nope", Services(smoke_cfg))


def test_global_questions_get_the_long_answer_rule():
    from grvr.answer import LONG_RULE, build_prompt
    from grvr.types import Retrieved

    q = Question(id="g", text="Main themes?", qtype=QuestionType.GLOBAL)
    assert LONG_RULE in build_prompt(q, Retrieved())


def test_summary_has_judge_and_source_breakdown(smoke_cfg):
    rows = run(smoke_cfg, load_dataset(smoke_cfg.data))
    assert {r["group"] for r in rows} == {"all", "qtype", "source"}
    assert "judge" in rows[0]  # the fake judge always says "incorrect", but the column must exist
