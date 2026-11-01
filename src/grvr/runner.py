"""Run pipelines over a dataset and record every answer, its metrics, latency and cost.

Output per run: results/<run>/<pipeline>.jsonl (one row per question) and results/<run>/summary.json.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from grvr import __version__
from grvr.answer import answer
from grvr.config import RunConfig
from grvr.eval.metrics import bootstrap_ci, exact_match, recall_at_k, token_f1
from grvr.pipelines import Services, get_pipeline
from grvr.types import Answer, Dataset, QuestionType, Usage

RECALL_KS = (2, 5, 10)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def score(ans: Answer, golds: list[str], gold_ids: list[str]) -> dict:
    row: dict = {}
    if golds:
        row["em"] = exact_match(ans.text, golds)
        row["f1"] = token_f1(ans.text, golds)
    for k in RECALL_KS:
        row[f"recall@{k}"] = recall_at_k(ans.retrieved_ids, gold_ids, k)
    return row


def run_pipeline(name: str, dataset: Dataset, services: Services, out_dir: Path) -> list[dict]:
    pipeline = get_pipeline(name, services)
    llm = services.llm

    t0 = time.perf_counter()
    before = llm.total.model_copy()
    pipeline.index(dataset)
    index_usage = _diff(llm.total, before)
    index_seconds = time.perf_counter() - t0

    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in dataset.questions:
            start = time.perf_counter()
            before = llm.total.model_copy()
            retrieved = pipeline.retrieve(q)
            result = answer(llm, q, retrieved)
            ans = Answer(
                question_id=q.id,
                pipeline=name,
                text=result.text.strip(),
                retrieved_ids=[p.id for p in retrieved.passages],
                latency_s=time.perf_counter() - start,
                usage=_diff(llm.total, before),
            )
            row = {
                **ans.model_dump(),
                "qtype": q.qtype.value,
                "answers": q.answers,
                **score(ans, q.answers, q.gold_passage_ids),
            }
            f.write(json.dumps(row) + "\n")
            rows.append(row)
    (out_dir / f"{name}.index.json").write_text(
        json.dumps({"seconds": index_seconds, "usage": index_usage.model_dump()}, indent=2), encoding="utf-8"
    )
    return rows


def summarize(name: str, rows: list[dict]) -> list[dict]:
    """One summary line per question type, plus 'all', with bootstrap intervals on EM and F1."""
    out = []
    for qtype in [None, *QuestionType]:
        subset = [r for r in rows if qtype is None or r["qtype"] == qtype]
        if not subset:
            continue
        line = {"pipeline": name, "qtype": "all" if qtype is None else qtype.value, "n": len(subset)}
        for metric in ["em", "f1", *(f"recall@{k}" for k in RECALL_KS)]:
            vals = [r[metric] for r in subset if r.get(metric) is not None]
            if vals:
                line[metric] = sum(vals) / len(vals)
                if metric in ("em", "f1"):
                    line[f"{metric}_ci"] = bootstrap_ci(vals)
        lat = sorted(r["latency_s"] for r in subset)
        line["latency_p50_s"] = lat[len(lat) // 2]
        line["latency_p95_s"] = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        line["cost_per_q_usd"] = sum(r["usage"]["cost_usd"] for r in subset) / len(subset)
        line["tokens_per_q"] = sum(
            r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in subset
        ) / len(subset)
        out.append(line)
    return out


def run(cfg: RunConfig, dataset: Dataset) -> list[dict]:
    services = Services(cfg)
    out_dir = cfg.results_dir / cfg.name
    summary: list[dict] = []
    try:
        for name in cfg.pipelines:
            summary += summarize(name, run_pipeline(name, dataset, services, out_dir))
    finally:
        services.close()
    meta = {
        "run": cfg.name,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "grvr_version": __version__,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "config": json.loads(cfg.model_dump_json()),
        "questions": len(dataset.questions),
        "passages": len(dataset.corpus.passages),
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "rows": summary}, indent=2), encoding="utf-8"
    )
    return summary


def _diff(after: Usage, before: Usage) -> Usage:
    return Usage(
        input_tokens=after.input_tokens - before.input_tokens,
        output_tokens=after.output_tokens - before.output_tokens,
        cost_usd=after.cost_usd - before.cost_usd,
        calls=after.calls - before.calls,
    )
