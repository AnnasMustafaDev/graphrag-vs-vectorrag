"""Run pipelines over a dataset and record every answer, its metrics, latency and cost.

Output per run: results/<run>/<pipeline>.jsonl (one row per question), <pipeline>.index.json (indexing time
and cost) and summary.json (per question type and per source dataset, with the full config).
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
from grvr.eval.judge import judge
from grvr.eval.metrics import bootstrap_ci, exact_match, recall_at_k, token_f1
from grvr.pipelines import Services, get_pipeline
from grvr.types import Answer, Dataset, Question, Usage

RECALL_KS = (2, 5, 10)
MEAN_METRICS = ["judge", "em", "f1", *(f"recall@{k}" for k in RECALL_KS)]
CI_METRICS = ("judge", "em", "f1")


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def score(ans: Answer, q: Question, services: Services | None = None) -> dict:
    row: dict = {}
    if q.answers:
        row["em"] = exact_match(ans.text, q.answers)
        row["f1"] = token_f1(ans.text, q.answers)
        if services is not None:
            row["judge"], row["judge_reason"] = judge(services.judge, q, ans.text)
    for k in RECALL_KS:
        row[f"recall@{k}"] = recall_at_k(ans.retrieved_ids, q.gold_passage_ids, k)
    return row


def run_pipeline(name: str, dataset: Dataset, services: Services, out_dir: Path) -> list[dict]:
    pipeline = get_pipeline(name, services)

    t0 = time.perf_counter()
    before = services.spend()
    pipeline.index(dataset)
    index_usage = _diff(services.spend(), before)
    index_seconds = time.perf_counter() - t0

    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in dataset.questions:
            start = time.perf_counter()
            before = services.spend()
            retrieved = pipeline.retrieve(q)
            text = answer(services.llm, q, retrieved)
            ans = Answer(
                question_id=q.id,
                pipeline=name,
                text=text,
                retrieved_ids=[p.id for p in retrieved.passages],
                latency_s=time.perf_counter() - start,
                usage=_diff(services.spend(), before),
            )
            row = {
                **ans.model_dump(),
                "qtype": q.qtype.value,
                "source": q.source,
                "meta": q.meta,
                "question": q.text,
                "answers": q.answers,
                **score(ans, q, services),
            }
            f.write(json.dumps(row) + "\n")
            rows.append(row)
    (out_dir / f"{name}.index.json").write_text(
        json.dumps({"seconds": index_seconds, "usage": index_usage.model_dump()}, indent=2), encoding="utf-8"
    )
    return rows


def _line(name: str, group: str, value: str, subset: list[dict]) -> dict:
    line = {"pipeline": name, "group": group, "value": value, "n": len(subset)}
    for metric in MEAN_METRICS:
        vals = [r[metric] for r in subset if r.get(metric) is not None]
        if vals:
            line[metric] = sum(vals) / len(vals)
            if metric in CI_METRICS:
                line[f"{metric}_ci"] = bootstrap_ci(vals)
    lat = sorted(r["latency_s"] for r in subset)
    line["latency_p50_s"] = lat[len(lat) // 2]
    line["latency_p95_s"] = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
    line["cost_per_q_usd"] = sum(r["usage"]["cost_usd"] for r in subset) / len(subset)
    line["tokens_per_q"] = sum(
        r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in subset
    ) / len(subset)
    return line


def summarize(name: str, rows: list[dict]) -> list[dict]:
    """Summary lines for all questions, then per question type, then per source dataset."""
    out = [_line(name, "all", "all", rows)]
    for group in ("qtype", "source"):
        for value in sorted({r[group] for r in rows if r.get(group)}):
            out.append(_line(name, group, value, [r for r in rows if r.get(group) == value]))
    return out


def run(cfg: RunConfig, dataset: Dataset) -> list[dict]:
    services = Services(cfg)
    out_dir = cfg.results_dir / cfg.name
    # keep earlier results for pipelines not rerun this time, so pipelines can be run one at a time
    previous = out_dir / "summary.json"
    summary: list[dict] = []
    if previous.exists():
        old_rows = json.loads(previous.read_text(encoding="utf-8"))["rows"]
        summary = [r for r in old_rows if r["pipeline"] not in cfg.pipelines]
    try:
        for name in cfg.pipelines:
            summary += summarize(name, run_pipeline(name, dataset, services, out_dir))
        judge_usage = services.judge.total.model_dump() if "judge" in services.__dict__ else None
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
        "judge_usage": judge_usage,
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
