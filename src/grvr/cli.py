"""Command line: grvr doctor | eval | report | ask | pipelines."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import typer

from grvr.config import RunConfig, load_config

app = typer.Typer(add_completion=False, help="GraphRAG vs vector RAG: index, ask, evaluate and report.")
DEFAULT_CONFIG = Path("configs/dev.yaml")


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines into the environment without overriding variables that are already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


def _config(path: Path) -> RunConfig:
    load_env()
    return load_config(path) if path.exists() else RunConfig()


@app.command()
def doctor(config: Path = typer.Option(DEFAULT_CONFIG, help="Run config YAML")) -> None:
    """Check that the API keys and Neo4j (with Graph Data Science) are ready. Makes no paid calls."""
    cfg = _config(config)
    ok = True

    def report(good: bool, what: str, hint: str = "") -> None:
        nonlocal ok
        ok &= good
        typer.echo(
            f"  [{'ok' if good else 'missing'}] {what}" + (f"  ->  {hint}" if not good and hint else "")
        )

    if "openai" in (cfg.llm.provider, cfg.judge_llm.provider) or cfg.embed.model.startswith("text-embedding"):
        typer.echo("OpenAI")
        if not os.environ.get("OPENAI_API_KEY"):
            report(False, "OPENAI_API_KEY", "add it to .env (see .env.example)")
        else:
            import openai

            client = openai.OpenAI()
            for model in {
                cfg.embed.model,
                *(m.model for m in (cfg.llm, cfg.judge_llm) if m.provider == "openai"),
            }:
                try:
                    client.models.retrieve(model)  # free metadata call: checks the key and model access
                    report(True, f"model {model}")
                except openai.OpenAIError as exc:
                    report(False, f"model {model}", f"{type(exc).__name__}: {exc}")

    if "anthropic" in (cfg.llm.provider, cfg.judge_llm.provider):
        typer.echo("Anthropic")
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        report(has_key, "API credentials", "set ANTHROPIC_API_KEY or run `ant auth login`")

    typer.echo("Neo4j")
    logging.getLogger("neo4j").setLevel(logging.CRITICAL)  # one clear line instead of retry noise
    try:
        from grvr.store import Store

        store = Store(cfg.neo4j)
        try:
            store.driver.verify_connectivity()  # fails fast, no retry loop
            report(True, store.ping())
            report(store.has_gds(), "Graph Data Science plugin", "check NEO4J_PLUGINS in docker-compose.yml")
        finally:
            store.close()
    except Exception as exc:  # report every connection problem the same friendly way
        reason = str(exc).splitlines()[0][:120]
        report(False, f"database at {cfg.neo4j.uri}", f"start Docker, then: docker compose up -d  ({reason})")

    typer.echo("All good." if ok else "Some checks failed; fix the items marked 'missing'.")
    raise typer.Exit(0 if ok else 1)


@app.command("pipelines")
def list_pipelines() -> None:
    """List the registered pipelines."""
    from grvr.pipelines import available

    for name in available():
        typer.echo(name)


@app.command("eval")
def evaluate(
    config: Path = typer.Option(DEFAULT_CONFIG, help="Run config YAML"),
    pipeline: list[str] = typer.Option(None, "--pipeline", "-p", help="Override the config's pipelines"),
    limit: int = typer.Option(None, help="Only the first N questions (after sampling)"),
) -> None:
    """Index, answer every question with each pipeline, score, and write results/<run>/."""
    from grvr.data import load_dataset
    from grvr.runner import run

    cfg = _config(config)
    if pipeline:
        cfg.pipelines = pipeline
    dataset = load_dataset(cfg.data)
    if limit:
        dataset.questions = dataset.questions[:limit]
    typer.echo(
        f"Run {cfg.name}: {len(dataset.questions)} questions, {len(dataset.corpus.passages)} passages, "
        f"pipelines {', '.join(cfg.pipelines)}"
    )
    rows = run(cfg, dataset)
    _print_table(rows)
    typer.echo(f"\nWrote {cfg.results_dir / cfg.name}")


@app.command()
def report(
    run_dir: Path = typer.Argument(..., help="A results/<run> folder"),
    markdown: bool = typer.Option(False, "--markdown", help="Also write report.md with the results table"),
    chart: Path = typer.Option(None, "--chart", help="Also save a quality-vs-cost chart (PNG) to this path"),
) -> None:
    """Print the summary table of a finished run, and optionally write a Markdown table and a chart."""
    from grvr.report import markdown_table, quality_cost_chart

    data = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    _print_table(data["rows"])
    if markdown:
        out = run_dir / "report.md"
        out.write_text(markdown_table(data["rows"]), encoding="utf-8")
        typer.echo(f"\nWrote {out}")
    if chart:
        typer.echo(f"Wrote {quality_cost_chart(data['rows'], chart)}")


@app.command()
def ask(
    question: str,
    pipeline: str = typer.Option("oracle", "--pipeline", "-p"),
    config: Path = typer.Option(DEFAULT_CONFIG, help="Run config YAML"),
) -> None:
    """Answer one free-form question with one pipeline and show what it retrieved."""
    from grvr.answer import answer
    from grvr.data import load_dataset
    from grvr.pipelines import Services, get_pipeline
    from grvr.types import Question, QuestionType

    cfg = _config(config)
    services = Services(cfg)
    try:
        p = get_pipeline(pipeline, services)
        p.index(load_dataset(cfg.data))
        q = Question(id="adhoc", text=question, qtype=QuestionType.MULTI_HOP)
        retrieved = p.retrieve(q)
        for i, passage in enumerate(retrieved.passages, start=1):
            typer.echo(f"[{i}] {passage.title}: {passage.text[:120]}")
        for fact in retrieved.facts:
            typer.echo(f"- {fact}")
        typer.echo(f"\nAnswer: {answer(services.llm, q, retrieved)}")
    finally:
        services.close()


@app.command("judge-check")
def judge_check(
    run_dir: Path = typer.Argument(..., help="A results/<run> folder"),
    pipeline: str = typer.Option("oracle", "--pipeline", "-p"),
    n: int = typer.Option(50, help="How many answers to sample for hand labelling"),
) -> None:
    """Check the LLM judge against a human.

    First call: writes judge_check.csv with a sample of answers and an empty 'human' column (1 = correct,
    0 = wrong). Fill that column in, then call again: it reports how often the judge agrees with you.
    """
    import csv
    import random

    path = run_dir / "judge_check.csv"
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            labelled = [r for r in csv.DictReader(f) if r["human"].strip() in ("0", "1")]
        if not labelled:
            typer.echo(f"No labels yet. Fill the 'human' column in {path} with 1 or 0, then run this again.")
            raise typer.Exit(1)
        agree = sum(r["human"].strip() == r["judge"] for r in labelled)
        em_agree = sum(r["human"].strip() == r["em"] for r in labelled)
        typer.echo(f"Judge agrees with you on {agree}/{len(labelled)} ({agree / len(labelled):.0%}).")
        typer.echo(
            f"Exact match agrees with you on {em_agree}/{len(labelled)} ({em_agree / len(labelled):.0%})."
        )
        for r in labelled:
            if r["human"].strip() != r["judge"]:
                typer.echo(f"  disagree: {r['question'][:70]} | gold {r['gold']} | answer {r['answer']}")
        return

    rows = [
        json.loads(line) for line in (run_dir / f"{pipeline}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows = [r for r in rows if r.get("judge") is not None]
    sample = random.Random(7).sample(rows, min(n, len(rows)))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question", "gold", "answer", "judge", "em", "judge_reason", "human"])
        for r in sample:
            w.writerow(
                [
                    r["question_id"],
                    r["question"],
                    " | ".join(r["answers"]),
                    r["text"],
                    int(r["judge"]),
                    int(r["em"]),
                    r.get("judge_reason", ""),
                    "",
                ]
            )
    typer.echo(
        f"Wrote {len(sample)} answers to {path}. Fill the 'human' column (1 or 0), then run this again."
    )


def _print_table(rows: list[dict]) -> None:
    cols = ["pipeline", "value", "n", "judge", "em", "f1", "recall@5", "latency_p50_s", "cost_per_q_usd"]
    typer.echo("\n" + "  ".join(f"{c:>15}" for c in cols))
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            digits = 6 if c == "cost_per_q_usd" else 3  # per-question API costs are fractions of a cent
            cells.append(f"{v:>15.{digits}f}" if isinstance(v, float) else f"{v!s:>15}")
        typer.echo("  ".join(cells))


if __name__ == "__main__":
    app()
