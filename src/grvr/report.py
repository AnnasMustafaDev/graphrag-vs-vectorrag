"""Turn a run's summary rows into a Markdown table and a quality-versus-cost chart."""

from __future__ import annotations

from pathlib import Path

NAMES = {"oracle": "Oracle (gold passages)", "naive": "Naive vector", "hybrid": "Hybrid vector"}


def _overall(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["group"] == "all"]


def _cell(rows: list[dict], pipeline: str, group: str, value: str, metric: str) -> float | None:
    for r in rows:
        if r["pipeline"] == pipeline and r["group"] == group and r["value"] == value:
            return r.get(metric)
    return None


def _fmt(v: float | None, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def markdown_table(rows: list[dict]) -> str:
    """One line per pipeline: overall judge accuracy with its 95% CI, accuracy by question type, recall, speed, cost."""
    head = (
        "| Pipeline | Judge accuracy (95% CI) | Multi-hop | Lookups | Recall@5 | p50 latency | Cost per 1,000 questions |\n"
        "| --- | --- | --- | --- | --- | --- | --- |"
    )
    lines = [head]
    for r in _overall(rows):
        p = r["pipeline"]
        lo, hi = r.get("judge_ci") or (None, None)
        ci = f" ({_fmt(lo)} to {_fmt(hi)})" if lo is not None else ""
        lines.append(
            f"| {NAMES.get(p, p)} | {_fmt(r.get('judge'))}{ci} "
            f"| {_fmt(_cell(rows, p, 'qtype', 'multi_hop', 'judge'))} "
            f"| {_fmt(_cell(rows, p, 'qtype', 'lookup', 'judge'))} "
            f"| {_fmt(r.get('recall@5'))} | {r['latency_p50_s']:.2f} s | ${r['cost_per_q_usd'] * 1000:.2f} |"
        )
    return "\n".join(lines) + "\n"


def quality_cost_chart(rows: list[dict], out: Path) -> Path:
    """Judge accuracy (with its CI) against cost per 1,000 questions, one point per pipeline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = _overall(rows)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for r in overall:
        x, y = r["cost_per_q_usd"] * 1000, r["judge"]
        lo, hi = r.get("judge_ci") or (y, y)
        ax.errorbar(
            x,
            y,
            yerr=[[y - lo], [hi - y]],
            fmt="o",
            capsize=4,
            color="#1f6f54" if r["pipeline"] != "oracle" else "#888",
        )
        ax.annotate(
            NAMES.get(r["pipeline"], r["pipeline"]),
            (x, y),
            xytext=(8, 4),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xlabel("Cost per 1,000 questions (USD)")
    ax.set_ylabel("Judge accuracy")
    ax.set_title("Answer quality vs cost (300 questions, 95% CI)", fontsize=11)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    xs = [r["cost_per_q_usd"] * 1000 for r in overall]
    ax.set_xlim(0, max(xs) * 1.45)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
