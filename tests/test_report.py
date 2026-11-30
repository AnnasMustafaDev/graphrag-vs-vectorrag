from grvr.report import markdown_table, quality_cost_chart


def _rows():
    def line(pipeline, group, value, judge, cost=0.0002):
        return {
            "pipeline": pipeline,
            "group": group,
            "value": value,
            "n": 10,
            "judge": judge,
            "judge_ci": [judge - 0.05, judge + 0.05],
            "recall@5": 0.8,
            "latency_p50_s": 1.2,
            "cost_per_q_usd": cost,
        }

    return [
        line("naive", "all", "all", 0.6),
        line("naive", "qtype", "multi_hop", 0.5),
        line("naive", "qtype", "lookup", 0.9),
        line("oracle", "all", "all", 0.8, cost=0.0001),
    ]


def test_markdown_table_has_one_line_per_pipeline_with_ci_and_cost_per_thousand():
    table = markdown_table(_rows())
    lines = table.strip().splitlines()
    assert len(lines) == 2 + 2
    assert "| Naive vector | 0.60 (0.55 to 0.65) | 0.50 | 0.90 | 0.80 | 1.20 s | $0.20 |" in lines
    assert "n/a" in lines[3]  # the oracle has no per-type rows in this fixture


def test_chart_is_written(tmp_path):
    out = quality_cost_chart(_rows(), tmp_path / "chart.png")
    assert out.exists() and out.stat().st_size > 1000
