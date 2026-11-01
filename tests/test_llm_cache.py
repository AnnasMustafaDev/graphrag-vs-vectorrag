from grvr.llm.base import LLM, DiskCache, price
from grvr.llm.fake import FakeProvider


def test_second_identical_call_comes_from_cache_with_original_usage(tmp_path):
    llm = LLM(FakeProvider(), DiskCache(tmp_path / "llm.sqlite"))
    first = llm.complete("sys", "Context:\n[1] Lumen Labs\ntext\n")
    second = llm.complete("sys", "Context:\n[1] Lumen Labs\ntext\n")
    assert first.text == second.text == "Lumen Labs"
    assert not first.cached and second.cached
    assert second.usage == first.usage
    assert llm.total.calls == 2


def test_schema_calls_return_valid_json():
    result = LLM(FakeProvider()).complete(
        "sys", "p", schema={"type": "object", "properties": {"entities": {"type": "array"}}}
    )
    assert result.parsed() == {"entities": []}


def test_price_uses_per_million_rates():
    assert price("claude-opus-5-5", 1_000_000, 1_000_000) == 24.0
    assert price("qwen3:8b", 10_000, 10_000) == 0.0
