"""A deterministic stand-in model for tests and dry runs: it answers with the first context passage's title."""

from __future__ import annotations

import json
import re

from grvr.llm.base import LLMResult
from grvr.types import Usage


class FakeProvider:
    model = "fake"

    def complete(self, system: str, prompt: str, schema: dict | None) -> LLMResult:
        if schema:
            text = json.dumps({key: _empty(spec) for key, spec in schema.get("properties", {}).items()})
        else:
            match = re.search(r"\[1\] (.+?)\n", prompt)
            text = match.group(1) if match else "unknown"
        usage = Usage(input_tokens=len(prompt) // 4, output_tokens=len(text) // 4, calls=1)
        return LLMResult(text=text, usage=usage)


def _empty(spec: dict):
    return {"array": [], "object": {}, "number": 0, "integer": 0, "boolean": False}.get(spec.get("type"), "")
