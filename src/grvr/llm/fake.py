"""A deterministic stand-in model for tests and dry runs: it answers with the first context passage's title."""

from __future__ import annotations

import json
import re

from grvr.llm.base import LLMResult
from grvr.types import Usage


class FakeProvider:
    model = "fake"

    def complete(self, system: str, prompt: str, schema: dict | None) -> LLMResult:
        match = re.search(r"\[1\] (.+?)\n", prompt)
        guess = match.group(1) if match else "unknown"
        if schema:
            props = schema.get("properties", {})
            fields = {key: _empty(spec) for key, spec in props.items()}
            if "answer" in props:  # the shared answer step: answer with the first passage's title
                fields["answer"] = guess
            text = json.dumps(fields)
        else:
            text = guess
        usage = Usage(input_tokens=len(prompt) // 4, output_tokens=len(text) // 4, calls=1)
        return LLMResult(text=text, usage=usage)


def _empty(spec: dict):
    return {"array": [], "object": {}, "number": 0, "integer": 0, "boolean": False}.get(spec.get("type"), "")
