"""OpenAI chat models (default: gpt-4o-mini). The key comes from OPENAI_API_KEY in the environment or .env."""

from __future__ import annotations

import openai

from grvr.config import LLMConfig
from grvr.llm.base import LLMResult, price
from grvr.types import Usage


class OpenAIProvider:
    def __init__(self, cfg: LLMConfig):
        self.model = cfg.model
        self.max_tokens = cfg.max_tokens
        self._client = openai.OpenAI(timeout=cfg.timeout_s, max_retries=5)

    def complete(self, system: str, prompt: str, schema: dict | None) -> LLMResult:
        kwargs: dict = {}
        if schema:
            # strict mode guarantees the reply matches the schema (objects need additionalProperties: false)
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.get("title", "output"), "schema": schema, "strict": True},
            }
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0,
            seed=13,
            **kwargs,
        )
        choice = response.choices[0]
        if choice.message.refusal:
            raise RuntimeError(f"{self.model} declined the request: {choice.message.refusal}")
        u = response.usage
        usage = Usage(
            input_tokens=u.prompt_tokens,
            output_tokens=u.completion_tokens,
            cost_usd=price(self.model, u.prompt_tokens, u.completion_tokens),
            calls=1,
        )
        return LLMResult(text=choice.message.content or "", usage=usage)
