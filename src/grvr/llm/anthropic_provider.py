"""Claude through the Anthropic API (optional: `pip install -e .[api]`).

Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile); nothing is stored here.
"""

from __future__ import annotations

from grvr.config import LLMConfig
from grvr.llm.base import LLMResult, price
from grvr.types import Usage


class AnthropicProvider:
    def __init__(self, cfg: LLMConfig):
        import anthropic  # imported lazily so the local-only install does not need it

        self.model = cfg.model
        self.max_tokens = cfg.max_tokens
        self._client = anthropic.Anthropic(timeout=cfg.timeout_s)

    def complete(self, system: str, prompt: str, schema: dict | None) -> LLMResult:
        kwargs: dict = {}
        if schema:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        # On a safety decline the API retries the same request on a fallback model inside the same call.
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **kwargs,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"{self.model} declined the request: {response.stop_details}")
        text = "".join(block.text for block in response.content if block.type == "text")
        u = response.usage
        usage = Usage(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cost_usd=price(self.model, u.input_tokens, u.output_tokens),
            calls=1,
        )
        return LLMResult(text=text, usage=usage)
