"""Universal LLM client built with LiteLLM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from maestro.models import Message


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    raw: dict[str, Any] | None = None


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str = "anthropic/claude-sonnet-4-20250514",
    ):
        self.base_url: str | None = base_url
        self.api_key: str | None = api_key
        self.default_model: str = default_model

        try:
            import litellm

            self._litellm = litellm
            litellm.drop_params = True
        except ImportError:
            raise RuntimeError("litellm not installed. Run: uv add litellm")

    def complete(
        self,
        messages: list[Message] | list[dict],
        model: str | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> LLMResponse:
        model = model or self.default_model

        formatted = []
        if system:
            formatted.append({"role": "system", "content": system})
        for m in messages:
            if isinstance(m, Message):
                formatted.append(m.to_llm_format())
            else:
                formatted.append(m)

        return self._call_litellm(model, formatted, max_tokens, temperature)

    def _call_litellm(
        self, model: str, messages: list[dict], max_tokens: int, temperature: float
    ) -> LLMResponse:
        start = time.time()

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.base_url:
            kwargs["api_base"] = self.base_url
        if self.api_key:
            kwargs["api_key"] = self.api_key

        response = self._litellm.completion(**kwargs)
        latency = (time.time() - start) * 1000
        usage = response.usage

        try:
            cost = self._litellm.completion_cost(completion_response=response)
        except Exception:
            cost = 0.0

        return LLMResponse(
            content=response.choices[0].message.content,
            model=response.model,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost_usd=cost,
            latency_ms=round(latency, 1),
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
        )
