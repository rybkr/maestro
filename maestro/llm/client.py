"""LLM client built on LiteLLM for universal model support."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from maestro.models import Message


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    raw: dict[str, Any] | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str = "anthropic/claude-haiku-4-5-20251001",
        num_retries: int = 3,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.default_model = default_model
        self.num_retries = num_retries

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
        tools: list[dict] | None = None,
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

        return self._call_litellm(model, formatted, max_tokens, temperature, tools)

    def _call_litellm(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        start = time.time()

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "num_retries": self.num_retries,
        }
        if self.base_url:
            kwargs["api_base"] = self.base_url
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if tools:
            kwargs["tools"] = tools

        response = self._litellm.completion(**kwargs)
        latency = (time.time() - start) * 1000
        usage = response.usage

        try:
            cost = self._litellm.completion_cost(completion_response=response)
        except Exception:
            cost = 0.0

        message = response.choices[0].message
        content = message.content or ""

        finish_reason = response.choices[0].finish_reason or ""

        parsed_tool_calls: list[ToolCall] = []
        if message.tool_calls:
            for tc in message.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"_error": "truncated"}
                parsed_tool_calls.append(
                    ToolCall(id=tc.id, name=tc.function.name, arguments=args)
                )

        # When output was cut off mid-tool-call, discard broken calls and
        # return a text nudge so the LLM can retry with smaller output.
        if finish_reason == "length" and parsed_tool_calls:
            has_broken = any(
                "_error" in tc.arguments or not tc.arguments for tc in parsed_tool_calls
            )
            if has_broken:
                parsed_tool_calls = []
                content = (
                    "Your previous response was too long and got truncated. "
                    "Break the work into smaller steps — for example, write "
                    "files in smaller pieces or split into multiple tool calls."
                )

        return LLMResponse(
            content=content,
            model=response.model,
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost_usd=cost,
            latency_ms=round(latency, 1),
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
            tool_calls=parsed_tool_calls,
            stop_reason=finish_reason,
        )
