"""Abstract AI provider interface with Anthropic and OpenAI implementations.

All providers return a normalised ``AIResponse`` so the strategy layer
doesn't care which LLM is behind the scenes.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Models that reject the legacy sampling params (temperature/top_p/top_k).
# Claude Opus 4.7 and later removed them; passing `temperature` returns HTTP
# 400. Matched via str.startswith, so these are ID prefixes.
_NO_SAMPLING_PARAM_MODELS: tuple[str, ...] = ("claude-opus-4-7",)


class AIProviderError(Exception):
    """Raised when the AI provider fails (missing key, timeout, bad JSON, etc.)."""


@dataclass
class AIResponse:
    """Normalised response from any AI provider.

    The ``parsed`` field is the strict-JSON output matching our schema.
    ``raw`` is the original text for audit/debugging.
    """

    parsed: dict[str, Any]
    raw: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class AIProvider(ABC):
    """Abstract provider. Subclasses implement ``complete_json``."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_seconds: int = 30,
        base_url: Optional[str] = None,
    ) -> None:
        if not api_key:
            raise AIProviderError("API key is required")
        self._api_key = api_key
        self._model = model
        # Clamp temperature to [0, 1]; 0 gives deterministic output for
        # best accuracy.
        self._temperature = max(0.0, min(1.0, temperature))
        self._max_tokens = max(64, max_tokens)
        self._timeout = max(1, timeout_seconds)
        # Optional custom endpoint (OpenAI-compatible local servers:
        # Ollama, vLLM, LM Studio, LocalAI, etc.). None = use provider
        # default.
        self._base_url = base_url

    @property
    def model(self) -> str:
        return self._model

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> AIResponse:
        """Call the LLM and return a response whose ``parsed`` matches ``json_schema``.

        Implementations should set temperature=self._temperature (typically 0)
        and timeout=self._timeout.

        Raises AIProviderError on timeout, auth failure, bad JSON, or
        schema mismatch.
        """


# ---------------------------------------------------------------------------
# Anthropic (Claude) provider
# ---------------------------------------------------------------------------


class AnthropicProvider(AIProvider):
    """Claude via the official ``anthropic`` SDK.

    Uses tool_use with a single ``submit_trade_decision`` tool whose
    input_schema matches our required output shape — this is the most
    reliable way to get structured JSON from Claude.
    """

    # Price table (USD per 1M tokens: input, output) for cost tracking.
    # Current models as of 2026-06. IDs are complete as-is — do NOT append
    # date suffixes. Conservative defaults for unknown models (see below).
    _PRICING: dict[str, tuple[float, float]] = {
        "claude-opus-4-7": (5.00, 25.00),
        "claude-opus-4-6": (5.00, 25.00),
        "claude-sonnet-4-6": (3.00, 15.00),
        "claude-haiku-4-5": (1.00, 5.00),
    }

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> AIResponse:
        try:
            import anthropic  # type: ignore
        except ImportError as e:
            raise AIProviderError(
                "The 'anthropic' package is required for AnthropicProvider. "
                "Install with: pip install klawtrade[ai]"
            ) from e

        client = anthropic.Anthropic(
            api_key=self._api_key,
            timeout=float(self._timeout),
        )

        tool = {
            "name": "submit_trade_decision",
            "description": (
                "Submit a structured trade decision. Call this exactly once "
                "with your analysis for the symbol."
            ),
            "input_schema": json_schema,
        }

        # The system prompt + tool schema are identical on every call, so we
        # cache that prefix: each call within the 5-min TTL then reads it at
        # ~0.1x cost. (Caching only activates once the prefix exceeds the
        # model's minimum cacheable size; below that it's a harmless no-op.)
        create_kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tools": [tool],
            "tool_choice": {"type": "tool", "name": "submit_trade_decision"},
            "messages": [{"role": "user", "content": user_prompt}],
        }
        # Only send `temperature` to models that still accept it (see
        # _NO_SAMPLING_PARAM_MODELS) — Opus 4.7+ 400s on sampling params.
        if not self._model.startswith(_NO_SAMPLING_PARAM_MODELS):
            create_kwargs["temperature"] = self._temperature

        try:
            message = client.messages.create(**create_kwargs)
        except Exception as e:  # anthropic.APIError, httpx.TimeoutException, etc.
            raise AIProviderError(f"Anthropic API call failed: {e}") from e

        # Find the tool_use block.
        tool_input: Optional[dict[str, Any]] = None
        raw_text = ""
        for block in message.content:
            if getattr(block, "type", None) == "tool_use":
                tool_input = dict(block.input) if block.input else {}
                raw_text = json.dumps(tool_input)
                break
            if getattr(block, "type", None) == "text":
                raw_text += block.text

        if tool_input is None:
            raise AIProviderError(
                "Claude did not call the submit_trade_decision tool; "
                f"got: {raw_text[:200]}"
            )

        in_price, out_price = self._PRICING.get(self._model, (3.0, 15.0))
        usage = getattr(message, "usage", None)
        input_tokens = getattr(usage, "input_tokens", 0) if usage else 0
        output_tokens = getattr(usage, "output_tokens", 0) if usage else 0
        cost = (
            (input_tokens / 1_000_000) * in_price
            + (output_tokens / 1_000_000) * out_price
        )

        return AIResponse(
            parsed=tool_input,
            raw=raw_text,
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=round(cost, 6),
            metadata={"stop_reason": getattr(message, "stop_reason", "")},
        )


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------


class OpenAIProvider(AIProvider):
    """OpenAI / ChatGPT via the official ``openai`` SDK.

    Uses the structured-outputs (response_format=json_schema) feature
    so the model is forced to emit valid JSON conforming to our schema.
    """

    _PRICING: dict[str, tuple[float, float]] = {
        "gpt-4o": (2.50, 10.00),
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4.1": (2.00, 8.00),
        "gpt-4.1-mini": (0.40, 1.60),
        "o1": (15.00, 60.00),
        "o1-mini": (3.00, 12.00),
    }

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> AIResponse:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise AIProviderError(
                "The 'openai' package is required for OpenAIProvider. "
                "Install with: pip install klawtrade[ai]"
            ) from e

        kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": float(self._timeout),
        }
        if self._base_url:
            kwargs["base_url"] = self._base_url
        client = OpenAI(**kwargs)

        try:
            response = client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "trade_decision",
                        "strict": True,
                        "schema": json_schema,
                    },
                },
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except Exception as e:
            raise AIProviderError(f"OpenAI API call failed: {e}") from e

        choice = response.choices[0]
        raw = choice.message.content or ""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise AIProviderError(
                f"OpenAI returned non-JSON output: {raw[:200]}"
            ) from e

        in_price, out_price = self._PRICING.get(self._model, (1.0, 3.0))
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        cost = (
            (input_tokens / 1_000_000) * in_price
            + (output_tokens / 1_000_000) * out_price
        )

        return AIResponse(
            parsed=parsed,
            raw=raw,
            model=self._model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=round(cost, 6),
            metadata={"finish_reason": choice.finish_reason or ""},
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_ai_provider(
    provider: str,
    api_key: Optional[str],
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_seconds: int = 30,
    base_url: Optional[str] = None,
) -> Optional[AIProvider]:
    """Build a provider instance, or return None if no API key is available.

    Falls back to environment variables if ``api_key`` is empty:
    - anthropic -> ANTHROPIC_API_KEY
    - openai   -> OPENAI_API_KEY
    - local    -> any string (local servers don't actually validate keys)

    The ``local`` provider value is a convenience alias for ``openai`` with
    ``base_url`` pointing at a local OpenAI-compatible server (Ollama,
    vLLM, LM Studio, LocalAI, etc.). Examples:

        # Ollama
        get_ai_provider("local", api_key="ollama",
                        base_url="http://localhost:11434/v1",
                        model="llama3.1:8b-instruct")

        # LM Studio
        get_ai_provider("local", api_key="lmstudio",
                        base_url="http://localhost:1234/v1",
                        model="local-model")

    Returning None means the AI strategy will be silently skipped, so the
    user can run pure rule-based trading without any config changes.
    """
    provider = (provider or "").strip().lower()

    if not api_key:
        env_key = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "local": "LOCAL_LLM_API_KEY",
        }.get(provider)
        if env_key:
            api_key = os.environ.get(env_key)

    # Local servers usually accept any non-empty key.
    if provider == "local" and not api_key:
        api_key = "local"

    if not api_key:
        logger.info(
            "No AI API key for provider %r; AI strategy will be disabled.",
            provider,
        )
        return None

    if provider == "anthropic":
        model = model or "claude-sonnet-4-6"
        return AnthropicProvider(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            base_url=base_url,
        )

    if provider in ("openai", "local"):
        # Default OpenAI endpoint; local users must supply base_url.
        model = model or "gpt-4o-mini"
        if provider == "local" and not base_url:
            raise AIProviderError(
                "Local AI provider requires base_url, e.g. "
                "'http://localhost:11434/v1' for Ollama."
            )
        return OpenAIProvider(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            base_url=base_url,
        )

    raise AIProviderError(
        f"Unknown AI provider {provider!r}. "
        "Supported: 'anthropic', 'openai', 'local'."
    )
