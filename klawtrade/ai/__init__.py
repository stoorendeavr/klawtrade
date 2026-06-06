"""AI-powered signal generation for KlawTrade.

This module provides LLM-backed trade signal generation that still passes
through the same 14-check deterministic risk gate. Accuracy is maintained
because:

1. The LLM output is constrained to a strict JSON schema.
2. Temperature is clamped to 0 for deterministic responses.
3. Every signal is cross-validated against at least one rule-based
   indicator confirmation (configurable).
4. The risk manager (14-check gate) is an absolute blocker — the LLM
   cannot override it.
5. Signals below the configured confidence threshold are discarded.

Users bring their own API key (Anthropic or OpenAI). If no key is
provided, the AI strategy is skipped and the system falls back to pure
rule-based trading.
"""

from klawtrade.ai.provider import (
    AIProvider,
    AIProviderError,
    AIResponse,
    get_ai_provider,
)

__all__ = [
    "AIProvider",
    "AIProviderError",
    "AIResponse",
    "get_ai_provider",
]
