"""Tests for the AI-powered strategy.

These tests use a stub ``AIProvider`` so they run offline — no API key
required. The goal is to verify the deterministic guardrails that keep
LLM-generated signals accurate:

1. Low confidence drops the signal.
2. BUY without confirming indicators drops the signal.
3. BUY without rule-based confirmation drops the signal.
4. HOLD never produces a signal.
5. Invalid stop/take prices are nulled out (never flipped to the wrong side).
6. CLOSE without a held position is ignored.
7. Daily cost cap disables the strategy once exceeded.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from klawtrade.ai.provider import AIProvider, AIResponse
from klawtrade.storage.models import MarketSnapshot, PortfolioState, Position, SignalAction
from klawtrade.strategy.rules.ai_strategy import (
    AIStrategy,
    AIStrategyConfig,
    _validate_stop,
    _validate_take,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _StubProvider(AIProvider):
    """Canned responder — returns whatever dict we give it."""

    def __init__(self, response: dict[str, Any], cost: float = 0.001) -> None:
        # Skip the real __init__ (which requires an api_key)
        self._api_key = "stub"
        self._model = "stub-model-1"
        self._temperature = 0.0
        self._max_tokens = 256
        self._timeout = 5
        self._response = response
        self._cost = cost
        self.calls = 0

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> AIResponse:
        self.calls += 1
        return AIResponse(
            parsed=self._response,
            raw=str(self._response),
            model=self._model,
            input_tokens=100,
            output_tokens=50,
            estimated_cost_usd=self._cost,
        )


def _bullish_snapshot() -> MarketSnapshot:
    """Snapshot where several indicators support a BUY."""
    return MarketSnapshot(
        symbol="AAPL",
        timestamp=datetime.now(timezone.utc),
        price=180.0,
        bid=179.95,
        ask=180.05,
        volume=10_000,
        daily_volume=5_000_000,
        vwap=179.80,
        daily_change_pct=0.012,
        rsi_14=55.0,
        macd=0.5,
        macd_signal=0.3,
        sma_20=178.0,
        sma_50=175.0,
        sma_200=170.0,
        ema_12=179.0,
        ema_26=177.5,
        bollinger_upper=185.0,
        bollinger_lower=172.0,
        bollinger_mid=178.5,
        atr_14=1.2,
        volume_sma_20=4_500_000,
        stoch_rsi=0.45,
    )


def _flat_portfolio() -> PortfolioState:
    return PortfolioState(
        timestamp=datetime.now(timezone.utc),
        cash=100_000.0,
        total_equity=100_000.0,
        positions=[],
        current_drawdown_pct=0.0,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_buy_passes_all_guardrails() -> None:
    provider = _StubProvider(
        {
            "action": "BUY",
            "confidence": 0.85,
            "reasoning": "MACD bullish cross, price above SMA200.",
            "confirming_indicators": ["macd_bullish", "above_sma200"],
            "stop_loss_price": 177.0,
            "take_profit_price": 186.0,
        }
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=True, min_confidence=0.75))
    signals = strat.generate_signals(_bullish_snapshot(), _flat_portfolio())

    assert len(signals) == 1
    s = signals[0]
    assert s.action == SignalAction.BUY
    assert s.confidence == 0.85
    assert "ai_stub-model-1" in s.confirming_indicators
    assert s.stop_loss_price == 177.0
    assert s.take_profit_price == 186.0
    assert s.strategy_name == "ai"


def test_low_confidence_is_dropped() -> None:
    provider = _StubProvider(
        {
            "action": "BUY",
            "confidence": 0.50,  # below default 0.75
            "reasoning": "Weak setup.",
            "confirming_indicators": ["macd_bullish"],
            "stop_loss_price": 177.0,
            "take_profit_price": 185.0,
        }
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=True, min_confidence=0.75))
    assert strat.generate_signals(_bullish_snapshot(), _flat_portfolio()) == []


def test_hold_never_produces_signal() -> None:
    provider = _StubProvider(
        {
            "action": "HOLD",
            "confidence": 0.99,
            "reasoning": "Market unclear.",
            "confirming_indicators": [],
            "stop_loss_price": None,
            "take_profit_price": None,
        }
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=True))
    assert strat.generate_signals(_bullish_snapshot(), _flat_portfolio()) == []


def test_buy_without_confirming_indicators_is_dropped() -> None:
    provider = _StubProvider(
        {
            "action": "BUY",
            "confidence": 0.95,
            "reasoning": "Gut feeling.",
            "confirming_indicators": [],  # empty!
            "stop_loss_price": 177.0,
            "take_profit_price": 185.0,
        }
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=True))
    assert strat.generate_signals(_bullish_snapshot(), _flat_portfolio()) == []


def test_buy_without_rule_support_is_dropped() -> None:
    """AI says BUY but no classic indicator agrees — drop it."""
    # Snapshot with nothing bullish: RSI overbought, MACD bearish,
    # SMA cross bearish, price below SMA200.
    bearish = MarketSnapshot(
        symbol="AAPL",
        timestamp=datetime.now(timezone.utc),
        price=165.0,
        bid=164.95,
        ask=165.05,
        volume=10_000,
        daily_volume=5_000_000,
        vwap=165.0,
        daily_change_pct=-0.02,
        rsi_14=85.0,           # overbought
        macd=-0.5,             # bearish
        macd_signal=0.1,
        sma_20=170.0,
        sma_50=175.0,          # bearish cross
        sma_200=180.0,         # price below SMA200
        bollinger_upper=175.0, # price below upper
        bollinger_lower=160.0,
        bollinger_mid=170.0,
        atr_14=1.0,
    )
    provider = _StubProvider(
        {
            "action": "BUY",
            "confidence": 0.95,
            "reasoning": "Feeling lucky.",
            "confirming_indicators": ["vibes"],
            "stop_loss_price": 163.0,
            "take_profit_price": 170.0,
        }
    )
    strat = AIStrategy(
        provider,
        AIStrategyConfig(enabled=True, require_rule_confirmation=True),
    )
    assert strat.generate_signals(bearish, _flat_portfolio()) == []


def test_invalid_stop_on_wrong_side_is_nulled() -> None:
    # stop above entry on a BUY should be rejected (nulled)
    assert _validate_stop("BUY", price=100.0, stop=105.0) is None
    assert _validate_stop("BUY", price=100.0, stop=95.0) == 95.0
    assert _validate_stop("SELL", price=100.0, stop=95.0) is None
    assert _validate_stop("SELL", price=100.0, stop=105.0) == 105.0


def test_invalid_take_on_wrong_side_is_nulled() -> None:
    assert _validate_take("BUY", price=100.0, take=95.0) is None
    assert _validate_take("BUY", price=100.0, take=110.0) == 110.0
    assert _validate_take("SELL", price=100.0, take=110.0) is None
    assert _validate_take("SELL", price=100.0, take=90.0) == 90.0


def test_close_without_position_is_ignored() -> None:
    provider = _StubProvider(
        {
            "action": "CLOSE",
            "confidence": 0.95,
            "reasoning": "Take profits.",
            "confirming_indicators": ["target_reached"],
            "stop_loss_price": None,
            "take_profit_price": None,
        }
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=True))
    assert strat.generate_signals(_bullish_snapshot(), _flat_portfolio()) == []


def test_close_with_position_emits_close() -> None:
    provider = _StubProvider(
        {
            "action": "CLOSE",
            "confidence": 0.95,
            "reasoning": "Take profits at target.",
            "confirming_indicators": ["target_reached"],
            "stop_loss_price": None,
            "take_profit_price": None,
        }
    )
    now = datetime.now(timezone.utc)
    held = PortfolioState(
        timestamp=now,
        cash=50_000.0,
        total_equity=100_000.0,
        positions=[
            Position(
                symbol="AAPL",
                quantity=50,
                avg_entry_price=170.0,
                current_price=180.0,
                market_value=9000.0,
                unrealized_pnl=500.0,
                unrealized_pnl_pct=0.06,
                opened_at=now,
                last_updated=now,
            )
        ],
        current_drawdown_pct=0.0,
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=True))
    sigs = strat.generate_signals(_bullish_snapshot(), held)
    assert len(sigs) == 1
    assert sigs[0].action == SignalAction.CLOSE
    assert sigs[0].suggested_quantity == 50


def test_disabled_strategy_returns_nothing() -> None:
    provider = _StubProvider(
        {
            "action": "BUY",
            "confidence": 0.99,
            "reasoning": "Perfect setup.",
            "confirming_indicators": ["macd_bullish"],
            "stop_loss_price": 177.0,
            "take_profit_price": 185.0,
        }
    )
    strat = AIStrategy(provider, AIStrategyConfig(enabled=False))
    assert strat.generate_signals(_bullish_snapshot(), _flat_portfolio()) == []
    assert provider.calls == 0  # should not have called the LLM at all


def test_daily_cost_cap_stops_calls() -> None:
    provider = _StubProvider(
        {
            "action": "HOLD",
            "confidence": 0.0,
            "reasoning": "neutral",
            "confirming_indicators": [],
            "stop_loss_price": None,
            "take_profit_price": None,
        },
        cost=5.0,  # each call burns $5
    )
    strat = AIStrategy(
        provider,
        AIStrategyConfig(enabled=True, max_daily_cost_usd=9.0, cache_ttl_seconds=1),
    )
    snap = _bullish_snapshot()

    strat.generate_signals(snap, _flat_portfolio())  # spend $5
    # Force cache miss by bumping the bucket: tweak symbol to a fresh one
    snap2 = replace(snap, symbol="MSFT")
    strat.generate_signals(snap2, _flat_portfolio())  # spend another $5 -> over cap

    # Third call should short-circuit before hitting the provider.
    calls_before = provider.calls
    snap3 = replace(snap, symbol="NVDA")
    strat.generate_signals(snap3, _flat_portfolio())
    assert provider.calls == calls_before, "provider should not be called over budget"


def test_cache_coalesces_repeated_calls() -> None:
    provider = _StubProvider(
        {
            "action": "HOLD",
            "confidence": 0.0,
            "reasoning": "neutral",
            "confirming_indicators": [],
            "stop_loss_price": None,
            "take_profit_price": None,
        }
    )
    strat = AIStrategy(
        provider,
        AIStrategyConfig(enabled=True, cache_ttl_seconds=3600),
    )
    snap = _bullish_snapshot()
    strat.generate_signals(snap, _flat_portfolio())
    strat.generate_signals(snap, _flat_portfolio())
    strat.generate_signals(snap, _flat_portfolio())
    assert provider.calls == 1
