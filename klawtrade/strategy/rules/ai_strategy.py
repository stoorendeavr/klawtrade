"""AI-powered trading strategy.

Uses an LLM (Claude or GPT) to produce trade signals, then enforces
accuracy by:

1. Constraining the model to a strict JSON schema (structured outputs
   for OpenAI, tool_use for Claude).
2. Using temperature=0 by default for deterministic output.
3. Cross-validating the AI signal with at least one rule-based indicator
   confirmation before emitting a BUY.
4. Enforcing a minimum confidence threshold above which the signal may
   leave the strategy layer.
5. Emitting the signal into the same pipeline as rule-based strategies,
   so the deterministic 14-check risk manager is still the absolute gate.

Configurable via ``StrategyConfig.ai`` in ``config/settings.yaml``.
The caller must provide an API key (or set ANTHROPIC_API_KEY /
OPENAI_API_KEY) — no key means this strategy is silently skipped.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

from klawtrade.ai.provider import AIProvider, AIProviderError, AIResponse
from klawtrade.storage.models import (
    MarketSnapshot,
    PortfolioState,
    SignalAction,
    TradeSignal,
)
from klawtrade.strategy.signals import (
    create_buy_signal,
    create_close_signal,
    create_sell_signal,
)

logger = logging.getLogger(__name__)

STRATEGY_NAME = "ai"

# JSON schema the LLM must return. Used verbatim by both the
# tool_use (Claude) path and the structured-outputs (OpenAI) path.
DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "confidence",
        "reasoning",
        "confirming_indicators",
        "stop_loss_price",
        "take_profit_price",
    ],
    "properties": {
        "action": {
            "type": "string",
            "enum": ["BUY", "SELL", "CLOSE", "HOLD"],
            "description": (
                "BUY to open a new long position, SELL to open a short, "
                "CLOSE to exit an existing position, HOLD to do nothing."
            ),
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Your conviction in this decision on a 0-1 scale. Only "
                "signals >= the configured min_confidence will be acted on."
            ),
        },
        "reasoning": {
            "type": "string",
            "description": (
                "Short explanation of WHY (2-3 sentences). Cite the "
                "specific indicator values that drove the decision."
            ),
        },
        "confirming_indicators": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Which indicators from the snapshot support your decision "
                "(e.g. 'rsi_oversold', 'macd_bullish', 'above_sma200'). "
                "Must contain at least one item for BUY/SELL."
            ),
        },
        "stop_loss_price": {
            "type": ["number", "null"],
            "description": (
                "Absolute stop-loss price. For BUY this must be below the "
                "current price; for SELL it must be above. Use null for "
                "HOLD/CLOSE."
            ),
        },
        "take_profit_price": {
            "type": ["number", "null"],
            "description": (
                "Absolute take-profit price. For BUY this must be above the "
                "current price; for SELL it must be below. Use null for "
                "HOLD/CLOSE."
            ),
        },
    },
}

SYSTEM_PROMPT = """You are the signal generator for KlawTrade, a deterministic algorithmic \
trading system. Your job: look at one symbol's current market snapshot and \
portfolio context, then output exactly one structured trade decision.

Rules you MUST follow:
1. You are one vote in a larger system. A downstream 14-check risk \
manager will independently validate anything you emit, so be conservative \
rather than clever.
2. Never invent indicator values. If a field is null, state that in your \
reasoning and lower your confidence.
3. Do not output BUY unless you can cite at least one confirming \
indicator that supports a long entry.
4. Never suggest a stop-loss on the wrong side of the current price \
(e.g. stop above entry on a BUY). If ATR is available, typical stop = \
price - 2*ATR for BUY, price + 2*ATR for SELL.
5. Aim for at least 2:1 reward-to-risk on take_profit vs stop_loss.
6. If the signal is ambiguous, return HOLD with confidence 0.0.
7. You must call the submit_trade_decision tool (or equivalent \
structured output) exactly once."""


@dataclass
class AIStrategyConfig:
    """Runtime configuration for the AI strategy.

    Defaults are deliberately strict to preserve accuracy when LLMs
    generate the signals.
    """

    enabled: bool = False
    provider: str = "anthropic"  # "anthropic", "openai", or "local"
    api_key: str = ""  # empty -> read from env
    model: str = ""  # empty -> provider default
    base_url: str = ""  # for local/self-hosted OpenAI-compatible servers
    temperature: float = 0.0  # 0 = deterministic
    max_tokens: int = 1024
    timeout_seconds: int = 30
    min_confidence: float = 0.75  # higher than rule strategies by default
    require_rule_confirmation: bool = True
    max_daily_cost_usd: float = 10.0
    cache_ttl_seconds: int = 60
    batch_symbols: bool = False  # one call per heartbeat instead of per symbol
    batch_max_symbols: int = 10


class AIStrategy:
    """Class-style strategy adapter used by ``StrategyEngine``.

    Unlike the rule-based modules (which expose a module-level
    ``generate_signals``), this strategy is instance-based because it
    holds mutable state (the provider client, a per-symbol cache, and
    a daily-cost counter).
    """

    def __init__(
        self,
        provider: AIProvider,
        config: Optional[AIStrategyConfig] = None,
    ) -> None:
        self._provider = provider
        self._config = config or AIStrategyConfig()
        # Cache keyed by (symbol, rounded timestamp bucket) -> AIResponse
        self._cache: dict[str, tuple[float, AIResponse]] = {}
        self._daily_cost_usd = 0.0
        self._daily_cost_date: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API (matches the Strategy protocol)
    # ------------------------------------------------------------------

    def generate_signals(
        self,
        snapshot: MarketSnapshot,
        portfolio: PortfolioState,
    ) -> list[TradeSignal]:
        if not self._config.enabled:
            return []

        if self._over_budget():
            logger.warning(
                "AI strategy paused: daily cost cap $%.2f reached.",
                self._config.max_daily_cost_usd,
            )
            return []

        response = self._get_or_fetch(snapshot, portfolio)
        if response is None:
            return []

        parsed = response.parsed
        try:
            return self._build_signals(snapshot, portfolio, parsed, response)
        except Exception:
            logger.exception(
                "Failed to convert AI response to TradeSignal for %s; raw=%s",
                snapshot.symbol,
                response.raw[:300],
            )
            return []

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_or_fetch(
        self,
        snapshot: MarketSnapshot,
        portfolio: PortfolioState,
    ) -> Optional[AIResponse]:
        """Return a cached response or call the LLM.

        Cache bucket = floor(now / cache_ttl). This coalesces concurrent
        symbol ticks within a TTL window into a single API call per
        symbol, which is the main reason the AI bot stays affordable.
        """
        bucket = int(time.time() // max(1, self._config.cache_ttl_seconds))
        cache_key = f"{snapshot.symbol}:{bucket}"
        if cache_key in self._cache:
            _ts, cached = self._cache[cache_key]
            return cached

        user_prompt = self._build_user_prompt(snapshot, portfolio)

        try:
            response = self._provider.complete_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                json_schema=DECISION_SCHEMA,
            )
        except AIProviderError as e:
            logger.warning("AI provider error for %s: %s", snapshot.symbol, e)
            return None

        self._record_cost(response.estimated_cost_usd)
        self._cache[cache_key] = (time.time(), response)
        return response

    def _build_user_prompt(
        self,
        snapshot: MarketSnapshot,
        portfolio: PortfolioState,
    ) -> str:
        held_qty = 0
        for pos in portfolio.positions:
            if pos.symbol == snapshot.symbol:
                held_qty = pos.quantity
                break

        def fmt(val: Optional[float], precision: int = 4) -> str:
            return "null" if val is None else f"{val:.{precision}f}"

        lines = [
            f"Symbol: {snapshot.symbol}",
            f"Timestamp: {snapshot.timestamp.isoformat()}",
            f"Price: {snapshot.price:.4f}",
            f"Bid / Ask: {snapshot.bid:.4f} / {snapshot.ask:.4f}",
            f"Volume (current / daily): {snapshot.volume} / {snapshot.daily_volume}",
            f"VWAP: {snapshot.vwap:.4f}",
            f"Daily change: {snapshot.daily_change_pct:+.2%}",
            "",
            "Technical indicators:",
            f"  RSI(14): {fmt(snapshot.rsi_14, 2)}",
            f"  MACD / Signal: {fmt(snapshot.macd)} / {fmt(snapshot.macd_signal)}",
            f"  SMA 20 / 50 / 200: {fmt(snapshot.sma_20, 2)} / {fmt(snapshot.sma_50, 2)} / {fmt(snapshot.sma_200, 2)}",
            f"  EMA 12 / 26: {fmt(snapshot.ema_12, 2)} / {fmt(snapshot.ema_26, 2)}",
            f"  Bollinger lower / mid / upper: {fmt(snapshot.bollinger_lower, 2)} / {fmt(snapshot.bollinger_mid, 2)} / {fmt(snapshot.bollinger_upper, 2)}",
            f"  ATR(14): {fmt(snapshot.atr_14)}",
            f"  Stoch RSI: {fmt(snapshot.stoch_rsi)}",
            "",
            "Portfolio context:",
            f"  Cash: ${portfolio.cash:,.2f}",
            f"  Total equity: ${portfolio.total_equity:,.2f}",
            f"  Current drawdown: {portfolio.current_drawdown_pct:.2%}",
            f"  Open positions: {len(portfolio.positions)}",
            f"  Held quantity for {snapshot.symbol}: {held_qty}",
            "",
            "Produce exactly one trade decision for this symbol.",
        ]
        return "\n".join(lines)

    def _build_signals(
        self,
        snapshot: MarketSnapshot,
        portfolio: PortfolioState,
        parsed: dict[str, Any],
        response: AIResponse,
    ) -> list[TradeSignal]:
        action_raw = str(parsed.get("action", "HOLD")).upper()
        confidence = float(parsed.get("confidence", 0.0))
        reasoning = str(parsed.get("reasoning", ""))
        indicators = list(parsed.get("confirming_indicators") or [])
        stop = parsed.get("stop_loss_price")
        take = parsed.get("take_profit_price")

        # Clamp confidence to [0,1]; treat out-of-range as invalid.
        if not 0.0 <= confidence <= 1.0:
            logger.info(
                "AI confidence %s out of range for %s; discarding",
                confidence,
                snapshot.symbol,
            )
            return []

        # HOLD never produces a signal.
        if action_raw == "HOLD":
            return []

        if confidence < self._config.min_confidence:
            logger.info(
                "AI confidence %.2f below threshold %.2f for %s; dropping %s signal",
                confidence,
                self._config.min_confidence,
                snapshot.symbol,
                action_raw,
            )
            return []

        # Accuracy guardrail: BUY/SELL need at least one confirming indicator
        # and, when enabled, at least one rule-based confirmation from the
        # snapshot itself.
        if action_raw in ("BUY", "SELL"):
            if not indicators:
                logger.info(
                    "AI %s on %s had no confirming indicators; dropping",
                    action_raw,
                    snapshot.symbol,
                )
                return []
            if self._config.require_rule_confirmation and not _has_rule_support(
                action_raw, snapshot
            ):
                logger.info(
                    "AI %s on %s lacks rule-based confirmation; dropping",
                    action_raw,
                    snapshot.symbol,
                )
                return []
            # Sanity-check stop/take side.
            stop = _validate_stop(action_raw, snapshot.price, stop)
            take = _validate_take(action_raw, snapshot.price, take)

        reasoning = f"[AI:{self._provider.model}] {reasoning}".strip()
        indicators_full = list(indicators) + [f"ai_{self._provider.model}"]

        if action_raw == "BUY":
            signal = create_buy_signal(
                symbol=snapshot.symbol,
                confidence=confidence,
                quantity=1,
                limit_price=snapshot.price,
                stop_loss=stop,
                take_profit=take,
                strategy_name=STRATEGY_NAME,
                indicators=indicators_full,
                reasoning=reasoning,
            )
        elif action_raw == "SELL":
            signal = create_sell_signal(
                symbol=snapshot.symbol,
                confidence=confidence,
                quantity=1,
                limit_price=snapshot.price,
                stop_loss=stop,
                take_profit=take,
                strategy_name=STRATEGY_NAME,
                indicators=indicators_full,
                reasoning=reasoning,
            )
        elif action_raw == "CLOSE":
            held_qty = _held_quantity(snapshot.symbol, portfolio)
            if held_qty <= 0:
                return []  # nothing to close
            signal = create_close_signal(
                symbol=snapshot.symbol,
                confidence=confidence,
                quantity=held_qty,
                limit_price=snapshot.price,
                strategy_name=STRATEGY_NAME,
                indicators=indicators_full,
                reasoning=reasoning,
            )
        else:
            return []

        signal.raw_llm_response = response.raw
        return [signal]

    def _record_cost(self, cost_usd: float) -> None:
        import datetime as _dt

        today = _dt.date.today().isoformat()
        if self._daily_cost_date != today:
            self._daily_cost_date = today
            self._daily_cost_usd = 0.0
        self._daily_cost_usd += max(0.0, cost_usd)

    def _over_budget(self) -> bool:
        import datetime as _dt

        today = _dt.date.today().isoformat()
        if self._daily_cost_date != today:
            return False
        return self._daily_cost_usd >= self._config.max_daily_cost_usd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _held_quantity(symbol: str, portfolio: PortfolioState) -> int:
    for pos in portfolio.positions:
        if pos.symbol == symbol:
            return pos.quantity
    return 0


def _has_rule_support(action: str, snap: MarketSnapshot) -> bool:
    """Require at least one classic indicator to agree with the AI.

    This is the second line of defence against hallucinated BUYs. The
    thresholds here are intentionally mild — we want "sanity check", not
    a rule-based strategy.
    """
    if action == "BUY":
        checks = [
            snap.rsi_14 is not None and snap.rsi_14 < 70,
            snap.macd is not None
            and snap.macd_signal is not None
            and snap.macd > snap.macd_signal,
            snap.sma_20 is not None
            and snap.sma_50 is not None
            and snap.sma_20 > snap.sma_50,
            snap.sma_200 is not None and snap.price > snap.sma_200,
            snap.bollinger_lower is not None and snap.price < snap.bollinger_lower,
        ]
    elif action == "SELL":
        checks = [
            snap.rsi_14 is not None and snap.rsi_14 > 30,
            snap.macd is not None
            and snap.macd_signal is not None
            and snap.macd < snap.macd_signal,
            snap.sma_20 is not None
            and snap.sma_50 is not None
            and snap.sma_20 < snap.sma_50,
            snap.bollinger_upper is not None and snap.price > snap.bollinger_upper,
        ]
    else:
        return True
    return any(checks)


def _validate_stop(
    action: str, price: float, stop: Optional[float]
) -> Optional[float]:
    if stop is None:
        return None
    try:
        stop_f = float(stop)
    except (TypeError, ValueError):
        return None
    if action == "BUY" and stop_f >= price:
        return None
    if action == "SELL" and stop_f <= price:
        return None
    return round(stop_f, 4)


def _validate_take(
    action: str, price: float, take: Optional[float]
) -> Optional[float]:
    if take is None:
        return None
    try:
        take_f = float(take)
    except (TypeError, ValueError):
        return None
    if action == "BUY" and take_f <= price:
        return None
    if action == "SELL" and take_f >= price:
        return None
    return round(take_f, 4)
