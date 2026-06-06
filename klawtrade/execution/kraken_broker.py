"""Kraken broker for crypto trading.

Requires KRAKEN_API_KEY and KRAKEN_API_SECRET environment variables.
Uses the krakenex library with pykrakenapi wrapper to submit limit orders
to Kraken's REST API.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

import krakenex
from pykrakenapi import KrakenAPI

from klawtrade.execution.broker import Broker
from klawtrade.storage.models import Order, OrderStatus, Position

logger = logging.getLogger(__name__)

# Map Kraken order status -> our OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "pending": OrderStatus.PENDING,
    "open": OrderStatus.SUBMITTED,
    "closed": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.CANCELLED,
}

# Map our simplified symbol names to Kraken trading pairs (vs USD).
# Kraken uses its own internal naming convention for assets.
_SYMBOL_TO_KRAKEN_PAIR: dict[str, str] = {
    "BTC": "XXBTZUSD",
    "ETH": "XETHZUSD",
    "LTC": "XLTCZUSD",
    "XRP": "XXRPZUSD",
    "ADA": "ADAUSD",
    "DOT": "DOTUSD",
    "SOL": "SOLUSD",
    "DOGE": "XDGZUSD",
    "AVAX": "AVAXUSD",
    "LINK": "LINKUSD",
    "MATIC": "MATICUSD",
    "UNI": "UNIUSD",
    "ATOM": "ATOMUSD",
    "XLM": "XXLMZUSD",
}

# Reverse map for converting Kraken pairs back to our symbols
_KRAKEN_PAIR_TO_SYMBOL: dict[str, str] = {v: k for k, v in _SYMBOL_TO_KRAKEN_PAIR.items()}


def _to_kraken_pair(symbol: str) -> str:
    """Convert our symbol format (e.g. 'BTC') to a Kraken pair (e.g. 'XXBTZUSD').

    Falls back to appending 'USD' if the symbol is not in the known map.
    """
    return _SYMBOL_TO_KRAKEN_PAIR.get(symbol.upper(), f"{symbol.upper()}USD")


def _from_kraken_pair(pair: str) -> str:
    """Convert a Kraken pair back to our symbol format.

    Falls back to stripping a trailing 'USD' if the pair is not in the known map.
    """
    if pair in _KRAKEN_PAIR_TO_SYMBOL:
        return _KRAKEN_PAIR_TO_SYMBOL[pair]
    # Best-effort: strip common quote suffixes
    for suffix in ("ZUSD", "USD"):
        if pair.endswith(suffix):
            base = pair[: -len(suffix)]
            # Strip leading 'X' Kraken prefix if present
            if base.startswith("X") and len(base) > 1:
                base = base[1:]
            return base
    return pair


def kraken_keys_present() -> bool:
    """Check if Kraken API keys are configured in the environment."""
    key = os.environ.get("KRAKEN_API_KEY", "")
    secret = os.environ.get("KRAKEN_API_SECRET", "")
    return bool(key and secret and key != "your_key_here")


class KrakenBroker(Broker):
    """Real Kraken broker using krakenex + pykrakenapi."""

    def __init__(self) -> None:
        api_key = os.environ.get("KRAKEN_API_KEY", "")
        api_secret = os.environ.get("KRAKEN_API_SECRET", "")

        if not api_key or not api_secret:
            raise ValueError(
                "KRAKEN_API_KEY and KRAKEN_API_SECRET must be set. "
                "Get your keys at https://www.kraken.com/u/security/api"
            )

        self._api = krakenex.API(key=api_key, secret=api_secret)
        self._kraken = KrakenAPI(self._api)
        logger.info("KrakenBroker initialised")

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------

    async def submit_order(self, order: Order) -> Order:
        """Submit a limit order to Kraken."""
        pair = _to_kraken_pair(order.symbol)
        side = "buy" if order.side == "buy" else "sell"

        try:
            result = self._api.query_private(
                "AddOrder",
                {
                    "pair": pair,
                    "type": side,
                    "ordertype": "limit",
                    "price": str(round(order.limit_price, 2)),
                    "volume": str(order.quantity),
                },
            )

            if result.get("error"):
                errors = result["error"]
                logger.error("Kraken order submission returned errors: %s", errors)
                order.status = OrderStatus.REJECTED
                return order

            txids = result.get("result", {}).get("txid", [])
            if txids:
                order.broker_order_id = txids[0]
                order.status = OrderStatus.SUBMITTED
            else:
                order.status = OrderStatus.REJECTED
                logger.error("Kraken order submission returned no txid")
                return order

            logger.info(
                "Kraken order submitted: %s %d %s @ %.2f -> %s (id=%s)",
                order.side, order.quantity, order.symbol,
                order.limit_price, order.status.value, order.broker_order_id,
            )
            return order

        except Exception as e:
            logger.error("Kraken order submission failed: %s", e)
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by its Kraken transaction ID."""
        try:
            result = self._api.query_private("CancelOrder", {"txid": order_id})

            if result.get("error"):
                logger.error(
                    "Failed to cancel Kraken order %s: %s", order_id, result["error"]
                )
                return False

            logger.info("Kraken order %s cancelled", order_id)
            return True

        except Exception as e:
            logger.error("Failed to cancel Kraken order %s: %s", order_id, e)
            return False

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Get current status of an order from Kraken."""
        try:
            result = self._api.query_private(
                "QueryOrders", {"txid": order_id}
            )

            if result.get("error"):
                logger.error(
                    "Failed to query Kraken order %s: %s", order_id, result["error"]
                )
                return OrderStatus.REJECTED

            order_info = result.get("result", {}).get(order_id, {})
            kraken_status = order_info.get("status", "")
            return _STATUS_MAP.get(kraken_status, OrderStatus.PENDING)

        except Exception as e:
            logger.error("Failed to get order status for %s: %s", order_id, e)
            return OrderStatus.REJECTED

    async def get_positions(self) -> list[Position]:
        """Return all currently open positions from Kraken."""
        try:
            result = self._api.query_private("OpenPositions")

            if result.get("error"):
                logger.error("Failed to get Kraken positions: %s", result["error"])
                return []

            now = datetime.now(timezone.utc)
            positions: list[Position] = []

            for _pos_id, pos_data in result.get("result", {}).items():
                pair = pos_data.get("pair", "")
                symbol = _from_kraken_pair(pair)
                vol = float(pos_data.get("vol", 0))
                cost = float(pos_data.get("cost", 0))
                current_val = float(pos_data.get("value", 0))
                unrealised = float(pos_data.get("net", 0))

                avg_entry = cost / vol if vol > 0 else 0.0
                current_price = current_val / vol if vol > 0 else 0.0
                unrealized_pct = (unrealised / cost) if cost > 0 else 0.0

                positions.append(
                    Position(
                        symbol=symbol,
                        quantity=int(vol),
                        avg_entry_price=avg_entry,
                        current_price=current_price,
                        market_value=abs(current_val),
                        unrealized_pnl=unrealised,
                        unrealized_pnl_pct=unrealized_pct,
                        opened_at=now,  # Kraken doesn't expose per-position open time easily
                        last_updated=now,
                    )
                )

            return positions

        except Exception as e:
            logger.error("Failed to get Kraken positions: %s", e)
            return []

    async def get_account(self) -> dict:
        """Return Kraken account balance information."""
        try:
            result = self._api.query_private("Balance")

            if result.get("error"):
                logger.error("Failed to get Kraken balance: %s", result["error"])
                return {
                    "cash": 0.0,
                    "positions_value": 0.0,
                    "total_equity": 0.0,
                    "initial_cash": 0.0,
                }

            balances = result.get("result", {})

            # ZUSD (or USD) is the cash balance on Kraken
            cash = float(balances.get("ZUSD", balances.get("USD", 0.0)))

            # Sum up all non-USD balances as positions value (rough estimate)
            positions_value = 0.0
            for asset, balance in balances.items():
                if asset not in ("ZUSD", "USD"):
                    positions_value += float(balance)

            total_equity = cash + positions_value

            # Fetch trade volume for additional context
            trade_balance = {}
            try:
                tb_result = self._api.query_private("TradeBalance", {"asset": "ZUSD"})
                if not tb_result.get("error"):
                    trade_balance = tb_result.get("result", {})
            except Exception:
                pass  # Non-critical, continue with basic balances

            return {
                "cash": cash,
                "positions_value": float(trade_balance.get("m", positions_value)),
                "total_equity": float(trade_balance.get("e", total_equity)),
                "initial_cash": cash,
                "free_margin": float(trade_balance.get("mf", 0.0)),
                "margin_level": float(trade_balance.get("ml", 0.0)),
                "unrealized_pnl": float(trade_balance.get("n", 0.0)),
            }

        except Exception as e:
            logger.error("Failed to get Kraken account: %s", e)
            return {
                "cash": 0.0,
                "positions_value": 0.0,
                "total_equity": 0.0,
                "initial_cash": 0.0,
            }
