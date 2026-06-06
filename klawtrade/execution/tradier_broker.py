"""Tradier broker for US equities and options trading.

Requires TRADIER_ACCESS_TOKEN and TRADIER_ACCOUNT_ID environment variables.
Uses httpx for async HTTP calls to Tradier's REST API directly (no official SDK).

Set TRADIER_SANDBOX=false to use the production API; defaults to sandbox.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from klawtrade.execution.broker import Broker
from klawtrade.storage.models import Order, OrderStatus, Position

logger = logging.getLogger(__name__)

_SANDBOX_BASE = "https://sandbox.tradier.com/v1"
_PRODUCTION_BASE = "https://api.tradier.com/v1"

# Map Tradier order status -> our OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "pending": OrderStatus.PENDING,
    "open": OrderStatus.SUBMITTED,
    "partially_filled": OrderStatus.PARTIAL,
    "filled": OrderStatus.FILLED,
    "expired": OrderStatus.CANCELLED,
    "canceled": OrderStatus.CANCELLED,
    "rejected": OrderStatus.REJECTED,
}


def tradier_keys_present() -> bool:
    """Check if Tradier API credentials are configured in the environment."""
    token = os.environ.get("TRADIER_ACCESS_TOKEN", "")
    account_id = os.environ.get("TRADIER_ACCOUNT_ID", "")
    return bool(token and account_id and token != "your_token_here")


class TradierBroker(Broker):
    """Tradier broker for US equities and options via their REST API."""

    def __init__(self) -> None:
        self._token = os.environ.get("TRADIER_ACCESS_TOKEN", "")
        self._account_id = os.environ.get("TRADIER_ACCOUNT_ID", "")

        if not self._token or not self._account_id:
            raise ValueError(
                "TRADIER_ACCESS_TOKEN and TRADIER_ACCOUNT_ID must be set. "
                "Get your credentials at https://developer.tradier.com"
            )

        sandbox_env = os.environ.get("TRADIER_SANDBOX", "true").lower()
        self._sandbox = sandbox_env not in ("false", "0", "no")
        self._base_url = _SANDBOX_BASE if self._sandbox else _PRODUCTION_BASE

        self._headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }

        logger.info(
            "TradierBroker initialised (sandbox=%s, account=%s)",
            self._sandbox,
            self._account_id,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Make an authenticated request to the Tradier API."""
        url = f"{self._base_url}{path}"
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.request(
                method,
                url,
                headers=self._headers,
                params=params,
                data=data,
            )
            response.raise_for_status()
            return response.json()

    @staticmethod
    def _map_status(tradier_status: str) -> OrderStatus:
        """Convert a Tradier status string to our OrderStatus enum."""
        return _STATUS_MAP.get(tradier_status.lower(), OrderStatus.PENDING)

    @staticmethod
    def _parse_timestamp(ts: Optional[str]) -> Optional[datetime]:
        """Parse an ISO-8601 timestamp from Tradier into a UTC datetime."""
        if not ts:
            return None
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------

    async def submit_order(self, order: Order) -> Order:
        """Submit a limit order to Tradier."""
        payload = {
            "class": "equity",
            "symbol": order.symbol,
            "side": order.side,  # "buy" or "sell"
            "quantity": str(order.quantity),
            "type": "limit",
            "duration": "day",
            "price": str(round(order.limit_price, 2)),
        }

        try:
            result = await self._request(
                "POST",
                f"/accounts/{self._account_id}/orders",
                data=payload,
            )

            tradier_order = result.get("order", {})
            order.broker_order_id = str(tradier_order.get("id", ""))
            tradier_status = tradier_order.get("status", "pending")
            order.status = self._map_status(tradier_status)

            # Check if immediately filled
            if tradier_status == "filled":
                order.status = OrderStatus.FILLED
                order.filled_at = datetime.now(timezone.utc)
                order.filled_price = float(tradier_order.get("avg_fill_price", order.limit_price))
                order.filled_quantity = int(tradier_order.get("exec_quantity", order.quantity))

            logger.info(
                "Tradier order submitted: %s %d %s @ %.2f -> %s (id=%s)",
                order.side,
                order.quantity,
                order.symbol,
                order.limit_price,
                order.status.value,
                order.broker_order_id,
            )
            return order

        except httpx.HTTPStatusError as e:
            logger.error(
                "Tradier order submission failed (HTTP %d): %s",
                e.response.status_code,
                e.response.text,
            )
            order.status = OrderStatus.REJECTED
            return order
        except Exception as e:
            logger.error("Tradier order submission failed: %s", e)
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by its Tradier order ID."""
        try:
            await self._request(
                "DELETE",
                f"/accounts/{self._account_id}/orders/{order_id}",
            )
            logger.info("Tradier order %s cancelled", order_id)
            return True
        except httpx.HTTPStatusError as e:
            logger.error(
                "Failed to cancel Tradier order %s (HTTP %d): %s",
                order_id,
                e.response.status_code,
                e.response.text,
            )
            return False
        except Exception as e:
            logger.error("Failed to cancel Tradier order %s: %s", order_id, e)
            return False

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Get current status of an order from Tradier."""
        try:
            result = await self._request(
                "GET",
                f"/accounts/{self._account_id}/orders/{order_id}",
            )
            tradier_order = result.get("order", {})
            tradier_status = tradier_order.get("status", "pending")
            return self._map_status(tradier_status)
        except Exception as e:
            logger.error("Failed to get order status for %s: %s", order_id, e)
            return OrderStatus.REJECTED

    async def get_positions(self) -> list[Position]:
        """Return all currently open positions from Tradier."""
        try:
            result = await self._request(
                "GET",
                f"/accounts/{self._account_id}/positions",
            )

            positions_data = result.get("positions", {})
            if not positions_data or positions_data == "null":
                return []

            # Tradier returns a single dict when there is one position,
            # or a list when there are multiple.
            raw = positions_data.get("position", [])
            if isinstance(raw, dict):
                raw = [raw]

            now = datetime.now(timezone.utc)
            positions: list[Position] = []

            for p in raw:
                qty = int(p.get("quantity", 0))
                cost_basis = float(p.get("cost_basis", 0))
                avg_entry = cost_basis / qty if qty != 0 else 0.0
                date_acquired = self._parse_timestamp(p.get("date_acquired"))

                positions.append(
                    Position(
                        symbol=p.get("symbol", ""),
                        quantity=abs(qty),
                        avg_entry_price=avg_entry,
                        current_price=0.0,  # Tradier positions endpoint doesn't include live price
                        market_value=abs(float(p.get("cost_basis", 0))),
                        unrealized_pnl=0.0,
                        unrealized_pnl_pct=0.0,
                        opened_at=date_acquired or now,
                        last_updated=now,
                    )
                )

            return positions
        except Exception as e:
            logger.error("Failed to get Tradier positions: %s", e)
            return []

    async def get_account(self) -> dict:
        """Return Tradier account information."""
        try:
            result = await self._request(
                "GET",
                f"/accounts/{self._account_id}/balances",
            )

            balances = result.get("balances", {})
            cash = balances.get("cash", balances.get("total_cash", 0.0))
            equity = balances.get("total_equity", 0.0)
            market_value = balances.get("market_value", 0.0)

            return {
                "cash": float(cash),
                "positions_value": float(market_value),
                "total_equity": float(equity),
                "initial_cash": float(equity),  # Tradier doesn't expose initial deposit
                "buying_power": float(balances.get("buying_power", 0.0)),
                "daytrading_buying_power": float(
                    balances.get("day_trading_buying_power", 0.0)
                ),
                "pattern_day_trader": balances.get("pdt", {}).get(
                    "status", False
                ) if isinstance(balances.get("pdt"), dict) else False,
                "trading_blocked": False,
                "account_blocked": False,
            }
        except Exception as e:
            logger.error("Failed to get Tradier account: %s", e)
            return {
                "cash": 0.0,
                "positions_value": 0.0,
                "total_equity": 0.0,
                "initial_cash": 0.0,
            }
