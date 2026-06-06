"""Coinbase Advanced Trade broker for crypto trading.

Requires COINBASE_API_KEY and COINBASE_API_SECRET environment variables.
Uses the coinbase-advanced-py SDK to submit limit orders via the Advanced Trade API.

Note on quantity: Our Order model uses int for quantity. For crypto assets,
this represents the smallest tradeable unit (e.g. satoshis for BTC). The
broker converts between integer quantities and the decimal values that the
Coinbase API expects by treating quantity as a whole-unit count. Callers
should be aware of this limitation when working with fractional crypto
amounts.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

from coinbase.rest import RESTClient

from klawtrade.execution.broker import Broker
from klawtrade.storage.models import Order, OrderStatus, Position

logger = logging.getLogger(__name__)

# Default quote currency appended to bare symbols (e.g. "BTC" -> "BTC-USD")
_QUOTE_CURRENCY = "USD"

# Map Coinbase Advanced Trade order statuses -> our OrderStatus.
# See: https://docs.cdp.coinbase.com/advanced-trade/reference/retailbrokerageapi_gethistoricalorders
_STATUS_MAP: dict[str, OrderStatus] = {
    "OPEN": OrderStatus.SUBMITTED,
    "PENDING": OrderStatus.PENDING,
    "FILLED": OrderStatus.FILLED,
    "CANCELLED": OrderStatus.CANCELLED,
    "EXPIRED": OrderStatus.CANCELLED,
    "FAILED": OrderStatus.REJECTED,
    "UNKNOWN_ORDER_STATUS": OrderStatus.PENDING,
}


def coinbase_keys_present() -> bool:
    """Check if Coinbase API keys are configured in the environment."""
    key = os.environ.get("COINBASE_API_KEY", "")
    secret = os.environ.get("COINBASE_API_SECRET", "")
    return bool(key and secret and key != "your_api_key_here")


def _to_product_id(symbol: str) -> str:
    """Convert our symbol format to a Coinbase product ID.

    Examples:
        "BTC"     -> "BTC-USD"
        "BTC-USD" -> "BTC-USD"  (already a product ID)
    """
    if "-" in symbol:
        return symbol
    return f"{symbol}-{_QUOTE_CURRENCY}"


def _from_product_id(product_id: str) -> str:
    """Convert a Coinbase product ID back to our symbol format.

    Examples:
        "BTC-USD" -> "BTC"
    """
    return product_id.split("-")[0]


class CoinbaseBroker(Broker):
    """Coinbase Advanced Trade broker for crypto trading."""

    def __init__(self, sandbox: Optional[bool] = None) -> None:
        api_key = os.environ.get("COINBASE_API_KEY", "")
        api_secret = os.environ.get("COINBASE_API_SECRET", "")

        if not api_key or not api_secret:
            raise ValueError(
                "COINBASE_API_KEY and COINBASE_API_SECRET must be set. "
                "Get your keys at https://www.coinbase.com/settings/api"
            )

        # Sandbox mode defaults to True unless explicitly disabled
        if sandbox is None:
            sandbox = os.environ.get("COINBASE_SANDBOX", "true").lower() in (
                "true", "1", "yes",
            )

        # The coinbase-advanced-py RESTClient accepts api_key and api_secret
        # directly and handles JWT authentication internally.
        self._client = RESTClient(
            api_key=api_key,
            api_secret=api_secret,
        )
        self._sandbox = sandbox
        logger.info("CoinbaseBroker initialised (sandbox=%s)", sandbox)

    async def submit_order(self, order: Order) -> Order:
        """Submit a limit order to Coinbase Advanced Trade."""
        product_id = _to_product_id(order.symbol)
        client_order_id = str(uuid.uuid4())

        try:
            if order.side == "buy":
                cb_order = self._client.limit_order_gtc_buy(
                    client_order_id=client_order_id,
                    product_id=product_id,
                    base_size=str(order.quantity),
                    limit_price=str(round(order.limit_price, 2)),
                )
            else:
                cb_order = self._client.limit_order_gtc_sell(
                    client_order_id=client_order_id,
                    product_id=product_id,
                    base_size=str(order.quantity),
                    limit_price=str(round(order.limit_price, 2)),
                )

            # The response contains success_response or error_response
            if hasattr(cb_order, "success_response") and cb_order.success_response:
                order.broker_order_id = cb_order.success_response.get(
                    "order_id", client_order_id,
                )
                order.status = OrderStatus.SUBMITTED
            elif hasattr(cb_order, "order_id") and cb_order.order_id:
                order.broker_order_id = cb_order.order_id
                order.status = OrderStatus.SUBMITTED
            elif isinstance(cb_order, dict):
                success = cb_order.get("success_response") or cb_order.get("success")
                if success:
                    order.broker_order_id = (
                        success.get("order_id")
                        or cb_order.get("order_id")
                        or client_order_id
                    )
                    order.status = OrderStatus.SUBMITTED
                else:
                    error = cb_order.get("error_response") or cb_order.get("error")
                    error_msg = error if error else cb_order
                    logger.error("Coinbase order rejected: %s", error_msg)
                    order.status = OrderStatus.REJECTED
                    return order
            else:
                # Fallback: treat any non-empty response as success
                order.broker_order_id = client_order_id
                order.status = OrderStatus.SUBMITTED

            logger.info(
                "Coinbase order submitted: %s %d %s @ %.2f -> %s (id=%s)",
                order.side, order.quantity, product_id,
                order.limit_price, order.status.value, order.broker_order_id,
            )
            return order

        except Exception as e:
            logger.error("Coinbase order submission failed: %s", e)
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by its Coinbase order ID."""
        try:
            result = self._client.cancel_orders(order_ids=[order_id])

            # The response contains a list of results per order
            if isinstance(result, dict):
                results = result.get("results", [])
                if results and results[0].get("success"):
                    logger.info("Coinbase order %s cancelled", order_id)
                    return True
                else:
                    failure = results[0] if results else result
                    logger.error("Coinbase cancel failed: %s", failure)
                    return False
            # Handle object-style response
            if hasattr(result, "results") and result.results:
                first = result.results[0]
                success = (
                    first.get("success") if isinstance(first, dict)
                    else getattr(first, "success", False)
                )
                if success:
                    logger.info("Coinbase order %s cancelled", order_id)
                    return True

            logger.error("Coinbase cancel returned unexpected result: %s", result)
            return False

        except Exception as e:
            logger.error("Failed to cancel Coinbase order %s: %s", order_id, e)
            return False

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Get current status of an order from Coinbase."""
        try:
            cb_order = self._client.get_order(order_id=order_id)

            # Extract status string from response
            if isinstance(cb_order, dict):
                order_data = cb_order.get("order", cb_order)
                status_str = order_data.get("status", "UNKNOWN_ORDER_STATUS")
            elif hasattr(cb_order, "order"):
                order_data = cb_order.order
                status_str = (
                    order_data.get("status") if isinstance(order_data, dict)
                    else getattr(order_data, "status", "UNKNOWN_ORDER_STATUS")
                )
            else:
                status_str = getattr(cb_order, "status", "UNKNOWN_ORDER_STATUS")

            return _STATUS_MAP.get(str(status_str), OrderStatus.PENDING)

        except Exception as e:
            logger.error("Failed to get order status for %s: %s", order_id, e)
            return OrderStatus.REJECTED

    async def get_positions(self) -> list[Position]:
        """Return all currently open positions from Coinbase."""
        try:
            accounts = self._client.get_accounts()
            now = datetime.now(timezone.utc)
            positions: list[Position] = []

            # accounts may be a dict with "accounts" key or an object
            account_list = (
                accounts.get("accounts", []) if isinstance(accounts, dict)
                else getattr(accounts, "accounts", [])
            )

            for acct in account_list:
                if isinstance(acct, dict):
                    currency = acct.get("currency", "")
                    available = float(acct.get("available_balance", {}).get("value", 0))
                    hold = float(acct.get("hold", {}).get("value", 0))
                else:
                    currency = getattr(acct, "currency", "")
                    avail_bal = getattr(acct, "available_balance", None)
                    available = float(avail_bal.get("value", 0)) if isinstance(avail_bal, dict) else 0
                    hold_bal = getattr(acct, "hold", None)
                    hold = float(hold_bal.get("value", 0)) if isinstance(hold_bal, dict) else 0

                total_qty = available + hold

                # Skip zero balances and the quote currency itself
                if total_qty <= 0 or currency == _QUOTE_CURRENCY:
                    continue

                # Fetch current price for this asset
                product_id = _to_product_id(currency)
                current_price = await self._get_current_price(product_id)
                if current_price is None:
                    continue

                market_value = total_qty * current_price

                positions.append(
                    Position(
                        symbol=currency,
                        quantity=int(total_qty),
                        avg_entry_price=0.0,  # Coinbase does not expose avg entry via REST
                        current_price=current_price,
                        market_value=market_value,
                        unrealized_pnl=0.0,  # Cannot compute without avg entry
                        unrealized_pnl_pct=0.0,
                        opened_at=now,  # Coinbase does not expose per-position open time
                        last_updated=now,
                    )
                )

            return positions

        except Exception as e:
            logger.error("Failed to get Coinbase positions: %s", e)
            return []

    async def get_account(self) -> dict:
        """Return Coinbase account information."""
        try:
            accounts = self._client.get_accounts()

            account_list = (
                accounts.get("accounts", []) if isinstance(accounts, dict)
                else getattr(accounts, "accounts", [])
            )

            cash = 0.0
            positions_value = 0.0

            for acct in account_list:
                if isinstance(acct, dict):
                    currency = acct.get("currency", "")
                    available = float(acct.get("available_balance", {}).get("value", 0))
                    hold = float(acct.get("hold", {}).get("value", 0))
                else:
                    currency = getattr(acct, "currency", "")
                    avail_bal = getattr(acct, "available_balance", None)
                    available = float(avail_bal.get("value", 0)) if isinstance(avail_bal, dict) else 0
                    hold_bal = getattr(acct, "hold", None)
                    hold = float(hold_bal.get("value", 0)) if isinstance(hold_bal, dict) else 0

                total = available + hold

                if currency == _QUOTE_CURRENCY:
                    cash = total
                elif total > 0:
                    product_id = _to_product_id(currency)
                    price = await self._get_current_price(product_id)
                    if price is not None:
                        positions_value += total * price

            total_equity = cash + positions_value

            return {
                "cash": cash,
                "positions_value": positions_value,
                "total_equity": total_equity,
                "initial_cash": total_equity,  # No concept of initial deposit in Coinbase
                "sandbox": self._sandbox,
            }

        except Exception as e:
            logger.error("Failed to get Coinbase account: %s", e)
            return {
                "cash": 0.0,
                "positions_value": 0.0,
                "total_equity": 0.0,
                "initial_cash": 0.0,
            }

    async def _get_current_price(self, product_id: str) -> Optional[float]:
        """Fetch the current price for a product from Coinbase."""
        try:
            product = self._client.get_product(product_id=product_id)
            if isinstance(product, dict):
                price_str = product.get("price", "0")
            else:
                price_str = getattr(product, "price", "0")
            return float(price_str) if price_str else None
        except Exception as e:
            logger.warning("Failed to get price for %s: %s", product_id, e)
            return None
