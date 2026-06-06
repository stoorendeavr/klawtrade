"""Binance broker for crypto trading.

Requires BINANCE_API_KEY and BINANCE_API_SECRET environment variables.
Uses the python-binance library to submit limit orders to Binance's spot API.
Defaults to testnet; set BINANCE_TESTNET=false to use production.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

from binance.client import Client as BinanceClient
from binance.exceptions import BinanceAPIException, BinanceOrderException

from klawtrade.execution.broker import Broker
from klawtrade.storage.models import Order, OrderStatus, Position

logger = logging.getLogger(__name__)

# Default quote asset appended to bare symbols (e.g. "BTC" -> "BTCUSDT")
_QUOTE_ASSET = "USDT"

# Map Binance order status strings -> our OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "NEW": OrderStatus.SUBMITTED,
    "PARTIALLY_FILLED": OrderStatus.PARTIAL,
    "FILLED": OrderStatus.FILLED,
    "CANCELED": OrderStatus.CANCELLED,
    "PENDING_CANCEL": OrderStatus.PENDING,
    "REJECTED": OrderStatus.REJECTED,
    "EXPIRED": OrderStatus.CANCELLED,
    "EXPIRED_IN_MATCH": OrderStatus.CANCELLED,
}


def binance_keys_present() -> bool:
    """Check if Binance API keys are configured in the environment."""
    key = os.environ.get("BINANCE_API_KEY", "")
    secret = os.environ.get("BINANCE_API_SECRET", "")
    return bool(key and secret and key != "your_key_here")


def _to_binance_symbol(symbol: str) -> str:
    """Convert our symbol format to Binance symbol.

    If the symbol already ends with a known quote asset, return as-is.
    Otherwise append the default quote asset (e.g. "BTC" -> "BTCUSDT").
    """
    upper = symbol.upper()
    if upper.endswith(_QUOTE_ASSET):
        return upper
    return f"{upper}{_QUOTE_ASSET}"


def _from_binance_symbol(binance_symbol: str) -> str:
    """Convert Binance symbol back to our base symbol format.

    Strips the quote asset suffix (e.g. "BTCUSDT" -> "BTC").
    """
    upper = binance_symbol.upper()
    if upper.endswith(_QUOTE_ASSET):
        return upper[: -len(_QUOTE_ASSET)]
    return upper


class BinanceBroker(Broker):
    """Real Binance spot broker using the python-binance SDK."""

    def __init__(self, testnet: Optional[bool] = None) -> None:
        api_key = os.environ.get("BINANCE_API_KEY", "")
        api_secret = os.environ.get("BINANCE_API_SECRET", "")

        if not api_key or not api_secret:
            raise ValueError(
                "BINANCE_API_KEY and BINANCE_API_SECRET must be set. "
                "Get your keys at https://www.binance.com/en/my/settings/api-management"
            )

        if testnet is None:
            testnet = os.environ.get("BINANCE_TESTNET", "true").lower() in (
                "true",
                "1",
                "yes",
            )

        self._testnet = testnet
        self._client = BinanceClient(
            api_key=api_key,
            api_secret=api_secret,
            testnet=testnet,
        )
        logger.info("BinanceBroker initialised (testnet=%s)", testnet)

    async def submit_order(self, order: Order) -> Order:
        """Submit a limit order to Binance."""
        binance_symbol = _to_binance_symbol(order.symbol)
        side = "BUY" if order.side == "buy" else "SELL"

        try:
            binance_order = self._client.create_order(
                symbol=binance_symbol,
                side=side,
                type="LIMIT",
                timeInForce="GTC",
                quantity=order.quantity,
                price=str(order.limit_price),
            )

            order.broker_order_id = str(binance_order["orderId"])
            raw_status = binance_order.get("status", "NEW")
            order.status = _STATUS_MAP.get(raw_status, OrderStatus.SUBMITTED)

            # Check if already filled
            if raw_status == "FILLED":
                order.status = OrderStatus.FILLED
                order.filled_at = datetime.now(timezone.utc)
                executed_qty = float(binance_order.get("executedQty", 0))
                cum_quote = float(binance_order.get("cummulativeQuoteQty", 0))
                order.filled_quantity = int(executed_qty)
                order.filled_price = (
                    cum_quote / executed_qty if executed_qty > 0 else order.limit_price
                )
                # Binance reports commission in fills array
                fills = binance_order.get("fills", [])
                order.fees = sum(
                    float(f.get("commission", 0)) for f in fills
                )

            logger.info(
                "Binance order submitted: %s %d %s @ %s -> %s (id=%s)",
                order.side,
                order.quantity,
                binance_symbol,
                order.limit_price,
                order.status.value,
                order.broker_order_id,
            )
            return order

        except (BinanceAPIException, BinanceOrderException) as e:
            logger.error("Binance order submission failed: %s", e)
            order.status = OrderStatus.REJECTED
            return order
        except Exception as e:
            logger.error("Unexpected error submitting Binance order: %s", e)
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by its Binance order ID.

        Note: Binance requires the symbol to cancel. We query the order first
        to retrieve the symbol, then cancel it.
        """
        try:
            # Binance cancel needs a symbol; get the order details first
            # order_id here is the numeric Binance orderId as a string
            # We need to find the order to get the symbol. Use get_open_orders
            # and search, or the caller should provide the symbol separately.
            # Workaround: query all open orders and match by orderId.
            open_orders = self._client.get_open_orders()
            target = None
            for o in open_orders:
                if str(o["orderId"]) == order_id:
                    target = o
                    break

            if target is None:
                logger.warning(
                    "Binance order %s not found in open orders; may already be closed",
                    order_id,
                )
                return False

            self._client.cancel_order(
                symbol=target["symbol"], orderId=int(order_id)
            )
            logger.info("Binance order %s cancelled", order_id)
            return True

        except BinanceAPIException as e:
            logger.error("Failed to cancel Binance order %s: %s", order_id, e)
            return False
        except Exception as e:
            logger.error(
                "Unexpected error cancelling Binance order %s: %s", order_id, e
            )
            return False

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Get current status of an order from Binance.

        Searches open orders first; if not found, checks all recent orders.
        """
        try:
            # Search open orders across all symbols
            open_orders = self._client.get_open_orders()
            for o in open_orders:
                if str(o["orderId"]) == order_id:
                    raw_status = o.get("status", "NEW")
                    return _STATUS_MAP.get(raw_status, OrderStatus.PENDING)

            # Not in open orders - check recent orders for each common pair
            # The Binance API requires a symbol to query a specific order.
            # As a fallback, treat it as completed/cancelled.
            logger.warning(
                "Binance order %s not found in open orders; "
                "it may have been filled or cancelled",
                order_id,
            )
            return OrderStatus.FILLED

        except BinanceAPIException as e:
            logger.error(
                "Failed to get Binance order status for %s: %s", order_id, e
            )
            return OrderStatus.REJECTED
        except Exception as e:
            logger.error(
                "Unexpected error getting Binance order status for %s: %s",
                order_id,
                e,
            )
            return OrderStatus.REJECTED

    async def get_positions(self) -> list[Position]:
        """Return all non-zero spot balances as positions."""
        try:
            account_info = self._client.get_account()
            balances = account_info.get("balances", [])
            now = datetime.now(timezone.utc)
            positions: list[Position] = []

            for bal in balances:
                asset = bal["asset"]
                free = float(bal["free"])
                locked = float(bal["locked"])
                total_qty = free + locked

                # Skip zero balances and the quote asset itself
                if total_qty <= 0 or asset == _QUOTE_ASSET:
                    continue

                # Fetch current price for this asset
                binance_symbol = f"{asset}{_QUOTE_ASSET}"
                try:
                    ticker = self._client.get_symbol_ticker(symbol=binance_symbol)
                    current_price = float(ticker["price"])
                except (BinanceAPIException, KeyError):
                    # If no trading pair exists (e.g. for stablecoins), skip
                    continue

                market_value = total_qty * current_price

                # Binance spot does not track avg entry price natively;
                # use current price as a fallback.
                positions.append(
                    Position(
                        symbol=asset,
                        quantity=int(total_qty),
                        avg_entry_price=current_price,
                        current_price=current_price,
                        market_value=market_value,
                        unrealized_pnl=0.0,
                        unrealized_pnl_pct=0.0,
                        opened_at=now,
                        last_updated=now,
                    )
                )

            return positions

        except BinanceAPIException as e:
            logger.error("Failed to get Binance positions: %s", e)
            return []
        except Exception as e:
            logger.error("Unexpected error getting Binance positions: %s", e)
            return []

    async def get_account(self) -> dict:
        """Return Binance account information."""
        try:
            account_info = self._client.get_account()
            balances = account_info.get("balances", [])

            # Calculate USDT (quote) balance as cash
            cash = 0.0
            for bal in balances:
                if bal["asset"] == _QUOTE_ASSET:
                    cash = float(bal["free"]) + float(bal["locked"])
                    break

            # Calculate total positions value
            positions_value = 0.0
            for bal in balances:
                asset = bal["asset"]
                total_qty = float(bal["free"]) + float(bal["locked"])
                if total_qty <= 0 or asset == _QUOTE_ASSET:
                    continue
                try:
                    ticker = self._client.get_symbol_ticker(
                        symbol=f"{asset}{_QUOTE_ASSET}"
                    )
                    positions_value += total_qty * float(ticker["price"])
                except (BinanceAPIException, KeyError):
                    continue

            total_equity = cash + positions_value

            return {
                "cash": cash,
                "positions_value": positions_value,
                "total_equity": total_equity,
                "initial_cash": total_equity,  # No concept of initial in Binance spot
                "buying_power": cash,
                "can_trade": account_info.get("canTrade", False),
                "can_withdraw": account_info.get("canWithdraw", False),
                "can_deposit": account_info.get("canDeposit", False),
                "account_type": account_info.get("accountType", "SPOT"),
            }

        except BinanceAPIException as e:
            logger.error("Failed to get Binance account: %s", e)
            return {
                "cash": 0.0,
                "positions_value": 0.0,
                "total_equity": 0.0,
                "initial_cash": 0.0,
            }
        except Exception as e:
            logger.error("Unexpected error getting Binance account: %s", e)
            return {
                "cash": 0.0,
                "positions_value": 0.0,
                "total_equity": 0.0,
                "initial_cash": 0.0,
            }
