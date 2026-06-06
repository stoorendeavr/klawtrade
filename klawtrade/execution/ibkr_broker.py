"""Interactive Brokers broker for real paper (or live) trading.

Uses the ib_insync library to connect to TWS or IB Gateway and submit
limit orders via the IBKR API.

Environment variables:
    IBKR_HOST       - TWS/Gateway host (default "127.0.0.1")
    IBKR_PORT       - TWS/Gateway port (default 7497 for paper, 7496 for live)
    IBKR_CLIENT_ID  - unique client ID for the connection (default 1)
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
from datetime import datetime, timezone
from typing import Optional

from ib_insync import IB, LimitOrder, Stock, Trade

from klawtrade.execution.broker import Broker
from klawtrade.storage.models import Order, OrderStatus, Position

logger = logging.getLogger(__name__)

# Map IBKR order status strings -> our OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "PendingSubmit": OrderStatus.PENDING,
    "PendingCancel": OrderStatus.PENDING,
    "PreSubmitted": OrderStatus.SUBMITTED,
    "Submitted": OrderStatus.SUBMITTED,
    "ApiPending": OrderStatus.PENDING,
    "ApiCancelled": OrderStatus.CANCELLED,
    "Cancelled": OrderStatus.CANCELLED,
    "Filled": OrderStatus.FILLED,
    "Inactive": OrderStatus.REJECTED,
}

_DEFAULT_HOST = "127.0.0.1"
_PAPER_PORT = 7497
_LIVE_PORT = 7496
_DEFAULT_CLIENT_ID = 1


def ibkr_keys_present() -> bool:
    """Check if IB Gateway / TWS is likely running and reachable.

    Performs a quick TCP probe against the configured host and port.
    Returns True if the port is open, False otherwise.
    """
    host = os.environ.get("IBKR_HOST", _DEFAULT_HOST)
    port = int(os.environ.get("IBKR_PORT", str(_PAPER_PORT)))
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


class IBKRBroker(Broker):
    """Real Interactive Brokers paper/live broker using ib_insync."""

    def __init__(self, paper: bool = True) -> None:
        self._host = os.environ.get("IBKR_HOST", _DEFAULT_HOST)
        default_port = _PAPER_PORT if paper else _LIVE_PORT
        self._port = int(os.environ.get("IBKR_PORT", str(default_port)))
        self._client_id = int(os.environ.get("IBKR_CLIENT_ID", str(_DEFAULT_CLIENT_ID)))
        self._paper = paper
        self._ib = IB()
        self._connected = False
        logger.info(
            "IBKRBroker initialised (paper=%s, host=%s, port=%d, clientId=%d)",
            paper, self._host, self._port, self._client_id,
        )

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Establish connection to TWS / IB Gateway."""
        if self._connected and self._ib.isConnected():
            return
        try:
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._ib.connect(
                    self._host,
                    self._port,
                    clientId=self._client_id,
                    readonly=False,
                ),
            )
            self._connected = True
            logger.info("Connected to IBKR at %s:%d", self._host, self._port)
        except Exception as e:
            self._connected = False
            logger.error("Failed to connect to IBKR: %s", e)
            raise

    async def disconnect(self) -> None:
        """Gracefully disconnect from TWS / IB Gateway."""
        if self._ib.isConnected():
            self._ib.disconnect()
            self._connected = False
            logger.info("Disconnected from IBKR")

    async def _ensure_connected(self) -> None:
        """Reconnect if the connection has dropped."""
        if not self._ib.isConnected():
            self._connected = False
            await self.connect()

    # ------------------------------------------------------------------
    # Broker interface
    # ------------------------------------------------------------------

    async def submit_order(self, order: Order) -> Order:
        """Submit a limit order to Interactive Brokers."""
        await self._ensure_connected()

        contract = Stock(order.symbol, "SMART", "USD")
        action = "BUY" if order.side == "buy" else "SELL"

        ib_order = LimitOrder(
            action=action,
            totalQuantity=order.quantity,
            lmtPrice=round(order.limit_price, 2),
            tif="DAY",
        )

        try:
            trade: Trade = self._ib.placeOrder(contract, ib_order)

            # Allow a brief moment for the order to be acknowledged
            await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._ib.sleep(1),
            )

            order.broker_order_id = str(trade.order.orderId)
            status_str = trade.orderStatus.status
            order.status = _STATUS_MAP.get(status_str, OrderStatus.SUBMITTED)

            # Check if already filled
            if status_str == "Filled":
                order.status = OrderStatus.FILLED
                order.filled_at = datetime.now(timezone.utc)
                order.filled_price = trade.orderStatus.avgFillPrice or order.limit_price
                order.filled_quantity = int(trade.orderStatus.filled) if trade.orderStatus.filled else order.quantity
                order.fees = trade.orderStatus.commission if trade.orderStatus.commission else 0.0

            logger.info(
                "IBKR order submitted: %s %d %s @ %.2f -> %s (id=%s)",
                order.side, order.quantity, order.symbol,
                order.limit_price, order.status.value, order.broker_order_id,
            )
            return order

        except Exception as e:
            logger.error("IBKR order submission failed: %s", e)
            order.status = OrderStatus.REJECTED
            return order

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by its IBKR order ID."""
        await self._ensure_connected()
        try:
            # Find the open trade matching this order ID
            for trade in self._ib.openTrades():
                if str(trade.order.orderId) == order_id:
                    self._ib.cancelOrder(trade.order)
                    logger.info("IBKR order %s cancelled", order_id)
                    return True

            logger.warning("IBKR order %s not found in open trades", order_id)
            return False
        except Exception as e:
            logger.error("Failed to cancel IBKR order %s: %s", order_id, e)
            return False

    async def get_order_status(self, order_id: str) -> OrderStatus:
        """Get current status of an order from IBKR."""
        await self._ensure_connected()
        try:
            for trade in self._ib.trades():
                if str(trade.order.orderId) == order_id:
                    status_str = trade.orderStatus.status
                    return _STATUS_MAP.get(status_str, OrderStatus.PENDING)

            logger.warning("IBKR order %s not found", order_id)
            return OrderStatus.REJECTED
        except Exception as e:
            logger.error("Failed to get order status for %s: %s", order_id, e)
            return OrderStatus.REJECTED

    async def get_positions(self) -> list[Position]:
        """Return all currently open positions from IBKR."""
        await self._ensure_connected()
        try:
            ib_positions = self._ib.positions()
            now = datetime.now(timezone.utc)
            positions: list[Position] = []

            for pos in ib_positions:
                if pos.position == 0:
                    continue

                symbol = pos.contract.symbol
                qty = int(abs(pos.position))
                avg_cost = float(pos.avgCost)

                # Request current market price
                current_price = avg_cost  # fallback
                try:
                    self._ib.qualifyContracts(pos.contract)
                    ticker = self._ib.reqMktData(pos.contract, snapshot=True)
                    self._ib.sleep(2)
                    if ticker.marketPrice() and ticker.marketPrice() != ticker.marketPrice().__class__():
                        current_price = float(ticker.marketPrice())
                    self._ib.cancelMktData(pos.contract)
                except Exception:
                    logger.debug("Could not fetch market price for %s, using avg cost", symbol)

                market_value = current_price * qty
                unrealized = (current_price - avg_cost) * qty
                unrealized_pct = (unrealized / (avg_cost * qty)) if avg_cost * qty != 0 else 0.0

                positions.append(
                    Position(
                        symbol=symbol,
                        quantity=qty,
                        avg_entry_price=avg_cost,
                        current_price=current_price,
                        market_value=abs(market_value),
                        unrealized_pnl=unrealized,
                        unrealized_pnl_pct=unrealized_pct,
                        opened_at=now,  # IBKR does not expose per-position open time
                        last_updated=now,
                    )
                )

            return positions
        except Exception as e:
            logger.error("Failed to get IBKR positions: %s", e)
            return []

    async def get_account(self) -> dict:
        """Return IBKR account information."""
        await self._ensure_connected()
        try:
            account_values = self._ib.accountSummary()
            summary: dict[str, str] = {}
            for av in account_values:
                summary[av.tag] = av.value

            cash = float(summary.get("TotalCashValue", 0))
            net_liq = float(summary.get("NetLiquidation", 0))
            gross_pos = float(summary.get("GrossPositionValue", 0))
            buying_power = float(summary.get("BuyingPower", 0))
            available_funds = float(summary.get("AvailableFunds", 0))

            return {
                "cash": cash,
                "positions_value": gross_pos,
                "total_equity": net_liq,
                "initial_cash": net_liq,  # IBKR does not track initial deposit
                "buying_power": buying_power,
                "available_funds": available_funds,
                "paper": self._paper,
            }
        except Exception as e:
            logger.error("Failed to get IBKR account: %s", e)
            return {
                "cash": 0.0,
                "positions_value": 0.0,
                "total_equity": 0.0,
                "initial_cash": 0.0,
            }
