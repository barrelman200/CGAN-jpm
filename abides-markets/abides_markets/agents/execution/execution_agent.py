import datetime
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from abides_core import Message, NanosecondTime

from ...messages.orderbook import OrderAcceptedMsg, OrderExecutedMsg
from ...messages.query import QuerySpreadResponseMsg
from ...orders import Side
from ..trading_agent import TradingAgent


logger = logging.getLogger(__name__)


class ExecutionAgent(TradingAgent):
    """
    General execution class that inplements common features for twap and vwap execution agents
    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        direction: Side,
        quantity: int,
        execution_time_horizon: List[NanosecondTime],
        trade: bool = True,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        log_orders: bool = False,
    ) -> None:
        super().__init__(id, name, type, random_state, starting_cash, log_orders)
        self.symbol: str = symbol
        self.direction: Side = direction
        self.quantity: int = quantity
        self.execution_time_horizon: List[NanosecondTime] = execution_time_horizon

        self.start_time: NanosecondTime = self.execution_time_horizon[0]
        self.end_time: NanosecondTime = self.execution_time_horizon[-1]
        self.schedule: Optional[Dict] = None

        self.rem_quantity: int = quantity
        self.arrival_price = None

        self.accepted_orders: List = []
        self.trade: bool = trade
        self.log_orders: bool = log_orders

    def kernel_stopping(self) -> None:
        super().kernel_stopping()
        if self.trade:
            slippage = (
                self.get_average_transaction_price() - self.arrival_price
                if self.direction.is_bid()
                else self.arrival_price - self.get_average_transaction_price()
            )
            self.logEvent("DIRECTION", self.direction, True)
            self.logEvent("TOTAL_QTY", self.quantity, True)
            self.logEvent("REM_QTY", self.rem_quantity, True)
            self.logEvent("ARRIVAL_MID", self.arrival_price, True)
            self.logEvent("AVG_TXN_PRICE", self.get_average_transaction_price(), True)
            self.logEvent("SLIPPAGE", slippage, True)

    def wakeup(self, current_time: NanosecondTime) -> None:
        # TODO: Should return bool to match parent class
        can_trade = super().wakeup(current_time)
        if not can_trade:
            return
        if self.trade:
            try:
                self.set_wakeup(
                    [
                        time
                        for time in self.execution_time_horizon
                        if time > current_time
                    ][0]
                )
            except IndexError:
                pass

            self.get_current_spread(self.symbol, depth=1000)
            self.state = "AWAITING_SPREAD"

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        super().receive_message(current_time, sender_id, message)
        if isinstance(message, OrderExecutedMsg):
            self.handleOrderExecution(current_time, message)
        elif isinstance(message, OrderAcceptedMsg):
            self.handleOrderAcceptance(current_time, message)
        if (
            self.rem_quantity > 0
            and self.state == "AWAITING_SPREAD"
            and isinstance(message, QuerySpreadResponseMsg)
        ):
            self.cancel_all_orders()
            self.place_orders(current_time)

    def handleOrderExecution(
        self, current_time: NanosecondTime, message: Message
    ) -> None:
        executed_order = message.order
        self.executed_orders.append(executed_order)
        executed_qty = sum(
            executed_order.quantity for executed_order in self.executed_orders
        )
        self.rem_quantity = self.quantity - executed_qty
        logger.debug(
            "[---- {} - {} ----]: LIMIT ORDER EXECUTED - {} @ {}",
            self.name,
            current_time,
            executed_order.quantity,
            executed_order.fill_price,
        )
        logger.debug(
            "[---- {} - {} ----]: EXECUTED QUANTITY: {}",
            self.name,
            current_time,
            executed_qty,
        )
        logger.debug(
            "[---- {} - {} ----]: REMAINING QUANTITY: {}",
            self.name,
            current_time,
            self.rem_quantity,
        )
        logger.debug(
            "[---- {} - {} ----]: % EXECUTED: {}",
            self.name,
            current_time,
            round((1 - self.rem_quantity / self.quantity) * 100, 2),
        )

    def handleOrderAcceptance(
        self, current_time: NanosecondTime, message: Message
    ) -> None:
        accepted_order = message.order
        self.accepted_orders.append(accepted_order)
        accepted_qty = sum(
            accepted_order.quantity for accepted_order in self.accepted_orders
        )
        logger.debug(
            "[---- {} - {} ----]: ACCEPTED QUANTITY : {}",
            self.name,
            current_time,
            accepted_qty,
        )

    def place_orders(self, current_time: NanosecondTime) -> None:
        if current_time == self.execution_time_horizon[-2]:
            self.place_market_order(
                symbol=self.symbol, quantity=self.rem_quantity, side=self.direction
            )
        elif current_time in self.execution_time_horizon[:-2]:
            bid, _, ask, _ = self.get_known_bid_ask(self.symbol)

            if current_time == self.start_time:
                self.arrival_price = (bid + ask) / 2
                logger.debug(
                    "[---- {} - {} ----]: Arrival Mid Price {}",
                    self.name,
                    current_time,
                    self.arrival_price,
                )

            qty = self.schedule[
                pd.Interval(current_time, current_time + datetime.timedelta(minutes=1))
            ]
            price = ask if self.direction == "BUY" else bid

            self.place_limit_order(
                symbol=self.symbol, quantity=qty, side=self.direction, limit_price=price
            )
            logger.debug(
                "[---- {} - {} ----]: LIMIT ORDER PLACED - {} @ {}",
                self.name,
                current_time,
                qty,
                price,
            )

    def get_wake_frequency(self):
        return self.execution_time_horizon[0] - self.mkt_open
