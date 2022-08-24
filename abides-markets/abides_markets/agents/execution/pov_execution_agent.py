import sys
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from abides_core import Message, NanosecondTime

from ..trading_agent import TradingAgent
from ...messages.orderbook import OrderAcceptedMsg, OrderExecutedMsg
from ...messages.query import QueryTransactedVolResponseMsg


logger = logging.getLogger(__name__)


class POVExecutionAgent(TradingAgent):
    """
    Percentage of volume execution.
    implements a trading strategy where the agents wakes up every freq period and places an order equals to X% of the trading volume during the previous period.

    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        direction: str,
        quantity: int,
        pov,
        start_time: NanosecondTime,
        freq: NanosecondTime,
        lookback_period: str,
        end_time: Optional[NanosecondTime] = None,
        poisson_arrival: bool = False,
        trade: bool = True,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        log_orders: bool = False,
    ) -> None:
        super().__init__(id, name, type, random_state, starting_cash, log_orders)

        self.log_events: bool = True  # save events for plotting
        self.symbol: str = symbol
        self.direction: str = direction
        self.quantity: int = quantity
        self.rem_quantity: int = quantity
        self.pov = pov
        self.start_time: NanosecondTime = start_time
        self.end_time: Optional[NanosecondTime] = end_time
        self.freq: NanosecondTime = freq
        self.poisson_arrival = poisson_arrival
        if self.poisson_arrival:
            self.arrival_rate = self.freq

        self.look_back_period: str = lookback_period
        self.trade = trade
        self.accepted_orders = []
        self.state = "AWAITING_WAKEUP"

        warnings.warn(
            "Running a configuration using POVExecutionAgent requires an ExchangeAgent with "
            "attribute `stream_history` set to a large value, recommended at sys.maxsize."
        )
        self.processEndTime()

    def processEndTime(self) -> None:
        """Make end time of POV order sensible, i.e. if a time is given leave it alone; else, add 24 hours to start."""
        if self.end_time is None:
            self.end_time = self.start_time + pd.to_timedelta("24 hours").nanoseconds

    def wakeup(self, current_time: NanosecondTime):
        can_trade = super().wakeup(current_time)
        self.set_wakeup(current_time + self.get_wake_frequency())
        if not can_trade:
            return
        if (
            self.trade
            and self.rem_quantity > 0
            and self.start_time < current_time < self.end_time
        ):
            self.cancel_all_orders()
            self.get_current_spread(self.symbol, depth=sys.maxsize)
            self.get_transacted_volume(self.symbol, self.look_back_period)
            self.state = "AWAITING_TRANSACTED_VOLUME"

    def get_wake_frequency(self) -> NanosecondTime:
        if not self.poisson_arrival:
            return self.freq
        else:
            delta_time = self.random_state.exponential(scale=self.arrival_rate)
            return int(round(delta_time))

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        super().receive_message(current_time, sender_id, message)
        if isinstance(message, OrderExecutedMsg):
            self.handleOrderExecution(current_time, message)
        elif isinstance(message, OrderAcceptedMsg):
            self.handleOrderAcceptance(current_time, message)

        if current_time > self.end_time:
            logger.debug(
                "[---- {} - {} ----]: current time {} is after specified end time of POV order {}. TRADING CONCLUDED.",
                self.name,
                current_time,
                self.end_time,
            )
            return

        if (
            self.rem_quantity > 0
            and self.state == "AWAITING_TRANSACTED_VOLUME"
            and isinstance(message, QueryTransactedVolResponseMsg)
            and self.transacted_volume[self.symbol] is not None
            and current_time > self.start_time
        ):
            qty = round(self.pov * sum(self.transacted_volume[self.symbol]))
            self.cancel_all_orders()
            self.place_market_order(self.symbol, qty, self.direction)
            logger.debug(
                "[---- {} - {} ----]: TOTAL TRANSACTED VOLUME IN THE LAST {} = {}",
                self.name,
                current_time,
                self.look_back_period,
                self.transacted_volume[self.symbol],
            )
            logger.debug(
                "[---- {} - {} ----]: MARKET ORDER PLACED - {}",
                self.name,
                current_time,
                qty,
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
            "[---- {} - {} ----]: REMAINING QUANTITY (NOT EXECUTED): {}",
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
