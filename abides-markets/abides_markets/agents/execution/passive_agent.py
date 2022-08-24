import logging
from typing import Optional

import numpy as np

from abides_core import Message, NanosecondTime

from ...messages.query import QuerySpreadResponseMsg
from ...orders import Side
from ..trading_agent import TradingAgent


logger = logging.getLogger(__name__)


class PassiveAgent(TradingAgent):
    """PassiveAgent class representing an agent placing LIMIT orders in the order book.

    Attributes:
        symbol: Name of the stock traded.
        timestamp: Order placement timestamp.
        direction: Order direction ('BID' or 'ASK').
        quantity: Order quantity.
        limit_price: Order limit price.
        log_orders: True to log the order(s) placed.
    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        timestamp: NanosecondTime,
        direction: Side,
        quantity: int,
        limit_price: Optional[int] = None,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        log_orders: bool = False,
    ) -> None:
        super().__init__(id, name, type, random_state, starting_cash, log_orders)
        self.symbol: str = symbol
        self.timestamp: NanosecondTime = timestamp
        self.direction: Side = direction
        self.quantity: int = quantity
        self.limit_price: Optional[int] = limit_price
        self.log_orders: bool = log_orders
        self.state: str = "AWAITING_WAKEUP"

    def wakeup(self, current_time: NanosecondTime) -> None:
        can_trade = super().wakeup(current_time)
        if not can_trade:
            return
        elif current_time == self.timestamp:
            if self.limit_price:
                self.place_limit_order(
                    symbol=self.symbol,
                    quantity=self.quantity,
                    side=self.direction,
                    limit_price=self.limit_price,
                )
                logger.debug(
                    "[---- {} - {} ----]: LIMIT ORDER PLACED - {} @ {}",
                    self.name,
                    current_time,
                    self.quantity,
                    self.limit_price,
                )
            else:
                self.get_current_spread(self.symbol)
                self.state = "AWAITING_SPREAD"

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        super().receive_message(current_time, sender_id, message)
        if self.state == "AWAITING_SPREAD" and isinstance(
            message, QuerySpreadResponseMsg
        ):
            bid, _, ask, _ = self.get_known_bid_ask(self.symbol)
            limit_price = bid if self.direction == "BUY" else ask
            self.place_limit_order(
                symbol=self.symbol,
                quantity=self.quantity,
                side=self.direction,
                limit_price=limit_price,
            )
            logger.debug(
                "[---- {} - {} ----]: LIMIT ORDER PLACED - {} @ {}",
                self.name,
                current_time,
                self.quantity,
                limit_price,
            )

    def get_wake_frequency(self):
        return self.timestamp - self.mkt_open
