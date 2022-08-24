import logging
from typing import Optional, Tuple

import numpy as np

from abides_core import Message, NanosecondTime
from abides_core.utils import ns_date

from ..generators import OrderSizeGenerator
from ..messages.query import QuerySpreadResponseMsg
from ..messages.marketdata import L1SubReqMsg, L1DataMsg
from ..orders import Side
from .trading_agent import TradingAgent


logger = logging.getLogger(__name__)


class TwapAy(TradingAgent):
    """
    twap execution agent
    """

    def __init__(
        self,
        id: int,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        symbol: str = "ABM",
        starting_cash: int = 100000,
        log_orders: bool = False,
        wakeup_time_horizon: Optional[Tuple[NanosecondTime]] = None,
        wakeup_time_period: Optional[NanosecondTime] = None,
        total_qty=1000,
        side=Side.BID,
        LOPM: str = "full_MO",
    ) -> None:
        super().__init__(
            id,
            name,
            type,
            random_state,
            starting_cash,
            log_orders,
            use_get_wake_frequency=False,
        )
        self.wakeup_time_horizon: Tuple[NanosecondTime] = wakeup_time_horizon
        self.wakeup_time_period: NanosecondTime = wakeup_time_period
        self.child_qty = int(
            total_qty
            / np.floor(
                (wakeup_time_horizon[1] - wakeup_time_horizon[0])
                / self.wakeup_time_period
            )
        )
        self.side = side
        self.LOPM = LOPM
        self.symbol: str = symbol  # symbol to trade

    def wakeup(self, current_time: NanosecondTime) -> None:
        # Parent class handles discovery of exchange times and market_open wakeup call.
        super().wakeup(current_time)

        if not self.mkt_open or not self.mkt_close:
            # TradingAgent handles discovery of exchange times.
            super().request_data_subscription(
                L1SubReqMsg(
                    symbol=self.symbol,
                    freq=self.wakeup_time_period / 2,
                )
            )
            self.set_wakeup(self.wakeup_time_horizon[0])
        else:
            self.placeOrder()
            if self.current_time < self.wakeup_time_horizon[1]:
                self.set_wakeup(self.current_time + self.wakeup_time_period)

    def kernel_stopping(self) -> None:
        return

    def placeOrder(self) -> None:
        # place order in random direction at a mid
        # print(f"perturbation agent placing order {self.child_qty} shares")
        if self.LOPM == "full_MO":
            self.place_market_order(
                symbol=self.symbol,
                quantity=self.child_qty,
                side=self.side,
            )

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        # Parent class schedules market open wakeup call once market open/close times are known.
        super().receive_message(current_time, sender_id, message)

        if isinstance(message, L1DataMsg):
            self.bid = message.bid
            self.ask = message.ask
