import logging
from typing import Optional, Tuple, List

import numpy as np
from abides_core import Message, NanosecondTime
from abides_core.utils import ns_date, fmt_ts

from ..generators import OrderSizeGenerator
from ..messages.query import QuerySpreadResponseMsg
from ..messages.marketdata import (
    L1SubReqMsg,
    L1DataMsg,
    TransactedVolSubReqMsg,
    TransactedVolDataMsg,
)
from ..orders import Side
from .trading_agent import TradingAgent


logger = logging.getLogger(__name__)


class BaseLOPM(TradingAgent):
    """
    base limit order placement model agent
    """

    def __init__(
        self,
        id: int,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        symbol: str = "ABM",
        starting_cash: int = 100000,
        schedule: List[Tuple[Tuple[NanosecondTime, NanosecondTime], int]] = None,
        passive_wait_pct: float = 0.9,
        passive_depth_from_near=0,
        subscription_time_period: Optional[NanosecondTime] = None,
        log_orders: bool = False,
        side: Optional[Side] = None,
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
        self.schedule = schedule
        self.side = side
        self.symbol: str = symbol  # symbol to trade
        self.subscription_time_period = subscription_time_period
        self.passive_wait_pct = passive_wait_pct
        self.passive_depth_from_near = passive_depth_from_near
        ##
        schedule_current = self.schedule.pop(0)
        self.current_sub_start = schedule_current[0][0]
        self.current_sub_end = schedule_current[0][1]
        self.current_wait_end = self.current_sub_start + int(
            (self.current_sub_end - self.current_sub_start) * self.passive_wait_pct
        )
        self.current_sub_target_qty = schedule_current[1]

    def wakeup(self, current_time: NanosecondTime) -> None:
        # Parent class handles discovery of exchange times and market_open wakeup call.
        super().wakeup(current_time)

        if not self.mkt_open or not self.mkt_close:
            # TradingAgent handles discovery of exchange times.
            super().request_data_subscription(
                L1SubReqMsg(
                    symbol=self.symbol,
                    freq=self.subscription_time_period,
                )
            )
            super().request_data_subscription(
                TransactedVolSubReqMsg(
                    symbol=self.symbol,
                    freq=0,
                    lookback="5min",
                )
            )

            self.set_wakeup(self.current_sub_start)
        else:
            if current_time == self.current_sub_start:
                self.placeOrderPassive(
                    self.current_sub_target_qty,
                    depth_from_near=self.passive_depth_from_near,
                )
                self.set_wakeup(self.current_wait_end)
            elif current_time == self.current_wait_end:
                self.cancel_all_orders()
                if self.current_sub_target_qty > 0:
                    self.placeOrderAggressive(self.current_sub_target_qty)
                self.set_wakeup(self.current_sub_end)
            elif current_time == self.current_sub_end:
                if len(self.schedule) == 0:
                    return
                schedule_current = self.schedule.pop(0)
                self.current_sub_start = schedule_current[0][0]
                self.current_sub_end = schedule_current[0][1]
                self.current_wait_end = self.current_sub_start + int(
                    (self.current_sub_end - self.current_sub_start)
                    * self.passive_wait_pct
                )
                self.current_sub_target_qty = (
                    schedule_current[1] + self.current_sub_target_qty
                )
                if self.current_sub_start == current_time:
                    self.wakeup(current_time)
                else:
                    self.set_wakeup(self.current_sub_start)
            else:
                raise ValueError("wake up at unexpected time")

    def kernel_stopping(self) -> None:
        return

    def placeOrderAggressive(self, qty) -> None:
        # print(f"perturbation agent placing order {self.child_qty} shares")
        self.place_market_order(
            symbol=self.symbol,
            quantity=qty,
            side=self.side,
        )

    def placeOrderPassive(self, qty, depth_from_near=0) -> None:
        # print(f"perturbation agent placing order {self.child_qty} shares")
        if self.side == Side.BID:
            limit_price = self.best_bid - depth_from_near
            if limit_price >= self.best_ask:
                limit_price = self.best_ask - 1
        else:
            limit_price = self.best_ask + depth_from_near
            if limit_price <= self.best_bid:
                limit_price = self.best_bid + 1
        self.place_limit_order(
            symbol=self.symbol,
            limit_price=limit_price,
            quantity=qty,
            side=self.side,
        )

    def receive_message(
        self, current_time: NanosecondTime, sender_id: int, message: Message
    ) -> None:
        # Parent class schedules market open wakeup call once market open/close times are known.
        super().receive_message(current_time, sender_id, message)

        if isinstance(message, L1DataMsg):
            self.best_bid = message.bid[0] if message.bid != None else None
            self.best_ask = message.ask[0] if message.ask != None else None
        if isinstance(message, TransactedVolDataMsg):
            self.logEvent(message)

    def order_executed(self, order):
        super().order_executed(order)
        self.current_sub_target_qty = self.current_sub_target_qty - order.quantity
