import logging
from typing import Optional, Tuple, List

import numpy as np
from abides_core import Message, NanosecondTime
from abides_core.utils import ns_date, fmt_ts

from ..generators import OrderSizeGenerator
from ..messages.query import QuerySpreadResponseMsg
from ..messages.marketdata import L1SubReqMsg, L1DataMsg
from ..orders import Side
from .trading_agent import TradingAgent
from .base_lopm import BaseLOPM

logger = logging.getLogger(__name__)


class TWAPAy2(BaseLOPM):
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
        passive_wait_pct: float = 0.9,
        passive_depth_from_near=0,
        subscription_time_period: Optional[NanosecondTime] = None,
        wakeup_time_horizon: Optional[Tuple[NanosecondTime]] = None,
        wakeup_time_period: Optional[NanosecondTime] = None,
        total_qty=1000,
        log_orders: bool = False,
        side: Optional[Side] = None,
    ) -> None:
        if (wakeup_time_horizon[1] - wakeup_time_horizon[0]) % wakeup_time_period == 0:
            wakeup_time_horizon[1] += wakeup_time_period
        interval_limits = np.arange(
            wakeup_time_horizon[0], wakeup_time_horizon[1], wakeup_time_period
        )
        interval_qty = int(total_qty / (len(interval_limits) - 1))
        schedule = [
            [(interval_limits[i], interval_limits[i + 1]), interval_qty]
            for i in range(len(interval_limits) - 1)
        ]
        super().__init__(
            id=id,
            name=name,
            type=type,
            random_state=random_state,
            symbol=symbol,
            starting_cash=starting_cash,
            schedule=schedule,
            passive_wait_pct=passive_wait_pct,
            passive_depth_from_near=passive_depth_from_near,
            subscription_time_period=subscription_time_period,
            log_orders=log_orders,
            side=side,
        )
