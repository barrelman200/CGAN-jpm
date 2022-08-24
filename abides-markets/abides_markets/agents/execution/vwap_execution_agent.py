import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ...orders import Side
from .execution_agent import ExecutionAgent


logger = logging.getLogger(__name__)


class VWAPExecutionAgent(ExecutionAgent):
    """VWAP (Volume Weighted Average Price) Execution Agent.

    Breaks up the parent order and releases dynamically smaller chunks of the order to
    the market using stock specific historical volume profiles. Aims to execute the
    parent order as close as possible to the VWAP average price.
    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        direction: Side,
        quantity: int,
        execution_time_horizon,
        freq: int,
        volume_profile_path: str,
        trade: bool = True,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
        log_orders: bool = False,
    ) -> None:
        super().__init__(
            id,
            symbol,
            starting_cash,
            direction,
            quantity,
            execution_time_horizon,
            trade,
            name,
            type,
            random_state,
            log_orders,
        )

        self.freq: int = freq
        self.volume_profile_path: str = volume_profile_path
        self.schedule: Dict = self.generate_schedule()

    def generate_schedule(self) -> Dict:

        if self.volume_profile_path is None:
            volume_profile = VWAPExecutionAgent.synthetic_volume_profile(
                self.start_time, self.freq
            )
        else:
            volume_profile = pd.read_pickle(self.volume_profile_path).to_dict()

        schedule = {}
        bins = pd.interval_range(
            start=self.start_time, end=self.end_time, freq=self.freq
        )
        for b in bins:
            schedule[b] = round(volume_profile[b.left] * self.quantity)
        logger.debug("[---- {} {} - Schedule ----]:", self.name, self.current_time)
        logger.debug(
            "[---- {} {} - Total Number of Orders ----]: {}",
            self.name,
            self.current_time,
            len(schedule),
        )
        for t, q in schedule.items():
            logger.debug(
                "From: {}, To: {}, Quantity: {}", t.left.time(), t.right.time(), q
            )
        return schedule

    @staticmethod
    def synthetic_volume_profile(date, freq: int) -> Dict:
        mkt_open = pd.to_datetime(date.date()) + pd.to_timedelta("09:30:00").nanoseconds
        mkt_close = (
            pd.to_datetime(date.date()) + pd.to_timedelta("16:00:00").nanoseconds
        )
        day_range = pd.date_range(mkt_open, mkt_close, freq=f"{freq}s")

        vol_profile = {}
        for t, x in zip(
            day_range, range(int(-len(day_range) / 2), int(len(day_range) / 2), 1)
        ):
            vol_profile[t] = x**2 + 2 * x + 2

        factor = 1.0 / sum(vol_profile.values())
        vol_profile = {k: v * factor for k, v in vol_profile.items()}

        return vol_profile
