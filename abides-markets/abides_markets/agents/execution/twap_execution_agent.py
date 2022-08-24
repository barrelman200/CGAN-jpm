import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from abides_core import NanosecondTime

from ...orders import Side
from .execution_agent import ExecutionAgent


logger = logging.getLogger(__name__)


class TWAPExecutionAgent(ExecutionAgent):
    """TWAP (Time Weighted Average Price) Execution Agent.

    - Aims to execute the parent order as close as possible to the TWAP average price.

    - Breaks up the parent order and releases dynamically smaller chunks of the order to
      the market using evenly divided time slots during the execution time horizon.

      e.g. 18,000 shares - to be executed between 09:32:00 and 09:35:00 --> 18,000
      shares over 3 minutes = 100 shares per second.
    """

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        direction: Side,
        quantity: int,
        execution_time_horizon: List[NanosecondTime],
        freq,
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

        self.freq = freq
        self.schedule: Dict = self.generate_schedule()

    def generate_schedule(self) -> Dict:
        schedule = {}
        bins = pd.interval_range(
            start=self.start_time, end=self.end_time, freq=self.freq
        )
        child_quantity = int(self.quantity / len(self.execution_time_horizon))
        for b in bins:
            schedule[b] = child_quantity
        logger.debug("[---- {} {} - Schedule ----]:", self.name, self.current_time)
        logger.debug(
            "[---- {} {}  - Total Number of Orders ----]: {}",
            self.name,
            self.current_time,
            len(schedule),
        )
        for t, q in schedule.items():
            logger.debug(
                "From: {}, To: {}, Quantity: {}", t.left.time(), t.right.time(), q
            )
        return schedule
