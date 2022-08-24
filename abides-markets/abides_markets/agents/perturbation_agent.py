from typing import Optional

import numpy as np

from abides_core import NanosecondTime
from abides_core.generators import InterArrivalTimeGenerator

from ..generators import OrderSizeGenerator
from .utils import (
    get_volume,
    ignore_buffers_decorator,
    ignore_mkt_data_buffer_decorator,
)
from .background_v2.core_background_agent import CoreBackgroundAgent


class PerturbationAgent(CoreBackgroundAgent):
    raw_state_pre_process = ignore_buffers_decorator
    raw_state_to_state_pre_process = ignore_mkt_data_buffer_decorator

    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        wakeup_interval_generator: InterArrivalTimeGenerator,
        order_size_generator: OrderSizeGenerator,
        direction: str,
        perturbation_type: str,
        perturbation_order: int,
        pov_size: float,
        subscribe_freq: Optional[int] = None,
        lookback_period: Optional[str] = None,  # for volume subscription
        subscribe: bool = True,
        subscribe_num_levels: Optional[int] = None,
        state_buffer_length: Optional[int] = None,
        market_data_buffer_length: Optional[int] = None,
        first_interval: Optional[NanosecondTime] = None,
        log_orders: bool = False,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
    ):
        super().__init__(
            id,
            symbol,
            starting_cash,
            subscribe_freq=subscribe_freq,
            lookback_period=lookback_period,  # for volume subscription
            subscribe=subscribe,
            subscribe_num_levels=subscribe_num_levels,
            wakeup_interval_generator=wakeup_interval_generator,
            order_size_generator=order_size_generator,
            state_buffer_length=state_buffer_length,
            market_data_buffer_length=market_data_buffer_length,
            first_interval=first_interval,
            log_orders=log_orders,
            name=name,
            type=type,
            random_state=random_state,
        )
        self.direction = direction
        self.perturbation_type = perturbation_type
        self.perturbation_order = perturbation_order
        self.pov_size = pov_size

    @raw_state_pre_process
    def act(self, raw_state):
        if self.current_time == self.mkt_open:
            return  # TODO: this need to be improved, all agent should subscribe at before the opening actually
        # 1) Compute Size
        if self.perturbation_type.lower() == "generated":
            size = self.order_size_generator.next()
        elif self.perturbation_type.lower() == "pov":
            book = (
                raw_state["parsed_mkt_data"]["bids"]
                if self.direction == "SELL"
                else raw_state["parsed_mkt_data"]["asks"]
            )
            book_size = get_volume(book)
            size = int(self.pov_size * book_size)
        else:
            raise ValueError(f"perturbation_type cannot be {self.perturbation_type}")
        # 2) Compute Order
        if self.perturbation_order.lower() == "aggressive":
            if size != 0:
                actions = [{"type": "MKT", "direction": self.direction, "size": size}]
            else:
                actions = []
        else:
            raise ValueError(f"perturbation_order cannot be {self.perturbation_order}")
        self.apply_actions(actions)
