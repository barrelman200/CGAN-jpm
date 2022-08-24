from typing import Optional

import numpy as np

from abides_core import NanosecondTime
from abides_core.utils import str_to_ns
from abides_core.generators import ConstantTimeGenerator, InterArrivalTimeGenerator
from abides_markets.agents.background_v2.core_background_agent import (
    CoreBackgroundAgent,
)


class BackgroundAgent(CoreBackgroundAgent):
    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        subscribe_freq: int = int(1e8),
        lookback_period: Optional[int] = None,  # for volume subscription
        subscribe: bool = True,
        subscribe_num_levels: Optional[int] = None,
        wakeup_interval_generator: InterArrivalTimeGenerator = ConstantTimeGenerator(
            step_duration=str_to_ns("1min")
        ),
        order_size_generator=None,  # TODO: not sure about this one
        state_buffer_length: int = 2,
        market_data_buffer_length: int = 5,
        first_interval: Optional[NanosecondTime] = None,
        log_orders: bool = False,
        name: Optional[str] = None,
        type: Optional[str] = None,
        random_state: Optional[np.random.RandomState] = None,
    ) -> None:
        super().__init__(
            id,
            symbol=symbol,
            starting_cash=starting_cash,
            log_orders=log_orders,
            name=name,
            type=type,
            random_state=random_state,
            subscribe_freq=subscribe_freq,
            lookback_period=lookback_period,
            subscribe=subscribe,
            subscribe_num_levels=subscribe_num_levels,
            wakeup_interval_generator=wakeup_interval_generator,
            order_size_generator=order_size_generator,
            state_buffer_length=state_buffer_length,
            market_data_buffer_length=market_data_buffer_length,
            first_interval=first_interval,
        )

    def act_on_wakeup(self) -> None:
        # wakeup logic
        wake_time = self.current_time + self.wakeup_interval_generator.next()
        self.set_wakeup(wake_time)
        self.update_raw_state()
        # raw_state = deepcopy(self.get_raw_state())
        self.act(self.raw_state)
        self.new_inter_wakeup_reset()
