from .. import utils as agent_utils
from .background_agent import BackgroundAgent


class PerturbationAgent(BackgroundAgent):
    raw_state_pre_process = agent_utils.ignore_buffers_decorator
    raw_state_to_state_pre_process = agent_utils.ignore_mkt_data_buffer_decorator

    def __init__(
        self,
        id,
        symbol,
        starting_cash,
        subscribe_freq=None,
        lookback_period=None,  # for volume subscription
        subscribe=True,
        subscribe_num_levels=None,
        wakeup_interval_generator=None,
        order_size_generator=None,
        state_buffer_length=None,
        market_data_buffer_length=None,
        first_interval=None,
        log_orders=False,
        name=None,
        type=None,
        random_state=None,
        direction=None,
        perturbation_type=None,
        pov_size=None,
        perturbation_order=None,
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
        self.random_state = random_state
        self.order_size_generator = order_size_generator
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
            book_size = agent_utils.get_volume(book)
            size = int(self.pov_size * book_size)
        else:
            raise ValueError
        # 2) Compute Order
        if self.perturbation_order.lower() == "aggressive":
            if size != 0:
                actions = [{"type": "MKT", "direction": self.direction, "size": size}]
            else:
                actions = []
        else:
            raise ValueError
        self.apply_actions(actions)
