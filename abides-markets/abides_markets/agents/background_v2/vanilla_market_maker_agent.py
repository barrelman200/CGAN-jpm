from .. import utils as agent_utils
from .market_maker_agent import MarketMakerAgent


class VanillaMarketMakerAgent(MarketMakerAgent):
    """
    Kearns Paper MM algorithm
    """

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
        order_depth_generator=None,
        opening_price=None,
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
        self.order_depth_generator = order_depth_generator
        self.opening_price = opening_price

    def market_maker_act(self, best_ask, best_bid):
        # 1) Draw order depth
        depth = self.order_depth_generator.next()

        # 2) Draw order size
        size = self.order_size_generator.next()

        # 3) actions
        actions = []
        # 3a cancel all previous non executed orders
        actions.append({"type": "CCL_ALL"})
        # 3b Add Ask side LOs
        for d in range(depth):
            action = {
                "type": "LMT",
                "direction": "SELL",
                "size": size,
                "limit_price": best_ask + d,
            }
            actions.append(action)
        # 3c Add BID side LOs
        for d in range(depth):
            action = {
                "type": "LMT",
                "direction": "BUY",
                "size": size,
                "limit_price": best_bid - d,
            }
            actions.append(action)

        return actions
