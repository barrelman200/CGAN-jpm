from .. import utils as agent_utils
from .background_agent import BackgroundAgent


class PassiveValueAgent(BackgroundAgent):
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
        oracle=None,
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
        self.oracle = oracle

    # TODO: once the subscription is set, add cancelation of resting orders
    @raw_state_pre_process
    def act(self, raw_state):
        # 1) get the current midprice
        bids = raw_state["parsed_mkt_data"]["bids"]
        asks = raw_state["parsed_mkt_data"]["asks"]
        last_transaction = raw_state["parsed_mkt_data"]["last_transaction"]
        mid_price = agent_utils.get_mid_price(bids, asks, last_transaction)

        # 2) Get the oracle observation
        observation = self.oracle.get_observation(self.symbol, self.current_time)

        # 3) Sample the size
        size = self.order_size_generator.next()

        # 4) Sample the Depth
        depth = self.order_depth_generator.next()

        # 5) Compute the direction
        if mid_price > observation:  # Price goes down
            direction = "SELL"
        elif mid_price < observation:  # Price goes up
            direction = "BUY"
        else:
            return  # direction = 'NO_ACTION'

        eps = -1 if direction == "BUY" else 1

        # 6) Conpute the current Value of the reference level (far touch)
        if (
            len(raw_state["parsed_mkt_data"]) == 0
        ):  # nothing has happened yet on the market
            level = self.opening_price
        else:
            bids = raw_state["parsed_mkt_data"]["bids"]
            asks = raw_state["parsed_mkt_data"]["asks"]
            last_transaction = (
                self.opening_price
                if raw_state["parsed_mkt_data"]["last_transaction"] == None
                else raw_state["parsed_mkt_data"]["last_transaction"]
            )
            mid_price = agent_utils.get_mid_price(bids, asks, last_transaction)
            book = (
                raw_state["parsed_mkt_data"]["bids"]
                if direction == "SELL"
                else raw_state["parsed_mkt_data"]["asks"]
            )
            # start the depth at the far touch
            # agent_utils.get_best_val(book, mid_price)
            level = int(observation)

        limit_price = level + eps * depth
        actions = [
            {
                "type": "LMT",
                "direction": direction,
                "size": size,
                "limit_price": limit_price,
            }
        ]

        self.apply_actions(actions)
