from .. import utils as agent_utils
from .background_agent import BackgroundAgent


class MarketMakerAgent(BackgroundAgent):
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
        self.opening_price = opening_price

    @raw_state_pre_process
    def act(self, raw_state):
        if (
            len(raw_state["parsed_mkt_data"]) == 0
        ):  # nothing has happened yet on the market
            mid_price = best_ask = best_bid = self.opening_price
        else:
            bids = raw_state["parsed_mkt_data"]["bids"]
            asks = raw_state["parsed_mkt_data"]["asks"]
            last_transaction = (
                self.opening_price
                if raw_state["parsed_mkt_data"]["last_transaction"] == None
                else raw_state["parsed_mkt_data"]["last_transaction"]
            )
            mid_price = agent_utils.get_mid_price(bids, asks, last_transaction)
            bids = raw_state["parsed_mkt_data"]["bids"]
            asks = raw_state["parsed_mkt_data"]["asks"]
            best_bid = bids[0][0] if len(bids) > 0 else mid_price
            best_ask = asks[0][0] if len(asks) > 0 else mid_price

        actions = self.market_maker_act(best_ask, best_bid)

        self.apply_actions(actions)

    def market_maker_act(self, best_ask, best_bid):
        # other arguments to be added if needed (ex: executed volume etc, asks, bids, mid_price)
        raise NotImplementedError
