from collections import deque
from copy import deepcopy
from typing import Optional
import warnings

import pickle
import numpy as np
import pandas as pd

from abides_core.utils import fmt_ts, ns_date, str_to_ns, datetime_str_to_ns
from abides_core import Message, NanosecondTime
from abides_markets.agents.trading_agent import TradingAgent
from abides_markets.messages.marketdata import (
    MarketDataMsg,
    L2SubReqMsg,
    TransactedVolDataMsg,
)
from abides_markets.messages.marketdata import (
    L2DataMsg,
    L2SubReqMsg,
    L3DataMsg,
    L3SubReqMsg,
    TransactedVolSubReqMsg,
    TransactedVolDataMsg,
)
from abides_markets.messages.query import (
    QueryL3ResponseMsg,
    QueryL2ResponseMsg,
    QueryTransactedVolResponseMsg,
)
from abides_markets.orders import Side, MarketOrder, LimitOrder


def process_raw_state(raw_state):
    processed = raw_state.copy()
    processed["best_bid"] = (
        raw_state["bids"][0][0] if len(raw_state["bids"]) > 0 else np.nan
    )
    processed["best_ask"] = (
        raw_state["asks"][0][0] if len(raw_state["asks"]) > 0 else np.nan
    )
    processed["spread"] = processed["best_ask"] - processed["best_bid"]
    processed["bids_range"] = (
        processed["best_bid"] - raw_state["bids"][-1][0]
        if len(raw_state["bids"]) > 0
        else np.nan
    )
    processed["asks_range"] = (
        raw_state["asks"][-1][0] - processed["best_ask"]
        if len(raw_state["asks"]) > 0
        else np.nan
    )
    return processed

def compute_vols_from_L2msg(L2msg, depth):
    total_bids = np.sum([x[1] for x in L2msg.bids[:depth]])
    total_asks = np.sum([x[1] for x in L2msg.asks[:depth]])
    return (total_bids + total_asks)


def compute_imbalance_from_L2msg(L2msg, depth):
    total_bids = np.sum([x[1] for x in L2msg.bids[:depth]])
    total_asks = np.sum([x[1] for x in L2msg.asks[:depth]])
    return total_bids / (total_bids + total_asks)


class BaseWorldAgent(TradingAgent):
    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        agent_start: NanosecondTime,
        subscribe_freq: Optional[int] = 0,
        lookback_periods: list[str] = ["5min"], #, "10sec", "5sec"],  # for volume subscription
        subscribe_num_levels: Optional[int] = None,
        trading_action_generator = None,
        wakeup_interval_generator=None,
        order_size_generator=None,
        first_interval=None,
        log_orders: bool = False,
        name: Optional[str] = None,
        type: Optional[str] = None,
        init_action_list=[],
        use_get_wake_frequency=True,
        random_state: Optional[np.random.RandomState] = None,
        imbalance_depths : list[int] = [1, 5],  # 10                                                                                                  
        vols_depths : list[int] = [1, 5],                                                                                           
    ) -> None:
        super().__init__(
            id,
            starting_cash=starting_cash,
            log_orders=log_orders,
            name=name,
            type=type,
            use_get_wake_frequency=use_get_wake_frequency,
            random_state=random_state,
        )
        self.symbol = symbol
        ##
        self.subscribe_freq = subscribe_freq  
        self.subscribe_num_levels = subscribe_num_levels
        self.lookback_periods = lookback_periods
        self.agent_start = agent_start
        self.use_get_wake_frequency = use_get_wake_frequency
        ##
        self.first_interval = first_interval
        self.wakeup_interval_generator = wakeup_interval_generator
        self.trading_action_generator = trading_action_generator
        self.init_action_list = init_action_list
        self.wakeup_interval_generator.random_generator = self.random_state

        # feature variables 
        self.imbalance_depths = imbalance_depths
        self.vols_depths = vols_depths 
    
        # internal variables
        self.has_subscribed = False
        self.last_L3 = {"bids": [], "asks": []}
        self.state = {}
        self.last_non_null_spread = 10
        self.last_non_null_bid = 10000
        self.last_non_null_ask = 10000

    def kernelStarting(self, startTime: NanosecondTime) -> None:
        super().kernelStarting(startTime)

    def wakeup(self, currentTime: NanosecondTime) -> bool:
        """Agent interarrival wake up times are determined by wakeup_interval_generator"""
        super().wakeup(currentTime)
        if not self.has_subscribed:
            super().request_data_subscription(
                L2SubReqMsg(
                    symbol=self.symbol,
                    freq=self.subscribe_freq,
                    depth=self.subscribe_num_levels,
                )
            )
            super().request_data_subscription(
                L3SubReqMsg(
                    symbol=self.symbol,
                    freq=self.subscribe_freq,
                    depth=self.subscribe_num_levels,
                )
            )
            for lookback_period in self.lookback_periods:
                super().request_data_subscription(
                    TransactedVolSubReqMsg(
                        symbol=self.symbol,
                        freq=0,
                        lookback=lookback_period,
                    )
                )
            self.has_subscribed = True
            if self.use_get_wake_frequency == False:
                wake_time = self.current_time + int(
                    self.wakeup_interval_generator.next()
                )
                self.set_wakeup(wake_time)
                self.get_L3(symbol=self.symbol, depth=100)
                self.get_L2(symbol=self.symbol, depth=100)
                for lookback_period in self.lookback_periods:
                    self.get_transacted_volume(symbol=self.symbol, lookback_period=lookback_period)
        # compute the following wake up
        if (
            (self.mkt_open != None)
            and (currentTime >= self.mkt_open)
            and (currentTime > self.agent_start)
        ):  
            # wakeup logic
            wake_time = self.current_time + int(self.wakeup_interval_generator.next())
            self.set_wakeup(wake_time)
            self.act()

    def receive_message(
        self, currentTime: NanosecondTime, sender_id: int, msg: Message
    ) -> None:
        """Processes message from exchange. Main function is to update orders in orderbook relative to mid-price.
        :param simulation current time
        :param message received by self from ExchangeAgent
        :type currentTime: pd.Timestamp
        :type msg: str
        :return:
        """
        super().receive_message(currentTime, sender_id, msg)
        if isinstance(msg, L2DataMsg):
            for depth in self.imbalance_depths:
                self.state[f"imbalance_{depth}"] = compute_imbalance_from_L2msg(msg, depth=depth)
            for depth in self.vols_depths:
                self.state[f"vols_{depth}"] = compute_vols_from_L2msg(msg, depth=depth)
        elif isinstance(msg, L3DataMsg):
            self.last_L3 = {"bids": msg.bids, "asks": msg.asks}
            self.state.update(process_raw_state(self.last_L3))
            if np.isnan(self.state["spread"]):
                self.state["spread"] = self.last_non_null_spread
            else:
                self.last_non_null_spread = self.state["spread"]
            if np.isnan(self.state["best_bid"]):
                self.state["best_bid"] = self.last_non_null_bid
            else:
                self.last_non_null_bid = self.state["best_bid"]
            if np.isnan(self.state["best_ask"]):
                self.state["best_ask"] = self.last_non_null_ask
            else:
                self.last_non_null_ask = self.state["best_ask"]
        elif isinstance(msg, QueryL3ResponseMsg):
            self.last_L3 = {"bids": msg.bids, "asks": msg.asks}
            self.state.update(process_raw_state(self.last_L3))
        elif isinstance(msg, QueryL2ResponseMsg):
            for depth in self.imbalance_depths:
                self.state[f"imbalance_{depth}"] = compute_imbalance_from_L2msg(msg, depth=depth)
            for depth in self.vols_depths:
                self.state[f"vols_{depth}"] = compute_vols_from_L2msg(msg, depth=depth)
        elif isinstance(msg, TransactedVolDataMsg):
            self.state["exec_imbalance_" + msg.lookback] = (
                msg.bid_volume / (msg.bid_volume + msg.ask_volume)
                if (msg.bid_volume + msg.ask_volume) != 0
                else 0.5
            )
        elif isinstance(msg, QueryTransactedVolResponseMsg):
            self.state["exec_imbalance_" + msg.lookback] = (
                msg.bid_volume / (msg.bid_volume + msg.ask_volume)
                if (msg.bid_volume + msg.ask_volume) != 0
                else 0.5
            )

    def get_wake_frequency(self):
        # first wakeup interval from open

        return (
            int(pd.to_timedelta(self.first_interval).to_timedelta64())
            if self.first_interval != None
            else self.wakeup_interval_generator.next()
        )

    def safe_retrieve_from_ids_organized(self, price, queue_position):
        price_level = self.order_ids_organized.get(price)
        if price_level == None:
            return None
        else:
            if len(price_level) > queue_position:
                return price_level[queue_position]
            else:
                return None

    def apply_actions(self, actions):
        for action in actions:
            side = action["side"]
            side = Side.BID if action["side"] == "BUY" else Side.ASK
            if action["action_type"] == "MARKET_ORDER":
                self.place_market_order(self.symbol, action["qty"], side)
            elif action["action_type"] == "ADD_LIMIT_ORDER":
                self.place_limit_order(
                    self.symbol, action["qty"], side, action["limit_price"]
                )
            elif action["action_type"] == "CANCEL_FULL_ORDER":
                if action["cancel_price"] == None:
                    return
                order_id = self.safe_retrieve_from_ids_organized(
                    action["cancel_price"], action["cancel_queue_position"]
                )
                if order_id == None:
                    return
                order = self.orders.get(order_id)
                self.cancel_order(order)
            elif action["action_type"] == "REPLACE_LIMIT_ORDER":
                if action["cancel_price"] == None:
                    return
                order_id = self.safe_retrieve_from_ids_organized(
                    action["cancel_price"], action["cancel_queue_position"]
                )
                if order_id == None:
                    return
                try:
                    existing_order = self.orders[order_id]
                except:
                    raise ValueError(
                        f"trying to replace order not in order list order_id: {order_id}"
                    )
                new_order = LimitOrder(
                    agent_id=self.id,
                    time_placed=self.current_time,
                    side=side,
                    symbol=self.symbol,
                    quantity=action["qty"],
                    limit_price=action["limit_price"],
                )
                self.replace_order(existing_order, new_order)
            else:
                raise ValueError(f"Action Type {action['type']} is not supported")

    def act(self):
        if len(self.init_action_list) > 0:
            self.apply_actions(self.init_action_list)
            self.init_action_list = []
        else:
            action = self.trading_action_generator(self.state, self.random_state)
            self.apply_actions([action])
