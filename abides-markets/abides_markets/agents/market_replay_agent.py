import logging
from typing import Any, Dict, List, Optional

import numpy as np

from abides_core import NanosecondTime
from abides_core.utils import fmt_ts, ns_date, str_to_ns

from ..orders import Order, LimitOrder
from .trading_agent import TradingAgent


logger = logging.getLogger(__name__)


class MarketReplayAgent(TradingAgent):
    """
    Agent that plays a stream of trading action messages

    Attributes:
        id: Must be a unique number (usually autoincremented).
        stream: A stream of messages to be played by the agent. Must be a list of list
            of dictionnaries. Messages are represented as dictionnaries. Messages with
            same time are in same sub list.
        end_time: can specifiy an end time for the replay. By default it will replay
            until there is no more messages.
        name: For human consumption, should be unique (often type + number).
        type: For machine aggregation of results, should be same for all agents
            following the same strategy (incl. parameter settings).
        random_state: an np.random.RandomState object, already seeded. Every agent is
            given a random state to use for any stochastic needs.
    """

    def __init__(
        self,
        id: int,
        stream,  # TODO: what is type? doc string says list of list of lists, market replay config says pd.Dataframe
        end_time: int = np.inf,
        name: Optional[str] = None,
        type: Optional[str] = None,
        symbol: str = "ABM",
        starting_cash: int = 0,
        log_orders: bool = False,
        random_state: Optional[np.random.RandomState] = None,
    ) -> None:
        super().__init__(
            id,
            name,
            type,
            starting_cash=starting_cash,
            log_orders=log_orders,
            random_state=random_state,
        )
        self.stream = stream
        self.end_time = end_time
        self.symbol: str = symbol
        self.log_orders: bool = log_orders
        self.executed_trades: Dict = dict()
        self.state: str = "AWAITING_WAKEUP"
        self.first_action_time = self.stream[0][0]["timestamp"]

    def wakeup(self, current_time: NanosecondTime) -> None:
        super().wakeup(current_time)
        if not self.mkt_open or not self.mkt_close:
            return
        elif current_time < self.first_action_time:
            return
        else:
            self.placeOrder(current_time, self.stream[0])

            self.stream.pop(0)

            if (len(self.stream) != 0) and (
                self.stream[0][0]["timestamp"] <= self.end_time
            ):
                self.set_wakeup(self.stream[0][0]["timestamp"])

    def placeOrder(self, current_time: NanosecondTime, orders: List[Dict[str, Any]]):
        for order in orders:
            order_id = order["ORDER_ID"]
            if order["TYPE"] == "ADD_LIMIT_ORDER":
                is_ptc = order.get("is_ptc", None) == True
                self.place_limit_order(
                    self.symbol,
                    order["SIZE"],
                    order["BUY_SELL_FLAG"],
                    order["PRICE"],
                    order_id=order_id,
                    insert_by_id=order.get("force_increasing_id", None),
                    is_hidden=order.get("is_hidden", None),
                    is_price_to_comply=is_ptc,
                    is_post_only=order.get("is_post_only", None) == True,
                    tag=order.get("tag", None),
                )
            elif order["TYPE"] == "CANCEL_FULL_ORDER":
                existing_order = self.orders.get(order_id)
                tag = "auctionFill" if order["is_auction_exec"] == True else None
                metadata = (
                    {"quantity": order["SIZE"], "price": order["PRICE"]}
                    if order["is_auction_exec"] == True
                    else None
                )
                self.cancel_order(existing_order, tag, metadata)
            elif order["TYPE"] == "CANCEL_PARTIAL_ORDER":
                existing_order = self.orders.get(order_id)
                tag = "auctionFill" if order["is_auction_exec"] == True else None
                metadata = (
                    {"quantity": order["SIZE"], "price": order["PRICE"]}
                    if order["is_auction_exec"] == True
                    else None
                )
                if existing_order != None:
                    if existing_order.quantity - order["SIZE"] > 0:
                        self.partial_cancel_order(
                            existing_order, order["SIZE"], tag, metadata
                        )
                    else:
                        self.cancel_order(existing_order, tag, metadata)
                else:
                    pass  # order already gone, nothing to do on cancel
            elif order["TYPE"] == "REPLACE_LIMIT_ORDER":
                existing_order = self.orders.get(order_id)
                is_ptc = order.get("is_ptc", None) == True
                new_order = LimitOrder(
                    agent_id=self.id,
                    time_placed=current_time,
                    symbol=self.symbol,
                    quantity=order["SIZE"],
                    side=order["BUY_SELL_FLAG"],
                    limit_price=order["PRICE"],
                    is_hidden=order.get("is_hidden", None),
                    is_price_to_comply=is_ptc,
                    insert_by_id=order.get("force_increasing_id", None),
                    is_post_only=order.get("is_post_only", None) == True,
                    order_id=order["NEW_ORDER_ID"],
                    tag=order.get("tag", None),
                )
                if existing_order == None:
                    print("None existing order", order_id)
                self.replace_order(existing_order, new_order)

            elif order["TYPE"] == "MARKET_ORDER":
                self.place_market_order(
                    self.symbol, order["SIZE"], order["BUY_SELL_FLAG"]
                )
            else:
                raise ValueError(order["TYPE"] + " not handled by MR agent")

    def get_wake_frequency(self) -> NanosecondTime:
        logger.debug(
            f"Market Replay Agent first wake up: {self.stream[0][0]['timestamp']}"
        )
        return self.first_action_time - self.mkt_open
