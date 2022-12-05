from collections import deque
from copy import deepcopy
from typing import Optional

import pickle
import torch
import numpy as np
import pandas as pd

from abides_core.utils import fmt_ts
from abides_core import Message, NanosecondTime

import abides_markets.utils.itch_to_stream as mr
from abides_markets.visualization import OB_plot
from abides_markets.agents.base_worldagent import BaseWorldAgent
from abides_markets.messages.marketdata import (
    TransactedVolDataMsg,
)
from abides_markets.messages.orderbook import (
    OrderAcceptedMsg,
    OrderExecutedMsg,
    OrderCancelledMsg,
)

from abides_markets.messages.marketdata import (
    L3DataMsg,
    TransactedVolDataMsg,
)
from abides_markets.messages.query import (
    QueryTransactedVolResponseMsg,
    QueryMarketSnapshotsMsg,
    QueryMarketSnapshotsResponseMsg,
)
from abides_core.generators import GammaTimeGenerator

from scripts.ganworldagent import config

###### GAN IMPORTS AND PARAMETERS  #####
from abides_markets.agents.gan.v2_41 import gan_utils
from abides_markets.agents.gan.v2_41 import data_utils
from abides_markets.agents.gan.v2_41 import ganmodels

ganmodels.abides_test = True

# define here the model/root path and parameters
# the default features used for the model
MODEL_FEATURES = gan_utils.FeatureSet.NEW_SET

# default models/scaler path for each ticker
TICKERS_TO_EPOCH = {"GOOG": -1, "AINV" : -1}
MODEL_INFO = {
    "LOOKBACK_WINDOW": None,
    "MODEL_PATH": None,
    "SCALER_PATH": None,
    "ROOT_PATH": None,
}


def cancel_price_queue_position_gen(state, side, random_state, del_price):
    if len(state["bids"] if side == "BUY" else state["asks"]) == 0:
        return None, None
    sample = del_price
    distances = [
        abs(sample - x[0]) for x in (state["bids"] if side == "BUY" else state["asks"])
    ]
    price_level_index = np.argmin(distances)
    price_level = (state["bids"] if side == "BUY" else state["asks"])[
        price_level_index
    ][0]
    ##
    book_level = (state["bids"] if side == "BUY" else state["asks"])[price_level_index]
    cancel_index = random_state.randint(len(book_level[1]))
    return (price_level, cancel_index)


def get_interarrival_time(root_path):
    with open(root_path + "interarrival_times", "rb") as handle:
        interarrival_times_params = pickle.load(handle)
    interarrival_time_generator = GammaTimeGenerator(
        k=interarrival_times_params["k"],
        theta=interarrival_times_params["theta"] * 1e9,
        random_generator=None,
    )
    return interarrival_time_generator


class GANWorldAgent(BaseWorldAgent):
    def __init__(
        self,
        id: int,
        symbol: str,
        starting_cash: int,
        agent_start: NanosecondTime,
        feature_set: gan_utils.FeatureSet = MODEL_FEATURES,
        gan_model_epoch: int = TICKERS_TO_EPOCH[config.TICKER],
        name: Optional[str] = None,
        type: Optional[str] = None,
        lookback_periods=["256", "64", "00:05:00", "00:01:00", "00:00:10", "00:00:05"],
        init_action_list=[],
        use_get_wake_frequency=True,
        random_state: Optional[np.random.RandomState] = None,
    ) -> None:
        super().__init__(
            id=id,
            symbol=symbol,
            starting_cash=starting_cash,
            lookback_periods=lookback_periods,
            # agent_start, here we have to start from the beginning to have past/current orders in the orderbook
            agent_start=agent_start,
            trading_action_generator=None,
            wakeup_interval_generator=get_interarrival_time(
                    MODEL_INFO["ROOT_PATH"].format(
                    config.TICKER, MODEL_INFO["LOOKBACK_WINDOW"]
                )
            ),
            use_get_wake_frequency=use_get_wake_frequency,
            name=name,
            type=type,
            random_state=random_state,
        )
        # GAN state
        self.counter = 0
        # fix randomness of GAN model (this seems enough)
        torch.manual_seed(self.random_state.randint(2**32))
        # ganmodels.reproducibility(seed=self.random_state.randint(2**32))

        # the last lookback window state, to use in the generation process
        self.gan_model_epoch = gan_model_epoch
        self.setup_default_model_info()
        self.last_message_id = -1  # to init the first message
        self.lookback_periods = lookback_periods
        self.feature_set = feature_set

        # All the features that need in the simulation
        self.semantic_features = ["timestamp", "best_bid", "best_ask"] + [
            f
            for f in self.feature_set.all_features()
            if f not in ["SIZE100s", "SIZE_TYPE"]
        ]

        # STATE INFO
        # current / pending state with order and state features
        self.current_raw_state = (
            {}
        )  # k : None for k in self.feature_set.all_features()}
        # here we save OLD raw states.
        # notice that the current_raw_state enters
        # in the lookback raw state as soon as a new order arrives and change
        # the orderbook state
        self.lookback_raw_state = deque([], maxlen=self.lookback_window)
        self.historical_mid_price = deque(
            [],
            maxlen=max(
                [
                    int(f.replace("returns_", ""))
                    for f in self.feature_set.state_features()
                    if "returns_" in f
                ]
            ),
        )
        # load model and scalers
        self.load_gan_files()

        # Debug stuff
        self.plot_OB = False

    def setup_default_model_info(self):
        """get the model info and filename path"""
        self.lookback_window = MODEL_INFO["LOOKBACK_WINDOW"]
        self.model_filename = MODEL_INFO["MODEL_PATH"].format(
            config.TICKER, self.lookback_window, self.gan_model_epoch
        )
        self.scalers_filename = MODEL_INFO["SCALER_PATH"].format(
            config.TICKER, self.lookback_window
        )

    def load_gan_files(self):
        """load the scalers for the features and the torch model"""
        if torch.cuda.is_available():
            self.model = ganmodels.LOBGAN.load_from_checkpoint(
                self.model_filename, map_location=torch.device("cuda")
            )
        else:
            self.model = ganmodels.LOBGAN.load_from_checkpoint(
                self.model_filename, map_location=torch.device("cpu")
            )

        self.model.eval()

        with open(self.scalers_filename, "rb") as handle:
            self.scalers = pickle.load(handle)

    def scale_feature(self, feature_name, value, inverse_transform=False):
        """scale the feature, if a scalers if found"""
        if feature_name in self.scalers:
            in_value = np.asarray([value]).reshape(1, -1)
            if inverse_transform:
                return self.scalers[feature_name].inverse_transform(in_value)[0][0]
            else:
                return self.scalers[feature_name].transform(in_value)[0][0]
        return value

    def run_gan(self):
        """Execute the gan model and obtain the output data"""
        # from state
        lookback_df = pd.DataFrame(
            list(self.lookback_raw_state)
            + [[self.state[f] for f in self.semantic_features]],
            columns=self.semantic_features,
        )
        lookback_df = gan_utils.normalize_input_data(
            lookback_df, train=False, scalers=self.scalers, featureset=self.feature_set
        )
        lookback_df = lookback_df.fillna(0)
        lookback_df["TYPE"] = lookback_df["TYPE"].astype(int)

        # Be sure the lookback is discrete, and fill possibly missing snapshots
        sec_approx = gan_utils.TIME_SCALER
        lookback_df["discrete_time"] = (
            sec_approx * ((lookback_df["timestamp"] / 1e9) // sec_approx)
        ).astype(int)
        lookback_df = lookback_df.drop_duplicates(subset=["discrete_time"], keep="last")
        lookback_df = lookback_df.set_index("discrete_time")
        new_index = list(
            range(lookback_df.index[0], lookback_df.index[-1] + 1, sec_approx)
        )
        lookback_df = lookback_df.reindex(new_index).fillna(method="ffill")
        lookback_df = lookback_df[-self.lookback_window :][
            self.feature_set.all_features()
        ]

        # Run the model
        gan_input = torch.FloatTensor(lookback_df.values).unsqueeze(0)
        y_hat = self.model((gan_input, None, None, 1)).detach().numpy()[0][0]

        # compute the action from gan output
        y = self.unnormalized_order(y_hat)
        if y["action_type"] == "CANCEL_FULL_ORDER":
            return self.cancel_gan_full_order(y)
        elif y["action_type"] == "ADD_LIMIT_ORDER":
            return self.create_gan_limit_order(y)
        elif y["action_type"] == "MARKET_ORDER":
            return self.create_gan_market_order(y)
        else:
            raise ValueError("Not supporder action type: {}".format(y["action_type"]))

    def create_gan_market_order(self, gan_output):
        """Create the limit order dictionary for abides
        from the output of gan, already un- normalized"""
        # update action dict
        action_dict = {
            "qty": gan_output["qty"],
            "side": gan_output["side"],
            "action_type": gan_output["action_type"],
        }
        return action_dict

    def cancel_gan_full_order(self, gan_output):
        """Create the limit order dictionary for abides
        from the output of gan, already un- normalized"""
        # update action dict
        side = gan_output["side"]
        del_price = (
            self.state["best_bid" if side == "BUY" else "best_ask"]
            + (-1 if side == "BUY" else 1) * gan_output["del_depth"]
        )
        cancel_price, cancel_queue_position = cancel_price_queue_position_gen(
            self.state, side, random_state=self.random_state, del_price=del_price
        )
        action_dict = {
            "side": side,
            "action_type": gan_output["action_type"],
            "cancel_price": cancel_price,
            "cancel_queue_position": cancel_queue_position,
        }
        return action_dict

    def create_gan_limit_order(self, gan_output):
        """Create the limit order dictionary for abides
        from the output of gan, already un- normalized"""
        # update action dict
        action_dict = {
            "limit_price": gan_output["limit_price"],
            "qty": gan_output["qty"],
            "side": gan_output["side"],
            "action_type": gan_output["action_type"],
        }

        return action_dict

    def sanitize_action(self, output):
        """Validate the action and correct possible errors from the generation,
        for example quantity == 0 or negative price
        """
        # from depth to price
        # NOTE: cap the depth to the spread
        if output["action_type"] == "ADD_LIMIT_ORDER":
            # it can't be less than spread - 1
            output["depth"] = max(int(output["depth"]), -(self.state["spread"] - 1))

        if output["action_type"] == "CANCEL_FULL_ORDER":
            output["del_depth"] = max(output["del_depth"], 0)  # it can't be negative
            # NOTE: just skip or normalize?

        # how to correct quantiy == 0 ?  1) skip the action or 2) put quantity = 1?
        if (
            output["action_type"] in ["ADD_LIMIT_ORDER", "MARKET_ORDER"]
            and output["SIZE"] <= 0
        ):
            # NOTE: better to avoid them? we have very small orders that may corrupt orderbook structure, also for the CANCEL
            output["SIZE"] = 1

    def unnormalized_order(self, y_hat):
        """take as input the GAN output y_hat and return an un-normalized
        order limit / or market for now
        """
        # Here we assume a given order of the output
        output = {}

        # "depth", "del_depth", "SIZE", "SIZE100s", "SIZE_TYPE", "TYPE", "BUY_SELL_FLAG"
        for i in range(len(self.feature_set.order_features())):
            feature = self.feature_set.order_features()[i]
            output[feature] = self.scale_feature(
                feature, y_hat[i], inverse_transform=True
            )

        # Un-normalized SIZE
        output["SIZE"] = (
            output["SIZE"] if output["SIZE_TYPE"] > 0 else output["SIZE100s"] * 100
        )

        # semantic type conversion
        if output["TYPE"] <= -0.33:
            output["action_type"] = "CANCEL_FULL_ORDER"
        elif output["TYPE"] >= 0.33:
            output["action_type"] = "ADD_LIMIT_ORDER"
        else:
            output["action_type"] = "MARKET_ORDER"

        # side
        output["side"] = "BUY" if output["BUY_SELL_FLAG"] <= 0 else "SELL"

        # sanitize qty, depth for limit orders and del_depth for cancel full orders
        self.sanitize_action(output)

        # qty
        output["qty"] = int(output["SIZE"])
        # limit price from depth
        limit_price = self.state[
            "best_bid" if output["side"] == "BUY" else "best_ask"
        ] + (-1 if output["side"] == "BUY" else 1) * int(output["depth"])
        output["limit_price"] = max(0, limit_price)

        return output

    def handle_first_state_from_replay(self, msg: QueryMarketSnapshotsResponseMsg):
        """The method is used to handle the first message from the market replay and create the first state."""
        stream_db = mr.itch_to_stream(
            msg.L3_itch,
            cross_trades=None,
            date=pd.to_datetime(fmt_ts(self.agent_start)).strftime("%Y%m%d"),
        )
        history_data = {
            "stream": stream_db,
            "L1": msg.L1_snapshots,
            "L2": msg.L2_snapshots,
        }
        lookback_df = data_utils.limit_price_depth_and_imbalance(
            history_data,
            gan_utils.RAWDataLoader.DURATIONS_WINDOW_RETURN,
            gan_utils.RAWDataLoader.IMBALANCE_DEPTHS,
        )[0]

        # fill history queue with only limit and market orders
        lookback_df = lookback_df[lookback_df["TYPE"].isin(gan_utils.ACCEPTED_ORDERS)]

        lookback_df = lookback_df.rename(
            columns={"l1_best_bid": "best_bid", "l1_best_ask": "best_ask"}
        )
        # get last midprices
        self.historical_mid_price += lookback_df["midprice"].tolist()

        # approximate history in discrete time steps
        sec_approx = gan_utils.TIME_SCALER
        lookback_df["discrete_time"] = (
            sec_approx * ((lookback_df["timestamp"] / 1e9) // sec_approx)
        ).astype(int)
        lookback_df = lookback_df.drop_duplicates(subset=["discrete_time"], keep="last")
        lookback_df = lookback_df.sort_values(by="discrete_time")
        lookback_df = lookback_df.set_index("discrete_time")

        # current discrete time step
        self.current_discrete_time = lookback_df.index[-1]
        new_index = list(
            range(lookback_df.index[0], lookback_df.index[-1] + 1, sec_approx)
        )
        lookback_df = lookback_df.reindex(new_index).fillna(method="ffill")
        lookback_df["discrete_time"] = lookback_df.index

        # keep only lookback window now
        lookback_df = lookback_df[-self.lookback_window :]

        # save the raw values into the look back queue
        self.lookback_raw_state.extend(lookback_df[self.semantic_features].values)

        # fill current state with the info from the last lookback tick
        for f in self.semantic_features:
            self.state[f] = lookback_df.iloc[-1][f]

    def update_state_returns(self):
        """Update the returns in gan state"""
        self.state["midprice"] = (self.state["best_bid"] + self.state["best_ask"]) / 2
        self.state["returns_1"] = (
            self.state["midprice"] / self.historical_mid_price[-1] - 1
        )
        self.state["returns_50"] = (
            self.state["midprice"] / self.historical_mid_price[0] - 1
        )
        self.historical_mid_price.append(self.state["midprice"])

    def update_gan_state(self, currentTime: NanosecondTime, msg: Message):
        """upon receive of a trade, we update the GAN state.
        this method takes care also of the currentTime to save the state in discrete time steps.
        """
        if (
            isinstance(msg, OrderAcceptedMsg)
            or isinstance(msg, OrderExecutedMsg)
            or isinstance(msg, OrderCancelledMsg)
        ):
            ## update midprice
            self.update_state_returns()

            # Compute the current discrete time step and update the state in case we are in a new discrete time step
            sec_approx = gan_utils.TIME_SCALER
            discrete_cur_time = int(sec_approx * ((currentTime / 1e9) // sec_approx))

            if discrete_cur_time > self.current_discrete_time:
                new_state = [self.state[f] for f in self.semantic_features]
                self.current_discrete_time = discrete_cur_time
                self.lookback_raw_state.append(new_state)

            self.state["timestamp"] = currentTime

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
        # update gan state here during the simulation
        self.update_gan_state(currentTime, msg)

        # will prob need to see for transacted volume if we enrich the state
        super().receive_message(currentTime, sender_id, msg)

        if isinstance(msg, QueryMarketSnapshotsResponseMsg):
            # create first data structure from market replay / hist data
            self.handle_first_state_from_replay(msg)

        # debug purpose
        elif isinstance(msg, L3DataMsg) and self.plot_OB:
            OB_plot.OB_plot_snapshot(
                msg,
                self.symbol,
                currentTime,
                1,
                savepath="plots/orderbook_" + str(currentTime % (1e9)) + ".png",
                last_order=self.last_price_qnt_action,
            )

        # we recompute them here to have the correct names
        elif isinstance(msg, TransactedVolDataMsg):
            self.state["qty_exec_imbalance_last_" + msg.lookback] = (
                msg.bid_volume / (msg.bid_volume + msg.ask_volume)
                if (msg.bid_volume + msg.ask_volume) != 0
                else 0.5
            )

        elif isinstance(msg, QueryTransactedVolResponseMsg):
            self.state["qty_exec_imbalance_last_" + msg.lookback] = (
                msg.bid_volume / (msg.bid_volume + msg.ask_volume)
                if (msg.bid_volume + msg.ask_volume) != 0
                else 0.5
            )

    def save_debug_stats(self, folder: str = ""):
        """save some debug data for post-processing"""
        df = pd.DataFrame(
            np.asarray(self.lookback_raw_state), columns=self.feature_set.all_features()
        )
        df.to_csv(folder + "normalized_input_data.csv")

    def wakeup(self, currentTime: NanosecondTime) -> bool:
        """Agent interarrival wake up times are determined by wakeup_interval_generator"""
        if not self.has_subscribed:
            # this is the first time we execute the Agent, thus we ask for the snapshot of orderbook
            # to create history for the GAN agent
            self.send_message(
                self.exchange_id, QueryMarketSnapshotsMsg(self.symbol, nlevels=20)
            )

        super().wakeup(currentTime)

    def act(self):
        if len(self.init_action_list) > 0:
            self.apply_actions(self.init_action_list)
            self.init_action_list = []
        else:
            # get action from the CGAN model and apply it
            action = self.run_gan()
            self.apply_actions([action])
