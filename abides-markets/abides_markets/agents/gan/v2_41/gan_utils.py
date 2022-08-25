import os
import pickle
import torch

import pandas as pd
import numpy as np

from torch.utils.data import Dataset
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler

from abides_markets.agents.gan.v2_41 import data_utils
from abides_markets.agents.gan import gan_orderbook_batch

from typing import List
from abides_markets.orders import Side
from abides_core.utils import fmt_ts
from enum import Enum


# some threshold to filter-out data from normalization, to avoid outliers from the training!
DATA_TRAINING_FILTERS = {
    # here we have a minimum because we do not want too negative depth at the beginning of the market when spread is huge
    "depth": (0.001, 0.95),
    "spread": (0, 0.95),
    "del_depth": (0, 0.95),
    "SIZE": (0, 0.95),
}

TIME_SCALER = 5  # seconds
RETURNS_SCALER = 20
ACCEPTED_ORDERS = ["ADD_LIMIT_ORDER", "MARKET_ORDER", "CANCEL_FULL_ORDER"]
FEATURE_TO_SCALE = [
    "depth",
    "spread",
    "SIZE",
    "SIZE100s",
    "del_depth",
    "vols_1",
    "vols_5",
]

# just an utility function to convert a string to an enum value, used in parser
def featureset_enum(featureset_name: str):
    return FeatureSet[featureset_name]


class FeatureSet(Enum):
    """A Enum to describe the features to try and use.
    the feature names here should be inside the raw data df, or created inside raw data loader.

    Args:
        Enum (tuple[list]): the tuple value is a 2-tuple : (the order features (to generate) , the state features)
    """

    NEW_SET = (
        [
            "depth",
            "del_depth",
            "SIZE",
            "SIZE100s",
            "SIZE_TYPE",
            "TYPE",
            "BUY_SELL_FLAG",
        ],
        [
            "imbalance_1",
            "imbalance_5",
            "qty_exec_imbalance_last_00:01:00",
            "qty_exec_imbalance_last_00:05:00",
            "vols_1",
            "vols_5",
            "spread",
            "returns_1",
            "returns_50",
            "midprice",
        ],
    )

    def all_features(self):
        """return all the features into a unique list,
        as an ordered list of features (order, state)"""
        return self.order_features() + self.state_features()

    def order_features(self):
        """return a list of order features"""
        return list(self.value[0])

    def state_features(self):
        """return a list of state features"""
        return list(self.value[1])


def normalize_input_data(
    df: pd.DataFrame, train: bool, scalers: dict, featureset: FeatureSet
):
    """Normalize data ready to be feed inside the GAN network

    if train is True, the scalers are fitted to the data.

    Return the df with normalized values, and the dictionary of scalers
    """
    # get all the features
    all_features = featureset.all_features()

    # restrict data
    df = df[df["TYPE"].isin(ACCEPTED_ORDERS)].reset_index(drop=True)
    df["time"] = df.timestamp.apply(fmt_ts)

    # compute midprice
    if "best_bid" in df.columns and "l1_best_bid" not in df.columns:
        df["midprice"] = (df["best_ask"] + df["best_bid"]) / 2
    else:
        df["midprice"] = (df["l1_best_ask"] + df["l1_best_bid"]) / 2

    # compute returns
    for return_horizon in [1, 50]:
        df[f"returns_{return_horizon}"] = (
            df["midprice"].pct_change(periods=return_horizon).fillna(0) * RETURNS_SCALER
        )

    # Handle SIZE
    df["SIZE_TYPE"] = np.where(df["SIZE"] % 100 == 0, -1, 1)
    df["SIZE100s"] = np.where(df["SIZE"] % 100 == 0, df["SIZE"] / 100, np.nan)
    df["SIZE100s"] = df["SIZE100s"].fillna(method="ffill").fillna(method="bfill")
    df["SIZE"] = np.where(df["SIZE"] % 100 != 0, df["SIZE"], np.nan)
    df["SIZE"] = df["SIZE"].fillna(method="ffill").fillna(method="bfill")
    df["ori_SIZE"] = df["SIZE"]

    # FILL features fot the missing data
    # fill the depth for market orders. NOTE: it is not a feature, but we cant' keep this empty for the training.
    if "depth" in all_features:
        min_depth = df["depth"].dropna().min()
        df.loc[df["TYPE"] == "MARKET_ORDER", "depth"] = -df.loc[
            df["TYPE"] == "MARKET_ORDER", "spread"
        ].clip(lower=min_depth)

    # fill del_depth for MARKET and LIMIT
    df["del_depth"] = df["del_depth"].fillna(method="ffill").fillna(method="bfill")
    # fill depth for CANCEL FULL ORDER
    df["depth"] = df["depth"].fillna(method="ffill").fillna(method="bfill")

    # Categorical features to numbers
    # categorical feature to identify market vs limit orders
    df.loc[df["TYPE"] == "ADD_LIMIT_ORDER", "TYPE"] = 1
    df.loc[df["TYPE"] == "MARKET_ORDER", "TYPE"] = 0
    df.loc[df["TYPE"] == "CANCEL_FULL_ORDER", "TYPE"] = -1
    df["TYPE"] = df["TYPE"].astype(int)
    # side feature
    df["BUY_SELL_FLAG"] = np.where(df["BUY_SELL_FLAG"] == Side.ASK, 1, -1)

    # -------------- NORMALIZE --------------
    # rescale `depth` we use a min max 1-, 1 as we want to predict it and we are going to use a tanh
    for col in FEATURE_TO_SCALE:
        if col in all_features:
            if train:
                df[col] = scalers[col].fit_transform(df[col].values.reshape(-1, 1))
            else:
                df[col] = scalers[col].transform(df[col].values.reshape(-1, 1))

    # handle nan
    for col in all_features:
        if "qty_exec_imbalance" in col:
            df[col] = df[col].fillna(0.5)

    if train:
        df = df.dropna(subset=all_features).reset_index(drop=True)

    return df


# RAW data loader, which load and pre-process the data


class RAWDataLoader:

    # some costant to compute state features
    IMBALANCE_DEPTHS = [20, 10, 5, 2, 1]
    DURATIONS_WINDOW_RETURN = [
        "00:05:00",
        "00:00:01",
        "00:00:05",
        "00:00:10",
        "00:01:00",
        "00:05:00",
        "00:15:00",
    ]

    def __init__(
        self,
        in_datadir: str,
        out_datadir: str,
        ticker: str,
        dates: List[str] = None,
        debug: bool = True,
        low_memory: bool = False,
        featureset: FeatureSet = FeatureSet.NEW_SET,
        cache: bool = False,
        seed: int = 1,
        gpus: int = None,
    ):
        """

        Args:
            in_datadir (str): dir from which we load the input data (pickle files)
            out_datadir (str): the dir in which we store dataset, models, scalers, and so on...
            ticker (str): the ticker to analyse
            dates (list[str], optional): a list of dates to analyse, as strign. Defaults to None.
            debug (bool, optional): enable debug, mostly prints and reports. Defaults to True.
            low_memory (bool, optional): remove unused columns and data
            featureset (FeatureSet) : define the set of features to use, and relative needed columns
            cache (bool) : whether cache the old dataset and reuse it. Note that any dataset is cached always with same name in the out_datadir!
            seed (int) :  the seed used in case of some random operations (e.g. subsampling)
        """
        self.seed = seed
        self.debug = debug
        self.cache = cache
        self.in_datadir = in_datadir
        self.out_datadir = out_datadir
        self.ticker = ticker
        self.dates = dates
        self.debug = debug
        self.gpus = gpus
        # when possible free memory and remove un-used data
        self.low_memory = low_memory
        self.featureset = featureset
        self.df = None
        self.scalers = {
            f: MinMaxScaler(feature_range=(-1, 1)) for f in FEATURE_TO_SCALE
        }

        # restrict trading hours, to avoid mess-up with market open and close timess
        self.restrict_start_hour = "10:00:00"  # start of training data
        self.restrict_end_hour = "15:15:00"  # end of training data
        # start of lookback window, should be always before restrict_start_hour
        self.restrict_load_hour = "09:30:00"

        self.version_id = 2.41  # change so that the cached files will not be used

    def __hash__(self):
        hash_str = str(
            (
                self.in_datadir,
                self.out_datadir,
                self.ticker,
                self.dates,
                self.restrict_start_hour,
                self.version_id,
                self.restrict_end_hour,
                self.low_memory,
            )
        )
        if (
            self.low_memory
        ):  # in this case we add a list of feature, as the dataset it truncated!
            hash_str += str(self.featureset.value)
        return hash(hash_str)

    def hash_filename_prefix(self, suffix):
        """return a prefix path using the hash, to save and load future scalers, models, etc.."""
        return self.out_datadir + f"data_{suffix}.pickle"

    def print_instance_attributes(self):
        for attribute, value in self.__dict__.items():
            print(attribute, "=", value)

    def __filter_input_data(self, df, filters=DATA_TRAINING_FILTERS):
        # NOTE: (for now) discard to far away data (more or less 95% of data)
        for k, v in filters.items():
            if k in df.columns:
                first, last = df[k].dropna().quantile([v[0], v[1]])
                df = df[
                    ((df[k] >= first) & (df[k] <= last)) | (df[k].isna())
                ]  # we keep nan for market orders
                # We keep around 95% of data ~ 2std

        return df

    def __normalize_data(self, df):
        """Normalize data ready to be feed inside the GAN network"""
        # Create scalers
        scaler_file = self.hash_filename_prefix("_scalers")

        # filter data
        df = self.__filter_input_data(df)

        # normalize data
        df = normalize_input_data(
            df, train=True, scalers=self.scalers, featureset=self.featureset
        )

        # final filter data
        if self.dates is not None:
            df = df[df["date"].isin(self.dates)]

        # scalers to torch or cuda
        self.__check_data_scalers_to_torch(scaler_file)

        if self.low_memory:
            df = df[self.all_features]

        return df

    def __check_data_scalers_to_torch(self, scaler_file):
        # add attributes for scalers
        if self.gpus is None or self.gpus < 1:
            self.torch_scalers = {
                k: (
                    torch.Tensor(self.scalers[k].min_),
                    torch.Tensor(self.scalers[k].scale_),
                )
                for k in self.scalers.keys()
            }
        else:
            self.torch_scalers = {
                k: (
                    torch.Tensor(self.scalers[k].min_).cuda(),
                    torch.Tensor(self.scalers[k].scale_).cuda(),
                )
                for k in self.scalers.keys()
            }

        # save self.scalers
        with open(scaler_file, "wb") as handle:
            pickle.dump(self.scalers, handle)

    def load(self, raw_data=False):
        """cache is used for debug purpose,
        we disable it when we test the script and we make changes
        """
        if self.df is None:

            df = self.__load_and_preprocess()
            if raw_data:
                return df

            self.df = self.__normalize_data(df)
            return self.df
        else:
            return self.df

    def __load_and_preprocess(self):
        """
        Load the data and pre-process them to be ready for the training phase
        """
        # load data
        in_data = self.__loading()
        # add imbalance/price/features
        df = self.__add_features(in_data)

        if self.low_memory:
            del in_data

        if self.debug:
            df["h_date"] = df["timestamp"].apply(lambda x: fmt_ts(x))
        return df

    def debug_print(self, *args):
        if self.debug:
            print(args)

    def __loading(self) -> dict:
        loading_dates = [
            x
            for x in os.listdir(self.in_datadir)
            if os.path.exists(self.in_datadir + f"{x}/{self.ticker}.pickle")
            # and x in ["20210119"] #, "20210105", "20210108"]
        ]
        self.debug_print("Loading dates: ", loading_dates)

        data_dict = {}
        for d in loading_dates:
            with open(self.in_datadir + f"{d}/{self.ticker}.pickle", "rb") as handle:
                result_dict = pickle.load(handle)
                data_dict[d] = data_utils.restrict_data_mkt_hours(
                    result_dict["data"], self.restrict_load_hour, self.restrict_end_hour
                )

        return data_dict

    def __add_features(self, data_dict) -> pd.DataFrame:
        """Add features to be ready for the training, we add :
        - vol imbalance_depth
        - exec imbalance_lookback_window
        - price to depth
        - spread
        """
        # add imbalance features and price depth
        df_dicts = {}
        self.orderbook_dict = {}
        for d in tqdm(data_dict.keys(), desc="Build-Features", disable=not self.debug):
            stream, data = data_utils.limit_price_depth_and_imbalance(
                data_dict[d],
                RAWDataLoader.DURATIONS_WINDOW_RETURN,
                RAWDataLoader.IMBALANCE_DEPTHS,
            )
            # convert orderbook to our pytorch orderbook format
            self.orderbook_dict[
                d
            ] = gan_orderbook_batch.TorchOrderbook.orderbooks_from_data(data, depth=50)
            df_dicts[d] = stream

        # put into a unique df
        fea_df = data_utils.concatenate_dict_df(df_dicts, "date")

        return fea_df


# Torch data loader
class GANDataLoader(Dataset):

    NUMBER_OF_GENERATED_STEPS = 100  # the max future action we predict/generate

    def __init__(
        self,
        rawdataloader: RAWDataLoader,
        lookback_window: int,
        portion_of_data: tuple = None,
    ):
        """The torch dataset which loads the raw data from the input rawdataloader,
        eventually split the according the portion_of_data and put in tensors

        Args:
            rawdataloader (RAWDataLoader): the input raw data object
            lookback_window (int): the lookback window to use in the training as state!
            portion_of_data (tuple, optional): (first_percentage, second_percentage) of dataset to load/use. Needed in case of splitting data (train / val). Defaults to None.
            max_steps (int) : the maximum steps in the future to predict
        """
        self.rawdataloader = rawdataloader
        self.lookback_window = lookback_window
        self.portion_of_data = portion_of_data
        self.number_of_actions = GANDataLoader.NUMBER_OF_GENERATED_STEPS

        self.order_features = self.rawdataloader.featureset.order_features()
        self.state_features = self.rawdataloader.featureset.state_features()
        self.all_features = self.rawdataloader.featureset.all_features()
        self.__prepare_data()

    def test(self):
        """a simple test function that load data and print first istance"""
        self.__prepare_data()
        print("First X:", self[0][0])
        print("First Y:", self[0][1])

    def __compute_discrete_history(self, df):
        df["discrete_time"] = (
            TIME_SCALER * ((df["timestamp"] / 1e9) // TIME_SCALER)
        ).astype(int)
        tmp_df = df.drop_duplicates(subset=["discrete_time"], keep="last")
        tmp_df = tmp_df.sort_values(by="discrete_time")
        tmp_df = tmp_df.set_index("discrete_time")
        new_index = list(range(tmp_df.index[0], tmp_df.index[-1] + 1, TIME_SCALER))
        tmp_df = tmp_df.reindex(new_index).fillna(method="ffill")
        tmp_df["discrete_time"] = tmp_df.index
        tmp_df = tmp_df[self.all_features]
        return tmp_df

    def __prepare_data(self):
        """Load the data into df"""
        df = self.rawdataloader.load()
        self.orderbook_dict = self.rawdataloader.orderbook_dict
        # reset index, just to be sure everthing is clean
        df = df.reset_index(drop=True)

        # compute discrete/candlestick like history
        # this helps to convert tensor indexes:
        discrete_df = self.__compute_discrete_history(df)
        self.discrete_times_index = {
            discrete_df.index[i]: i for i in range(len(discrete_df.index))
        }

        # restrict market hours, to work only on stable market scenarios.
        # we keep the trading_indexes
        self.trading_indexes = data_utils.restrict_indexes_mkt_hours(
            df,
            self.rawdataloader.restrict_start_hour,
            self.rawdataloader.restrict_end_hour,
        )
        self.orderbook_indexes = df.loc[self.trading_indexes, ["date", "tick_time"]]

        # cut not needed rows, mostly for debug- train- val- test- splitting
        if self.portion_of_data is not None:
            i, j = self.portion_of_data
            self.trading_indexes = self.trading_indexes[
                int(len(self.trading_indexes) * i) : int(len(self.trading_indexes) * j)
            ]
            self.orderbook_indexes = df.loc[self.trading_indexes, ["date", "tick_time"]]

        # a mapping from index to discrete time
        self.history_indexes = df.loc[self.trading_indexes]["discrete_time"].values
        # execute volumes, used in the ganmodel
        self.X_vol = torch.tensor(
            df[["qnt_mo_bid", "qnt_mo_ask"]].fillna(0).values, dtype=torch.float
        )

        # restrict data to needed features
        df = df[self.all_features]
        check_nan_df = df.loc[self.trading_indexes]
        assert (
            len(check_nan_df[check_nan_df.isna().any(axis=1)]) == 0
        ), "Found some nan in the input dataset!"

        # convert everything to float and torch
        for c in self.all_features:
            df[c] = df[c].astype(float)
        self.X = torch.tensor(df.values, dtype=torch.float)
        self.X_hist = torch.tensor(discrete_df.values, dtype=torch.float)

    def __len__(self):
        # the first (lookback) istances have no history and should be discarded
        # another item should be discarded as we predict the next order t+1 using up to time t.
        # so dataset will be [t : len(dataset) - 1]
        # TODO: check if we can change number of actions if we need more sequence of data as output
        return len(self.trading_indexes) - (self.number_of_actions + 1)

    def __getitem__(self, index):
        """get / generate a new sample of data"""
        # the trading hours are constrained in the trading_indexes, while in self.X we have all the data!
        # it means that a new item is selected according the trading_indexes to create the lookback history.
        # NOTE: validated!
        current_X_index = self.trading_indexes[index]
        hist_index = self.discrete_times_index[
            self.history_indexes[index] - TIME_SCALER
        ]
        lookback_history = self.X_hist[
            hist_index - (self.lookback_window - 2) : hist_index + 1
        ]

        x = torch.cat(
            (lookback_history, self.X[current_X_index : current_X_index + 1]), dim=0
        )
        y = self.X[current_X_index + 1 : current_X_index + 1 + self.number_of_actions]

        # state info
        # NOTE: data for the exec imbalance. Some rows are deleted during the pre-processing, therefore the 1024 previous rows are not correct.
        # and the value is always overestimated! we have to do: original_stream[curindex-1024:curindex] using the order stream
        # before we remove orders or other things.
        x_vol = self.X_vol[current_X_index - 256 : current_X_index]
        date, last_snapshot = self.orderbook_indexes.loc[
            current_X_index, ["date", "tick_time"]
        ]
        # NOTE: this is validated and correct! the last_snapshot is ready to receive generate (or y) order
        orderbooks = self.orderbook_dict[date][last_snapshot, ::]

        return (x, orderbooks, x_vol), y
