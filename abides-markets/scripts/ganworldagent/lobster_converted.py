""" This file is responable to load the lobstar into market replay data """
import os
import pickle
import itertools

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from abides_core.utils import datetime_str_to_ns
from scripts.ganworldagent.worldmodel_evaluation import *
from scripts.ganworldagent import config

PARSED_L3_COLUMNS = [
    "timestamp",
    "stock",
    "type",
    "reference",
    "side",
    "shares",
    "price",
    "new_reference",
    "printable",
]
LOB_MSG_COLUMNS = ["Time", "Type", "ID", "SIZE", "Price", "Direction", "Ukwn"]
LOB_LEVEL = 10  # NOTE: increase the lob levels to have a more realistic market replay. In lobster we have messages up to that level.
MGS_LOB_FILE = "{}_{}_34200000_57600000_message_" + str(LOB_LEVEL) + ".csv"
ORBK_FILE = "{}_{}_34200000_57600000_orderbook_" + str(LOB_LEVEL) + ".csv"


def load_lob_data(ticker, date, lob_path, only_message=False, price_div=100):

    # load messages
    msg_filename = lob_path + MGS_LOB_FILE.format(ticker, date)
    msg_data = pd.read_csv(msg_filename)
    msg_data.columns = LOB_MSG_COLUMNS[: len(msg_data.columns)]
    msg_data["Price"] = (msg_data["Price"] / price_div).astype(int)

    # if we want just the messages
    if only_message:
        return msg_data

    # load orderbook
    lob_filename = lob_path + ORBK_FILE.format(ticker, date)
    orderbook_data = pd.read_csv(lob_filename)
    orderbook_data.columns = list(
        itertools.chain(
            *[
                [f"pask_{i}", f"vask_{i}", f"pbid_{i}", f"vbid_{i}"]
                for i in range(LOB_LEVEL)
            ]
        )
    )
    price_cols = [x for x in orderbook_data.columns if "p" in x]
    orderbook_data[price_cols] = (orderbook_data[price_cols] / price_div).astype(int)

    # random sample ( just for fast testing )
    # len_sample = len(msg_data) // 20
    # msg_data, orderbook_data = msg_data.sample(len_sample, random_state=1), orderbook_data.sample(len_sample, random_state=1)

    return msg_data, orderbook_data


# Convert LOBSTER DATA TO L3 FORMAT
def lobster_to_replay_data_format(ticker, msg, orderbook, date):
    data = {}

    ### fix msg to replay format
    msg_lob_data = msg.copy()
    msg_lob_data.reset_index(drop=True, inplace=True)
    # fix hidden execution ID
    # CHECK: to remove in case
    count = -1
    for i, r in msg_lob_data[msg_lob_data["ID"] == 0].iterrows():
        msg_lob_data.at[i, "ID"] = count
        count -= 1

    # convert time stamp to nanoseconds
    msg_lob_data["timestamp"] = (msg_lob_data["Time"] * 1e9).astype(
        int
    )  ## convert to nanosecond from midnight
    msg_lob_data["timestamp"] += datetime_str_to_ns(date)
    msg_lob_data["stock"] = ticker
    # fill type according L3 data definition
    msg_lob_data["TYPE"] = np.nan
    msg_lob_data.loc[msg_lob_data["Type"] == 1, "TYPE"] = "ADD_LIMIT_ORDER"
    msg_lob_data.loc[msg_lob_data["Type"] == 2, "TYPE"] = "CANCEL_PARTIAL_ORDER"
    msg_lob_data.loc[msg_lob_data["Type"] == 3, "TYPE"] = "CANCEL_FULL_ORDER"
    msg_lob_data.loc[msg_lob_data["Type"] == 4, "TYPE"] = "MARKET_ORDER"
    # removing volume from book! (remove)
    # msg_lob_data.loc[msg_lob_data["Type"] == 5, "TYPE"] = "MARKET_ORDER"
    # 5: Execution of a hidden limit order

    msg_lob_data = msg_lob_data[
        msg_lob_data["Type"].isin(
            [4, 1, 3, 2]
        )  # remove 5 as hidden orders should not be considered here
    ]  # avoid cross-trade and halt indicator for now
    # reference ID
    msg_lob_data["ORDER_ID"] = msg_lob_data["ID"]
    msg_lob_data["NEW_ORDER_ID"] = np.nan
    # SIDE
    msg_lob_data["BUY_SELL_FLAG"] = np.where(
        msg_lob_data["Direction"] == -1, Side.ASK, Side.BID
    )
    # shares / size
    # fix cancel
    msg_lob_data.loc[msg_lob_data["Type"] == 3, ["BUY_SELL_FLAG", "SIZE"]] = np.nan
    # price
    msg_lob_data["PRICE"] = msg_lob_data["Price"]
    # extra columns
    # new_reference (we don't have replace for now!)
    msg_lob_data["is_auction_exec"] = np.nan
    msg_lob_data["is_ptc"] = np.nan
    msg_lob_data["printable"] = np.nan
    msg_lob_data["force_increasing_id"] = False
    msg_lob_data["reference_old"] = np.nan
    msg_lob_data["is_post_only"] = np.nan

    # save original data
    data["original_L3"] = msg_lob_data

    # store stream
    stream_df = msg_lob_data[
        [
            "stock",
            "timestamp",
            "ORDER_ID",
            "NEW_ORDER_ID",
            "TYPE",
            "BUY_SELL_FLAG",
            "SIZE",
            "PRICE",
            "is_auction_exec",
            "is_ptc",
            "printable",
            "force_increasing_id",
            "reference_old",
            "is_post_only",
        ]
    ]
    stream_list = [
        g.to_dict(orient="records") for k, g in stream_df.groupby("timestamp")
    ]

    data["stream"] = {"stream": stream_list, "stream_df": stream_df, "excluded_ids": []}

    ### focus on ORDERBOOK now
    orderbook.reset_index(drop=True, inplace=True)
    orderbook = orderbook.loc[msg_lob_data.index]  # remove un-matched rows
    timesteps = msg_lob_data["timestamp"].values

    # compute L1
    l1_data = {"best_bids": None, "best_asks": None}
    l1_data["best_bids"] = np.stack(
        [timesteps, orderbook["pbid_0"].values, orderbook["vbid_0"].values], axis=-1
    )
    l1_data["best_asks"] = np.stack(
        [timesteps, orderbook["pask_0"].values, orderbook["vask_0"].values], axis=-1
    )
    data["L1"] = l1_data

    # compute L2
    l2_data = {"bids": None, "asks": None, "times": timesteps}
    l2_data["asks"] = np.stack(
        [
            orderbook[[f"pask_{i}", f"vask_{i}"]].values
            for i in range(len(orderbook.columns) // 4)
        ],
        axis=1,
    )
    l2_data["bids"] = np.stack(
        [
            orderbook[[f"pbid_{i}", f"vbid_{i}"]].values
            for i in range(len(orderbook.columns) // 4)
        ],
        axis=1,
    )
    data["L2"] = l2_data

    # add additional / missing info
    data["cancellation_queue_position"] = None

    return {"data": data}


def test_lobster_data(filename):
    """Load the pickle file and save in the same folder a png with the time-series plot of the lobster data"""
    with open(filename, "rb") as f:
        lob_replay = pickle.load(f)["data"]

    lob_replay = restrict_data_mkt_hours(
        lob_replay, start_time="09:30:00", end_time="16:00:00"
    )
    wa_l1mid = uniformize_time_minute(L1_to_mid(lob_replay["L1"]))
    plt.plot(
        wa_l1mid.index, wa_l1mid["mid"].values, label="Replay"
    )  # plot all the res midprices
    plt.title("Replay stock mid-price")
    plt.savefig(filename.replace(".pickle", ".png"))


def convert_and_test_stocks(
    tickers, dates, lobster_data_path, save_path, final_test=True
):
    """load, convert, save and test the lobster data to our format."""
    for ticker, date in tqdm(zip(tickers * len(dates), dates)):
        lob_path = lobster_data_path + ticker + "/"

        datetime = pd.to_datetime(date, format="%Y%m%d")
        lob_date_format = datetime.strftime("%Y-%m-%d")
        ## load message and orderbook data
        msg, orb = load_lob_data(ticker, lob_date_format, lob_path)
        # convert the lob data to our l3 format
        out_data = lobster_to_replay_data_format(ticker, msg, orb, date)

        ## save in a pickle format
        outfile = save_path + f"{date}/"
        os.makedirs(outfile, exist_ok=True)
        outfile += f"{ticker}.pickle"
        with open(
            outfile,
            "wb",
        ) as f:
            pickle.dump(out_data, f)

        # final test of generated time-series
        if final_test:
            test_lobster_data(outfile)


if __name__ == "__main__":
    """Convert all the lobster data to our format"""
    tickers = config.AVAILABLE_TICKERS
    lobster_data_path = config.RAW_LOBSTER_DATA
    save_path = config.L3_DATA_PATH
    dates = config.AVAILABLE_DATES

    convert_and_test_stocks(tickers, dates, lobster_data_path, save_path)
