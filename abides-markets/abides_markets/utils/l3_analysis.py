import pandas as pd
import numpy as np

from ..orders import Side
from abides_core.utils import str_to_ns, datetime_str_to_ns

# FXIME: some inconsistency between raw l3 and stream
# price (cents vs dollars) and timestamps (time in the day vs absolute time)
# in the stream: order is at time n while the referred state is at time n-1. This should be more consistent?
  
####################### L1 Enrich
def get_l1_df(data, shift_state=True):
    """
    tick time convention is that L1 is context data for the stream.
    For an action occcuring at t we need the context available at t- (not including effect of the action).
    I.e. action at tick time n has context up to tick time n-1
    """
    bid_cols = ["time", "l1_best_bid", "l1_best_bid_qty"]
    ask_cols = ["time", "l1_best_ask", "l1_best_ask_qty"]
    if data["L1"]["best_bids"].shape[1] == 4:
        bid_cols += ["number_orders_bid"]
        ask_cols += ["number_orders_ask"]

    dfb = pd.DataFrame(data["L1"]["best_bids"], columns=bid_cols)
    dfa = pd.DataFrame(data["L1"]["best_asks"], columns=ask_cols)
    dfa["l1_best_bid"] = dfb["l1_best_bid"]
    dfa["l1_best_bid_qty"] = dfb["l1_best_bid_qty"]
    dfa["l1_mid"] = (dfa["l1_best_ask"] + dfa["l1_best_bid"]) / 2
    dfa = dfa.reset_index()
    if shift_state:
        dfa["index"] = dfa["index"] + 1
    dfa = dfa.rename(columns={"index": "tick_time"})
    return dfa


def stream_enrich_l1(data, near_far=True, shift_state=True):
    """
    trading action stream enriched with l1 style data at sending time
    """
    ##
    data = data.copy()
    stream = data["stream"]["stream_df"].reset_index()
    stream = stream.rename(columns={"index": "tick_time"})
    ##
    l1_df = get_l1_df(data, shift_state=shift_state)
    ##
    stream = stream.merge(
        l1_df[
            [
                "tick_time",
                "l1_best_bid",
                "l1_best_bid_qty",
                "l1_best_ask",
                "l1_best_ask_qty",
                "l1_mid",
            ]
        ],
        on="tick_time",
        how="left",
    )
    ##
    if near_far:
        stream.loc[-stream.BUY_SELL_FLAG.isnull(), "l1_near_touch"] = stream.apply(
            lambda df: df.l1_best_bid
            if df.BUY_SELL_FLAG == Side.BID
            else df.l1_best_ask,
            axis=1,
        )
        stream.loc[-stream.BUY_SELL_FLAG.isnull(), "l1_far_touch"] = stream.apply(
            lambda df: df.l1_best_bid
            if df.BUY_SELL_FLAG == Side.ASK
            else df.l1_best_ask,
            axis=1,
        )
    return stream


def enrich_return_window(stream, data, window_duration="00:05:00", shift_state=True):
    stream = stream.copy()
    ##
    stream["timestamp_window"] = stream["timestamp"] - str_to_ns(window_duration)
    ##
    mids = get_l1_df(data, shift_state=shift_state)[["time", "l1_mid"]]
    mids["time"] = mids["time"].astype(np.int64)
    mids = mids.rename(columns={"l1_mid": "window_l1_mid", "time": "timestamp"})
    stream = stream.sort_values(by="timestamp_window")
    mids = mids.sort_values(by="timestamp")
    ##
    stream = pd.merge_asof(
        stream,
        mids,
        left_on="timestamp_window",
        right_on="timestamp",
        suffixes=("", "_joined"),
    )
    ##
    stream[f"return_{window_duration}"] = (
        stream["l1_mid"] - stream["window_l1_mid"]
    ) / stream["window_l1_mid"]
    ##
    stream = stream.drop(
        ["timestamp_window", "window_l1_mid", "timestamp_joined"], axis=1
    )
    return stream


################## imbalance ######################
def get_imbalance(data, max_depth=None, shift_state=True):
    if max_depth == None:
        max_depth = data["L2"]["bids"].shape[1]
    total_bids = np.sum(data["L2"]["bids"][:, :max_depth, 1], axis=1)
    total_asks = np.sum(data["L2"]["asks"][:, :max_depth, 1], axis=1)
    imbalances = total_bids / (total_bids + total_asks)
    imbalances = pd.DataFrame(imbalances, columns=[f"imbalance_{max_depth}"])
    imbalances = imbalances.reset_index()
    if shift_state:
        imbalances["index"] = imbalances["index"] + 1
    imbalances = imbalances.rename(columns={"index": "tick_time"})
    return imbalances


def get_volume_depth(data, max_depth=None, shift_state=True):
    if max_depth == None:
        max_depth = data["L2"]["bids"].shape[1]
    total_bids = np.sum(data["L2"]["bids"][:, :max_depth, 1], axis=1)
    total_asks = np.sum(data["L2"]["asks"][:, :max_depth, 1], axis=1)
    vols = total_bids + total_asks
    vols = pd.DataFrame(vols, columns=[f"vols_{max_depth}"])
    vols = vols.reset_index()
    if shift_state:
        vols["index"] = vols["index"] + 1
    vols = vols.rename(columns={"index": "tick_time"})
    return vols


##################L2 Enrich
def get_total_posted_volume(data, max_depth=None, shift_state=True):
    """
    return a df with the total posted qty between first level and i-th level
    """
    df = pd.DataFrame(data["L2"]["times"])
    df_bids = pd.DataFrame(data["L2"]["bids"][:, :, 1])
    df_asks = pd.DataFrame(data["L2"]["asks"][:, :, 1])

    depth = min(df_bids.shape[1], df_asks.shape[1]) - 1
    if max_depth != None:
        depth = min(depth, max_depth)

    for i in range(1, depth + 1):
        df[f"l2_tot_qty_asks_{i}"] = df_asks.iloc[:, :i].sum(axis=1)
        df[f"l2_tot_qty_bids_{i}"] = df_bids.iloc[:, :i].sum(axis=1)

    df = df.drop(0, axis=1)
    df = df.reset_index()
    if shift_state:
        df["index"] = df["index"] + 1
    df = df.rename(columns={"index": "tick_time"})
    return df


def get_level_density(data, max_depth=None, shift_state=True):
    """
    return a df with the total posted qty between first level and i-th level divided by total qty on the side
    """
    df = pd.DataFrame(data["L2"]["times"])
    df_bids = pd.DataFrame(data["L2"]["bids"][:, :, 1])
    df_asks = pd.DataFrame(data["L2"]["asks"][:, :, 1])

    depth = min(df_bids.shape[1], df_asks.shape[1]) - 1
    if max_depth != None:
        depth = min(depth, max_depth)

    for i in range(1, depth + 1):
        df[f"l2_den_asks_{i}"] = df_asks.iloc[:, i] / df_asks.iloc[:, :].sum(axis=1)
        df[f"l2_den_bids_{i}"] = df_bids.iloc[:, i] / df_bids.iloc[:, :].sum(axis=1)

    df = df.drop(0, axis=1)
    df = df.reset_index()
    if shift_state:
        df["index"] = df["index"] + 1
    df = df.rename(columns={"index": "tick_time"})
    return df


def get_imbalance_df(data, max_depth=None, shift_state=True):
    """
    return a df with the imbalance considering each level between first level and the i-th level
    imbalance defined as bid_qty/(ask_qty+bid_quantity)
    """
    df = pd.DataFrame(data["L2"]["times"])
    df_bids = pd.DataFrame(data["L2"]["bids"][:, :, 1])
    df_asks = pd.DataFrame(data["L2"]["asks"][:, :, 1])

    depth = min(df_bids.shape[1], df_asks.shape[1]) - 1
    if max_depth != None:
        depth = min(depth, max_depth + 1)

    for i in range(1, depth):
        df[f"l2_imb_{i}"] = df_bids.iloc[:, :i].sum(axis=1) / (
            df_bids.iloc[:, :i].sum(axis=1) + df_asks.iloc[:, :i].sum(axis=1)
        )

    df = df.drop(0, axis=1)
    df = df.reset_index()
    if shift_state:
        df["index"] = df["index"] + 1
    df = df.rename(columns={"index": "tick_time"})
    return df


def enrich_vols(stream, data, max_depth=None, shift_state=True):
    stream = stream.copy()
    vols = get_volume_depth(data, max_depth, shift_state=shift_state)
    ##
    stream = stream.merge(
        vols,
        on="tick_time",
        how="left",
    )
    return stream


def enrich_imbalance(stream, data, max_depth=None, shift_state=True):
    stream = stream.copy()
    imbalances = get_imbalance(data, max_depth, shift_state=shift_state)
    ##
    stream = stream.merge(
        imbalances,
        on="tick_time",
        how="left",
    )
    return stream


################ avg hist depth ################
def enrich_avg_depth_window(stream, minutes=5, column="depth"):
    stream = stream.copy()
    rolling_column = column + "_" + str(minutes)
    # discretize stream time step by minutes
    stream["discrete_time"] = (60 * ((stream["timestamp"] / 1e9) // 60)).astype(int)
    ##
    if column == "depth":
        hist_avg_value = stream[stream.TYPE == "ADD_LIMIT_ORDER"][
            ["discrete_time", column]
        ]
    elif column == "del_depth":
        hist_avg_value = stream[stream.TYPE == "CANCEL_FULL_ORDER"][
            ["discrete_time", column]
        ]
    else:
        raise ValueError("column must be either depth or del_depth")

    hist_avg_value = hist_avg_value[~hist_avg_value[column].isna()]
    hist_avg_value[column] = hist_avg_value[column].astype(float)
    hist_avg_value = (
        hist_avg_value.groupby("discrete_time")
        .mean()
        .reset_index()
        .sort_values(by="discrete_time")
    )
    hist_avg_value[rolling_column] = hist_avg_value.rolling(minutes).mean()[column]

    stream = pd.merge(
        stream,
        hist_avg_value[["discrete_time", rolling_column]],
        on="discrete_time",
        how="left",
    )
    stream = stream.drop("discrete_time", axis=1)
    ##
    return stream


################ exec imbalance ################
def enrich_pct_buy_exec_window(stream, window_duration="00:05:00"):
    stream = stream.copy()
    ##
    stream["timestamp_for_window"] = stream["timestamp"] - str_to_ns(window_duration)
    ##
    cum_qties_bid = stream[
        (stream.TYPE == "MARKET_ORDER") & (stream.BUY_SELL_FLAG == Side.BID)
    ][["timestamp", "SIZE"]]
    cum_qties_ask = stream[
        (stream.TYPE == "MARKET_ORDER") & (stream.BUY_SELL_FLAG == Side.ASK)
    ][["timestamp", "SIZE"]]
    cum_qties_bid["SIZE"] = cum_qties_bid["SIZE"].cumsum()
    cum_qties_ask["SIZE"] = cum_qties_ask["SIZE"].cumsum()
    cum_qties_bid = cum_qties_bid.rename(columns={"SIZE": "cum_qty_bid"})
    cum_qties_ask = cum_qties_ask.rename(columns={"SIZE": "cum_qty_ask"})
    ##
    stream = pd.merge_asof(stream, cum_qties_bid, on="timestamp")
    stream = pd.merge_asof(
        stream,
        cum_qties_bid,
        left_on="timestamp_for_window",
        right_on="timestamp",
        suffixes=("", "_window"),
    )
    stream = stream.drop(["timestamp_window"], axis=1)
    stream = pd.merge_asof(stream, cum_qties_ask, on="timestamp")
    stream = pd.merge_asof(
        stream,
        cum_qties_ask,
        left_on="timestamp_for_window",
        right_on="timestamp",
        suffixes=("", "_window"),
    )
    stream = stream.drop(["timestamp_window"], axis=1)
    ##
    stream[f"qty_exec_bid_last_{window_duration}"] = (
        stream["cum_qty_bid"] - stream["cum_qty_bid_window"]
    )
    stream[f"qty_exec_ask_last_{window_duration}"] = (
        stream["cum_qty_ask"] - stream["cum_qty_ask_window"]
    )
    stream[f"qty_exec_imbalance_last_{window_duration}"] = stream[
        f"qty_exec_bid_last_{window_duration}"
    ] / (
        stream[f"qty_exec_bid_last_{window_duration}"]
        + stream[f"qty_exec_ask_last_{window_duration}"]
    )
    ##
    stream = stream.drop(
        [
            "timestamp_for_window",
            "cum_qty_bid",
            "cum_qty_ask",
            "cum_qty_bid_window",
            "cum_qty_ask_window",
        ],
        axis=1,
    )
    stream = stream.drop(
        [
            f"qty_exec_bid_last_{window_duration}",
            f"qty_exec_ask_last_{window_duration}",
        ],
        axis=1,
    )
    return stream
