from copy import deepcopy
import pandas as pd
import numpy as np

from typing import List
from abides_markets.orders import Side
from abides_markets.utils.l3_analysis import (
    enrich_imbalance,
    enrich_vols,
    stream_enrich_l1,
    enrich_return_window,
    enrich_pct_buy_exec_window,
)
from abides_core.utils import str_to_ns, ns_date, fmt_ts
from scripts.ganworldagent import utils


def ns_time(x):
    return x - ns_date(x)


def apply_dict(d, func, *kargs, **kvargs):
    return dict((k, func(v)) for k, v in d.items())


def sub_imbalance_analysis_stream(
    stream, data, durations_window_return, imbalance_depths, shift_state=True
):
    """add imbalance features to the input stream

    if shift_state: the state in the orderbook is shifted by one.
    In the row we will have order at time n and the state at time n-1, such that the order at time n is predicted by the state at time n-1
    """
    for imb_depth in imbalance_depths:
        stream = enrich_imbalance(
            stream, data, max_depth=imb_depth, shift_state=shift_state
        )
        stream = enrich_vols(stream, data, max_depth=imb_depth, shift_state=shift_state)
    for T in durations_window_return:
        stream = enrich_return_window(
            stream, data, window_duration=T, shift_state=shift_state
        )
    for T in durations_window_return:
        stream = enrich_pct_buy_exec_window(stream, window_duration=T)
    return stream


def sub_limit_price_depth(
    stream, accepted_types: List[str] = ["ADD_LIMIT_ORDER", "MARKET_ORDER"]
):
    """
    add limit price depth and spread
    """
    LO = stream[stream["TYPE"].isin(accepted_types)].copy()
    LO["depth"] = LO.apply(
        lambda df: (1 if df.BUY_SELL_FLAG == Side.ASK else -1)
        * (df.PRICE - df.l1_near_touch),
        axis=1,
    )
    LO["spread"] = LO["l1_best_ask"] - LO["l1_best_bid"]
    LO["depth_pctspread"] = LO["depth"] / LO["spread"]
    stream.loc[
        stream["TYPE"].isin(accepted_types), ["depth", "depth_pctspread", "spread"]
    ] = LO[["depth", "depth_pctspread", "spread"]].values
    return stream


def cancelation_depth(stream):
    CA = stream[stream.TYPE == "CANCEL_FULL_ORDER"].copy()
    CA["del_depth"] = CA.apply(
        lambda df: (1 if df.BUY_SELL_FLAG == Side.ASK else -1)
        * (df.PRICE_orig - df.l1_near_touch),
        axis=1,
    )
    CA["spread"] = CA["l1_best_ask"] - CA["l1_best_bid"]
    CA["del_depth_pctspread"] = CA["del_depth"] / CA["spread"]
    CA["SIZE"] = CA["SIZE_orig"]

    stream.loc[
        stream.TYPE == "CANCEL_FULL_ORDER",
        ["spread", "del_depth", "del_depth_pctspread", "SIZE"],
    ] = CA[["spread", "del_depth", "del_depth_pctspread", "SIZE"]].values
    return stream


def compute_tick_based_exec_imbalance(
    stream: pd.DataFrame, exec_horizons: List[int] = [256, 128, 64]
):
    """
    compute the qty_exec_imbalance_last_*
    """
    # compute the qty_exec_imbalance_last_*
    stream["qnt_mo_bid"] = stream["SIZE"] * (
        (stream["BUY_SELL_FLAG"] == Side.BID) & (stream["TYPE"] == "MARKET_ORDER")
    )
    stream["qnt_mo_ask"] = stream["SIZE"] * (
        (stream["BUY_SELL_FLAG"] == Side.ASK) & (stream["TYPE"] == "MARKET_ORDER")
    )
    # compute exec horizons
    for exec_horizon in exec_horizons:
        stream[[f"qnt_ask_{exec_horizon}", f"qnt_bids_{exec_horizon}"]] = (
            stream[[f"qnt_mo_ask", f"qnt_mo_bid"]].rolling(exec_horizon).sum()
        )
        stream[f"qty_exec_imbalance_last_{exec_horizon}"] = stream[
            f"qnt_bids_{exec_horizon}"
        ] / (stream[f"qnt_bids_{exec_horizon}"] + stream[f"qnt_ask_{exec_horizon}"])
        stream[f"qty_exec_imbalance_last_{exec_horizon}"].fillna(0.5)

    return stream


def limit_price_depth_and_imbalance(
    data,
    durations_window_return: List[str],
    imbalance_depths: List[int],
    accepted_types: List[str] = ["ADD_LIMIT_ORDER", "MARKET_ORDER"],
    exec_horizons: List[int] = [256, 128, 64],
    shift_state: bool = True,
):
    """
    add spread and bid- ask- near and far touch,
    then convert price to depth

    if shift_state: the state in the orderbook is shifted by one.
    In the row we will have order at time n and the state at time n-1, such that the order at time n is predicted by the state at time n-1
    """
    # enrich delete
    data["stream"]["stream_df"] = utils.enrich_cancellations_orig(
        data["stream"]["stream_df"]
    )
    # enrich l1 data
    stream = stream_enrich_l1(data, shift_state=shift_state)
    # enrich replace
    stream = utils.enrich_replace_orig(stream)
    # add imbalance
    stream = sub_imbalance_analysis_stream(
        stream, data, durations_window_return, imbalance_depths, shift_state=shift_state
    )
    # add limit price
    stream = sub_limit_price_depth(stream, accepted_types)
    # add cancellation depth
    stream = cancelation_depth(stream)
    # add  qty_exec_imbalance_last_*
    stream = compute_tick_based_exec_imbalance(stream, exec_horizons)
    # add midprice and tick based returns
    stream = midprice_and_returns(stream)

    # reset index
    stream = stream.reset_index(drop=True)
    stream = stream.reset_index()
    stream["tick_time"] = stream["index"]

    return stream, data


def midprice_and_returns(stream: pd.DataFrame):
    """add midprice and returns to the df stream of orders"""
    # compute midprice
    if "best_bid" in stream.columns and "l1_best_bid" not in stream.columns:
        stream["midprice"] = (stream["best_ask"] + stream["best_bid"]) / 2
    else:
        stream["midprice"] = (stream["l1_best_ask"] + stream["l1_best_bid"]) / 2

    # compute returns
    for return_horizon in [1, 50]:
        stream[f"returns_{return_horizon}"] = (
            stream["midprice"].pct_change(periods=return_horizon).fillna(0)
        )

    return stream


def concatenate_dict_df(d: dict, key_col_name: str):
    """
    Concat into a unique df the dfs inside the dictionary d
    """
    dfs = []
    for k, dfi in d.items():
        dfi = dfi.copy()
        dfi[key_col_name] = k
        dfs.append(dfi)
    df = pd.concat(dfs)
    return df[[key_col_name] + df.columns[:-1].tolist()]


def is_ns_mkt_hours(ns: int, start_hour: str = "10:00:00", end_hour: str = "15:15:00"):
    return (ns_time(ns) >= str_to_ns(start_hour)) & (ns_time(ns) <= str_to_ns(end_hour))


def restrict_indexes_mkt_hours(
    df, start_hour: str = "10:00:00", end_hour: str = "15:15:00"
):
    """
    Remove from data trades/messages outside input star- end- hours
    """
    return df[
        df.timestamp.apply(lambda x: is_ns_mkt_hours(x, start_hour, end_hour))
    ].index


def restrict_data_mkt_hours(
    data, start_hour: str = "10:00:00", end_hour: str = "15:15:00"
):
    """
    Remove from data trades/messages outside input star- end- hours
    """
    data = deepcopy(data)
    data["stream"]["stream_df"] = data["stream"]["stream_df"].reset_index(drop=True)
    indices = data["stream"]["stream_df"][
        data["stream"]["stream_df"].timestamp.apply(
            lambda x: is_ns_mkt_hours(x, start_hour, end_hour)
        )
    ].index
    data["stream"]["stream_df"] = (
        data["stream"]["stream_df"].loc[indices].reset_index(drop=True)
    )
    data["stream"]["stream_df"]["time"] = data["stream"]["stream_df"].timestamp.apply(
        fmt_ts
    )
    data["original_L3"] = (
        data["original_L3"].reset_index(drop=True).loc[indices].reset_index(drop=True)
    )
    data["L1"]["best_bids"] = np.take(data["L1"]["best_bids"], indices, axis=0)
    data["L1"]["best_asks"] = np.take(data["L1"]["best_asks"], indices, axis=0)
    data["L2"]["bids"] = np.take(data["L2"]["bids"], indices, axis=0)
    data["L2"]["asks"] = np.take(data["L2"]["asks"], indices, axis=0)
    data["L2"]["times"] = np.take(data["L2"]["times"], indices, axis=0)
    return data
