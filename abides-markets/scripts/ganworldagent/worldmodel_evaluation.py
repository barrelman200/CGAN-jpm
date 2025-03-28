import pickle
import os
import shutil
import random
import pandas as pd
import numpy as np

from matplotlib import pyplot as plt
from copy import deepcopy

from abides_core.utils import str_to_ns, ns_date, fmt_ts
from abides_markets.visualization import OB_plot
from abides_markets.orders import Side
from abides_markets.utils.l3_analysis import stream_enrich_l1
from importlib import reload

reload(OB_plot)

from scripts.ganworldagent import generate_synthetic_data as gsd
from abides_core.py_latex import latex_lib as tex
from scripts.ganworldagent import impact_comparison, config


def setup_ticker(ticker):
    config.TICKER = ticker


def make_unique_dates_and_seeds(dates_and_seeds):
    random.seed(12)
    dates = []
    unique_dates_and_seeds = []
    random.shuffle(dates_and_seeds)
    for d, s in dates_and_seeds:
        if d not in dates:
            unique_dates_and_seeds += [(d, s)]
            dates += [d]
    return unique_dates_and_seeds


def extract_pdf(raw_outputdir, final_dir, filename):
    """extract the compiled pdf from the raw output dir and move it to the final dir"""
    shutil.move(raw_outputdir + filename, final_dir + filename)


def L1_to_mid(L1):
    df = pd.DataFrame(
        np.array(
            [
                L1["best_bids"][:, 0],
                L1["best_bids"][:, 1],
                L1["best_asks"][:, 1],
            ]
        ).T,
        columns=["time", "best_bid", "best_ask"],
    )
    df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
    return df[["time", "mid", "best_bid", "best_ask"]]


def apply_dict(d, func, *kargs, **kvargs):
    return dict((k, func(v)) for k, v in d.items())


def concatenate_dict_df(d, key_col_name):
    dfs = []
    for k, dfi in d.items():
        dfi = dfi.copy()
        dfi[key_col_name] = k
        dfs.append(dfi)
    df = pd.concat(dfs)
    return df[[key_col_name] + df.columns[:-1].tolist()]


def dict_to_list_tuple(d):
    return (list(d.keys()), list(d.values()))


def ns_time(x):
    return x - ns_date(x)


def is_ns_mkt_hours(ns, start_time: str, end_time: str):
    return (ns_time(ns) >= str_to_ns(start_time)) & (ns_time(ns) <= str_to_ns(end_time))


def restrict_data_mkt_hours(data, start_time="09:30:00", end_time="15:15:00"):
    data = deepcopy(data)
    data["stream"]["stream_df"] = data["stream"]["stream_df"].reset_index(drop=True)
    indices = data["stream"]["stream_df"][
        data["stream"]["stream_df"].timestamp.apply(
            lambda x: is_ns_mkt_hours(x, start_time, end_time)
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


def get_level(x, L2data):
    prices = (
        L2data["asks"][x["tick_time"], :, 0]
        if x.BUY_SELL_FLAG == Side.ASK
        else L2data["bids"][x["tick_time"], :, 0]
    )
    prices = list(prices)
    if pd.isna(x["PRICE"]):
        return np.nan
    if x["PRICE"] in prices:
        return prices.index(x["PRICE"])
    else:
        return np.nan


def cancel_speed(data):
    stream = stream_enrich_l1(data)

    LO = stream[stream.TYPE == "ADD_LIMIT_ORDER"].copy()
    LO["depth"] = LO.apply(
        lambda df: (1 if df.BUY_SELL_FLAG == Side.ASK else -1)
        * (df.PRICE - df.l1_near_touch),
        axis=1,
    )
    LO["level"] = LO.apply(lambda x: get_level(x, data["L2"]), axis=1)

    ##
    orig_df = data["original_L3"].copy()
    times_placed = (
        orig_df[orig_df.TYPE == "ADD_LIMIT_ORDER"]
        .groupby(["ORDER_ID"])["timestamp"]
        .apply(lambda df: df.iloc[0])
    )
    times_delete = (
        orig_df[orig_df.TYPE == "CANCEL_FULL_ORDER"]
        .groupby(["ORDER_ID"])["timestamp"]
        .apply(lambda df: df.iloc[0])
    )

    joined = times_placed.to_frame("times_placed").join(
        times_delete.to_frame(name="times_delete")
    )
    joined["times_to_first_cancel"] = joined["times_delete"] - joined["times_placed"]
    ##
    joined = joined.join(LO[["ORDER_ID", "depth", "level"]].set_index("ORDER_ID"))
    return joined


def fill_speed(data):
    stream = stream_enrich_l1(data)
    LO = stream[stream.TYPE == "ADD_LIMIT_ORDER"].copy()
    LO["depth"] = LO.apply(
        lambda df: (1 if df.BUY_SELL_FLAG == Side.ASK else -1)
        * (df.PRICE - df.l1_near_touch),
        axis=1,
    )
    LO["level"] = LO.apply(lambda x: get_level(x, data["L2"]), axis=1)

    ##
    orig_df = data["original_L3"].copy()
    exec_qties = orig_df[orig_df.TYPE == "EXECUTE"].groupby(["ORDER_ID"])["SIZE"].sum()
    times_placed = (
        orig_df[orig_df.TYPE == "ADD_LIMIT_ORDER"]
        .groupby(["ORDER_ID"])["timestamp"]
        .apply(lambda df: df.iloc[0])
    )
    times_first_exec = (
        orig_df[orig_df.TYPE == "EXECUTE"]
        .groupby(["ORDER_ID"])["timestamp"]
        .apply(lambda df: df.iloc[0])
    )
    times_first_to_last_exec = (
        orig_df[orig_df.TYPE == "EXECUTE"]
        .groupby(["ORDER_ID"])["timestamp"]
        .apply(lambda df: df.iloc[-1] - df.iloc[0])
    )
    joined = times_placed.to_frame("times_placed").join(
        times_first_exec.to_frame(name="times_first_exec")
    )
    joined = joined.join(times_first_to_last_exec.to_frame("times_first_to_last_exec"))
    joined = joined.join(exec_qties.to_frame("exec_qties"))
    joined["times_to_first_fill"] = joined["times_first_exec"] - joined["times_placed"]
    joined["first_to_last_speed"] = (
        joined["exec_qties"] / joined["times_first_to_last_exec"]
    )
    ##
    joined = joined.join(LO[["ORDER_ID", "depth", "level"]].set_index("ORDER_ID"))
    return joined


def get_cancel_orders(data):
    data = deepcopy(data)

    # add needed info and select data
    stream = stream_enrich_l1(data)
    original_L3_data = data["original_L3"]
    original_L3_data["PRICE"] = original_L3_data["PRICE"] / 100
    original_L3_data[["l1_best_bid", "l1_best_ask"]] = stream[
        ["l1_best_bid", "l1_best_ask"]
    ]

    # get cancel orders
    cancel_orders = original_L3_data[original_L3_data["TYPE"] == "CANCEL_FULL_ORDER"][
        ["timestamp", "ORDER_ID", "l1_best_bid", "l1_best_ask"]
    ]
    cancel_orders.columns = ["timestamp", "ORDER_ID", "l1_best_bid", "l1_best_ask"]
    cancel_orders["delete_timestamp"] = cancel_orders["timestamp"]

    # get original orders
    match_orders = original_L3_data[(original_L3_data["TYPE"] == "ADD_LIMIT_ORDER")][
        ["timestamp", "ORDER_ID", "BUY_SELL_FLAG", "SIZE", "PRICE"]
    ]
    match_orders = match_orders.rename(columns={"timestamp": "add_timestamp"})

    out_df = cancel_orders.merge(match_orders, how="inner", on="ORDER_ID")

    # add depth
    out_df.loc[-out_df.BUY_SELL_FLAG.isnull(), "l1_near_touch"] = out_df.apply(
        lambda df: df.l1_best_bid if df.BUY_SELL_FLAG == Side.BID else df.l1_best_ask,
        axis=1,
    )

    out_df["mul_depth"] = np.nan
    out_df.loc[out_df["BUY_SELL_FLAG"] == Side.ASK, "mul_depth"] = 1
    out_df.loc[out_df["BUY_SELL_FLAG"] != Side.ASK, "mul_depth"] = -1
    out_df["depth"] = (out_df["PRICE"] - out_df["l1_near_touch"]) * out_df["mul_depth"]
    # original_L3_data.loc[original_L3_data["TYPE"] == "ADD_LIMIT_ORDER", "depth"] = LO["depth"]
    return out_df


def add_orders(data):
    stream = stream_enrich_l1(data)
    LO = stream[stream.TYPE == "ADD_LIMIT_ORDER"].copy()
    LO["depth"] = LO.apply(
        lambda df: (1 if df.BUY_SELL_FLAG == Side.ASK else -1)
        * (df.PRICE - df.l1_near_touch),
        axis=1,
    )
    return LO


def market_orders(data):
    stream = stream_enrich_l1(data)
    execs = stream[(stream.TYPE == "MARKET_ORDER") & (stream.printable != "N")].copy()
    return execs


def range_level_volumes(data, ranges=[(0, 5), (5, 10), (10, 20), (20, 50)]):
    df = pd.DataFrame()
    df["time"] = data["L2"]["times"].copy()
    for s_lv, e_lv in ranges:
        df[f"volume_{s_lv}_{e_lv}_bids"] = np.sum(
            data["L2"]["bids"][:, s_lv:e_lv, 1], axis=1
        )
        df[f"volume_{s_lv}_{e_lv}_asks"] = np.sum(
            data["L2"]["asks"][:, s_lv:e_lv, 1], axis=1
        )

    return df


def spread(data):
    df = pd.DataFrame()
    df["time"] = data["L2"]["times"].copy()
    df["spread"] = data["L2"]["asks"][:, 0, 0] - data["L2"]["bids"][:, 0, 0]
    return df


def level_volumes(data):
    df = pd.DataFrame()
    df["time"] = data["L2"]["times"].copy()
    for lv in [1, 2, 5, 10, 20, 50]:
        df[f"volume_{lv}_bids"] = np.sum(data["L2"]["bids"][:, :lv, 1], axis=1)
        df[f"volume_{lv}_asks"] = np.sum(data["L2"]["asks"][:, :lv, 1], axis=1)

    return df


def uniformize_time_minute(df, timecol="time", timestep_size_ns=60 * 1e9):
    grp = df.groupby(
        df[timecol].apply(
            lambda x: timestep_size_ns * int((x - ns_date(x)) / timestep_size_ns)
        ),
    )
    sub = grp.first()
    sub.index.name = "timestep"
    # sub["timestamp_str"] = sub[timecol].apply( lambda x: fmt_ts(x) )
    sub = sub.reindex(
        [
            timestep_size_ns * k
            for k in range(
                int(np.floor(str_to_ns("09:30:00") / timestep_size_ns)),
                int(np.floor(str_to_ns("16:00:00") / timestep_size_ns)),
            )
        ]
    ).ffill()
    return sub


def visualize_fill_time(
    orders, ax, depth=0, level=None, key_to_plot="times_to_first_fill"
):
    if level is None:
        series = orders[(-orders[key_to_plot].isnull()) & (orders["depth"] == depth)][
            key_to_plot
        ]
    else:
        series = orders[(-orders[key_to_plot].isnull()) & (orders["level"] == level)][
            key_to_plot
        ]

    ax.hist(
        series / 1e9,
        bins=np.arange(0, 500, 1),
        log=True,
        density=True,
        edgecolor="none",
    )

    ax.axvline((series / 1e9).mean(), color="r", linestyle="--", label="mean")

    ax.axvline((series / 1e9).median(), color="orange", linestyle="--", label="median")

    ax.axvline((series / 1e9).quantile(0.25), color="k", linestyle="--", label="25pct")

    ax.axvline((series / 1e9).quantile(0.75), color="k", linestyle="--", label="75pct")

    ax.legend()
    ax.set_xlabel(key_to_plot.replace("_", " ").title())


def cumulative_orders_side(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )
    df["norders"] = 1

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side]
            .groupby(["date", "timestep"])["norders"]
            .count()
        )
        mean = tmp_df.groupby("timestep").mean().cumsum()
        pct5 = tmp_df.groupby("timestep").quantile(0.05).cumsum()
        pct95 = tmp_df.groupby("timestep").quantile(0.95).cumsum()
        ##
        ax.plot(
            mean.index.values,
            mean.values,
            color=color,
            label="Cumulative posted n-orders {}".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="pct5-95 enveloppe posted n-orders {}".format(name),
        )
    ax.legend()
    ax.set_xlabel("Cumulative n-orders")


def delete_count(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )
    df["count"] = 1

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side].groupby(["date", "timestep"])["count"].sum()
        )
        mean = tmp_df.groupby("timestep").mean().cumsum()
        pct5 = tmp_df.groupby("timestep").quantile(0.05).cumsum()
        pct95 = tmp_df.groupby("timestep").quantile(0.95).cumsum()
        ##
        ax.plot(
            mean.index.values,
            mean.values,
            color=color,
            label="Count cancel orders {}".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="pct5-95 enveloppe count cancel orders {}".format(name),
        )
    ax.legend()
    ax.set_xlabel("N-cancel orders")


def cum_delete_volume(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side].groupby(["date", "timestep"])["SIZE"].sum()
        )
        mean = tmp_df.groupby("timestep").mean().cumsum()
        pct5 = tmp_df.groupby("timestep").quantile(0.05).cumsum()
        pct95 = tmp_df.groupby("timestep").quantile(0.95).cumsum()
        ##
        ax.plot(
            mean.index.values,
            mean.values,
            color=color,
            label="Cumulative cancel volume {}".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="pct5-95 enveloppe cancel volume {}".format(name),
        )
    ax.legend()
    ax.set_xlabel("Cumulative volume cancel")


def delete_volume(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side].groupby(["date", "timestep"])["SIZE"].sum()
        )
        mean = tmp_df.groupby("timestep").mean()
        pct5 = tmp_df.groupby("timestep").quantile(0.05)
        pct95 = tmp_df.groupby("timestep").quantile(0.95)
        ##
        ax.scatter(
            mean.index.values,
            mean.values,
            color=color,
            s=5,
            label="Mean cancel volume {}".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="pct5-95 enveloppe cancel volume {}".format(name),
        )
    if "mean-volume cancel" in config.STYLIZED_CONFIG["ylims"]:
        ax.set_ylim(*config.STYLIZED_CONFIG["ylims"]["mean-volume cancel"])
    ax.legend()
    ax.set_xlabel("Mean volume cancel")


def cumulative_volume(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side].groupby(["date", "timestep"])["SIZE"].sum()
        )
        mean = tmp_df.groupby("timestep").mean().cumsum()
        pct5 = tmp_df.groupby("timestep").quantile(0.05).cumsum()
        pct95 = tmp_df.groupby("timestep").quantile(0.95).cumsum()
        ##
        ax.plot(
            mean.index.values,
            mean.values,
            color=color,
            label="Cumulative posted volume {}".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="pct5-95 enveloppe posted volume {}".format(name),
        )
    ax.legend()
    ax.set_xlabel("Cumulative volume orders")


def visualize_profile_volume_posted(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    # one minute (full-quantity sum) here!
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side].groupby(["date", "timestep"])["SIZE"].sum()
        )

        mean = tmp_df.groupby("timestep").mean()
        pct5 = tmp_df.groupby("timestep").quantile(0.05)
        pct95 = tmp_df.groupby("timestep").quantile(0.95)
        ##
        ax.scatter(
            mean.index.values,
            mean.values,
            s=5,
            color=color,
            label="{} volume".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="{} pct5-95 enveloppe".format(name),
        )

    if "mean-volume limit" in config.STYLIZED_CONFIG["ylims"]:
        ax.set_ylim(*config.STYLIZED_CONFIG["ylims"]["mean-volume limit"])
    ax.legend()
    ax.set_xlabel("Posted orders")


def visualize_profile_depth_posted(df, ax, timestep_size_ns=60 * 1e9):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )

    for side, name, color in [(Side.ASK, "ASK", "orange"), (Side.BID, "BUY", "blue")]:
        tmp_df = (
            df[df["BUY_SELL_FLAG"] == side]
            .groupby(["date", "timestep"])["depth"]
            .mean()
        )

        mean = tmp_df.groupby("timestep").mean()
        pct5 = tmp_df.groupby("timestep").quantile(0.05)
        pct95 = tmp_df.groupby("timestep").quantile(0.95)
        ##
        ax.scatter(
            mean.index.values,
            mean.values,
            s=5,
            color=color,
            label="{} order depth".format(name),
        )
        ##
        ax.fill_between(
            pct5.index.values,
            pct5.values,
            pct95.values,
            alpha=0.2,
            color=color,
            label="{} pct5-95 enveloppe".format(name),
        )
        if "mean-depth posted" in config.STYLIZED_CONFIG["ylims"]:
            ax.set_ylim(*config.STYLIZED_CONFIG["ylims"]["mean-depth posted"])
    ax.legend()
    ax.set_xlabel("Depth orders")
    ##
    # ax.scatter( df.index.values, df.values, s=5 )


def visualize_profile_volume_5(
    df, ax, timestep_size_ns=60 * 1e9, nlevels=5, aggregation_key="date"
):
    df = df.copy()
    df = df.groupby([aggregation_key]).apply(
        uniformize_time_minute, timecol="time", timestep_size_ns=timestep_size_ns
    )
    df = df.drop([aggregation_key], axis=1)
    mean = df.groupby("timestep").mean()
    pct5 = df.groupby("timestep").quantile(0.05)
    pct95 = df.groupby("timestep").quantile(0.95)
    ##
    ax.scatter(
        mean.index.values,
        mean[f"volume_{nlevels}_bids"].values,
        s=5,
        color="blue",
        label="Demand",
    )
    ax.scatter(
        mean.index.values,
        mean[f"volume_{nlevels}_asks"].values,
        s=5,
        color="orange",
        label="Supply",
    )
    #
    ax.fill_between(
        pct5.index.values,
        pct5[f"volume_{nlevels}_bids"].values,
        pct95[f"volume_{nlevels}_bids"].values,
        alpha=0.2,
        color="blue",
        label="Demand pct5-95 enveloppe",
    )
    ax.fill_between(
        pct5.index.values,
        pct5[f"volume_{nlevels}_asks"].values,
        pct95[f"volume_{nlevels}_asks"].values,
        alpha=0.2,
        color="orange",
        label="Supply pct5-95 enveloppe",
    )
    ax.legend()


def visualize_spread(df, ax, timestep_size_ns=60 * 1e9, aggregation_key="date"):
    df = df.copy()
    df = df.groupby([aggregation_key]).apply(
        uniformize_time_minute, timecol="time", timestep_size_ns=timestep_size_ns
    )
    df = df.drop([aggregation_key], axis=1)
    mean = df.groupby("timestep").mean()
    pct5 = df.groupby("timestep").quantile(0.05)
    pct95 = df.groupby("timestep").quantile(0.95)
    ##
    ax.scatter(
        mean.index.values,
        mean[f"spread"].values,
        s=5,
        color="green",
        label="mean spread",
    )
    ax.fill_between(
        pct5.index.values,
        pct5[f"spread"].values,
        pct95[f"spread"].values,
        alpha=0.2,
        color="green",
        label="pct5-95 enveloppe spread",
    )
    if "spread" in config.STYLIZED_CONFIG["ylims"]:
        ax.set_ylim(*config.STYLIZED_CONFIG["ylims"]["spread"])
    ax.legend()


def visualize_profile_volume_executed(
    df,
    ax,
    timestep_size_ns=60 * 1e9,
    label_mean="Volume",
    pct_label="pct5-95 enveloppe",
):
    df = df.copy()
    df["timestamp"] = df["timestamp"].apply(lambda x: x - ns_date(x))
    df["timestep"] = df["timestamp"].apply(
        lambda x: timestep_size_ns * int(x / timestep_size_ns)
    )
    df = df.groupby(["date", "timestep"])["SIZE"].sum()
    mean = df.groupby("timestep").mean()
    pct5 = df.groupby("timestep").quantile(0.05)
    pct95 = df.groupby("timestep").quantile(0.95)
    ##
    ax.scatter(
        mean.index.values, mean.values, s=5, label=label_mean  # "mean executed volume"
    )
    ##
    ax.fill_between(
        pct5.index.values,
        pct5.values,
        pct95.values,
        alpha=0.2,
        color="blue",
        label=pct_label,  # "pct5-95 enveloppe executed volume"
    )

    if "mean-volume exec" in config.STYLIZED_CONFIG["ylims"]:
        ax.set_ylim(*config.STYLIZED_CONFIG["ylims"]["mean-volume exec"])
    ax.legend()
    ax.set_xlabel("Volume executed")


def finalize_series(ax, start_time="10:00:00", end_time="15:15:00"):
    time_mesh = np.arange(str_to_ns(start_time), str_to_ns(end_time), 1e9 * 60 * 15)
    ax.set_xticks(time_mesh)
    ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
    ax.tick_params(axis="x", rotation=60)

    ax.set_xlim(str_to_ns(start_time), str_to_ns(end_time))

    ax.grid()
    return ax


def stylized_facts(
    dates_and_seeds,
    worldagent_version,
    start_time="09:30:00",
    end_time="15:15:00",
    gan_model_epoch=None,
    synthetic_path: str = None,
    report_dir: str = None,
):
    """single_seed_for_day : avoid to use multiple synthetic data for the same day"""
    ### setup of font
    config.setup_font(plt)
    ticker = config.TICKER
    dates_and_seeds = make_unique_dates_and_seeds(dates_and_seeds)

    if report_dir is None:
        report_dir = config.REPORTS_PATH + "stylzed_facts/"
    report_dir_raw = report_dir + "raw/"
    os.makedirs(report_dir_raw, exist_ok=True)
    if synthetic_path is None:
        synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version

    l3_data_path = config.L3_DATA_PATH
    input_dates = set([x[0] for x in dates_and_seeds])
    dates = [
        x
        for x in os.listdir(l3_data_path)
        if os.path.exists(l3_data_path + f"{x}/{ticker}.pickle")
    ]
    print("dates: ", dates)
    assert (
        len(set(input_dates) - set(dates)) == 0
    ), "Some generated dates are not in the historical ones"
    dates = input_dates

    data_dict_real = {}
    for d in dates:
        with open(l3_data_path + f"{d}/{ticker}.pickle", "rb") as handle:
            result_dict = pickle.load(handle)
            data_dict_real[d] = result_dict["data"]

    for k, v in data_dict_real.items():
        data_dict_real[k] = restrict_data_mkt_hours(v, start_time, end_time)

    ##### processing synthetic data #####
    data_dict_synthetic = {}

    for d, s in dates_and_seeds:
        with open(
            f"{synthetic_path}/{ticker}/{d}_seed{s}_{gan_model_epoch}.pickle", "rb"
        ) as handle:
            result_dict = pickle.load(handle)
            data_dict_synthetic[d] = result_dict["data"]

    for k, v in data_dict_synthetic.items():
        data_dict_synthetic[k] = restrict_data_mkt_hours(v, start_time, end_time)

    #########################
    ## report and plotting ##
    #########################
    template = tex.get_template_base(author=config.AUTHOR)
    template = tex.template_insert_title(
        template, f"GAN World Agent {worldagent_version} experiments - stylized facts"
    )
    body = ""

    share_y_axes = True
    ## parameters
    param_list = [
        f"world agent version: { tex.str_sanitize(worldagent_version)}",
        f"dates and seeds: {dates_and_seeds}",
        f"ticker: {ticker}",
        f"Epoch Number: {gan_model_epoch}",
    ]
    body += tex.sectionify(f"Parameters", tex.itemize(param_list), depth=1)

    #### time to first fill
    if "time-to-first-fill" in config.STYLIZED_CONFIG["plots"]:

        orders_real = apply_dict(data_dict_real, fill_speed)
        orders_real = concatenate_dict_df(orders_real, "date")
        orders_synthetic = apply_dict(data_dict_synthetic, fill_speed)
        orders_synthetic = concatenate_dict_df(orders_synthetic, "date")

        body_d = ""
        depths = (
            [0, 1, 2, 3]
            if "full-time-to-first-fill" in config.STYLIZED_CONFIG["plots"]
            else [0]
        )
        for depth in depths:
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)
            visualize_fill_time(
                orders_real,
                ax[0],
                depth=depth,
                level=None if config.TIME_TO_FILL_CANCEL_KEY != "level" else depth,
            )
            ax[0].set_title("Real Data")
            visualize_fill_time(
                orders_synthetic,
                ax[1],
                depth=depth,
                level=None if config.TIME_TO_FILL_CANCEL_KEY != "level" else depth,
            )
            ax[1].set_title("Synthetic Data")

            body_d += tex.sectionify(
                f"Time to first fill - "
                + (
                    f"depth {depth}"
                    if config.TIME_TO_FILL_CANCEL_KEY != "level"
                    else f"level: {depth +1}"
                ),
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(
            f"Time to first fill analysis",
            body_d,
            depth=1,
        )

    if "time-to-cancel-fill" in config.STYLIZED_CONFIG["plots"]:
        orders_real_ca = apply_dict(data_dict_real, cancel_speed)
        orders_real_ca = concatenate_dict_df(orders_real_ca, "date")
        orders_synthetic_ca = apply_dict(data_dict_synthetic, cancel_speed)
        orders_synthetic_ca = concatenate_dict_df(orders_synthetic_ca, "date")
        body_d = ""
        depths = (
            [0, 1, 2, 5, 10]
            if "full-time-to-cancel-fill" in config.STYLIZED_CONFIG["plots"]
            else [0]
        )
        for depth in depths:
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)
            visualize_fill_time(
                orders_real_ca,
                ax[0],
                depth=depth,
                key_to_plot="times_to_first_cancel",
                level=None if config.TIME_TO_FILL_CANCEL_KEY != "level" else depth,
            )
            ax[0].set_title("Real Data")
            visualize_fill_time(
                orders_synthetic_ca,
                ax[1],
                depth=depth,
                key_to_plot="times_to_first_cancel",
                level=None if config.TIME_TO_FILL_CANCEL_KEY != "level" else depth,
            )
            ax[1].set_title("Synthetic Data")

            body_d += tex.sectionify(
                f"Time to first cancel - "
                + (
                    f"depth {depth}"
                    if config.TIME_TO_FILL_CANCEL_KEY != "level"
                    else f"level: {depth +1}"
                ),
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(
            f"Time to first cancel analysis",
            body_d,
            depth=1,
        )

    #### orderbook qty on first levels
    if "qty-on-levels" in config.STYLIZED_CONFIG["plots"]:
        level_volumes_real = apply_dict(data_dict_real, level_volumes)
        level_volumes_real = concatenate_dict_df(level_volumes_real, "date")
        level_volumes_synthetic = apply_dict(data_dict_synthetic, level_volumes)
        level_volumes_synthetic = concatenate_dict_df(level_volumes_synthetic, "date")
        body_d = ""
        for nlevels in [1, 2, 5, 10, 20, 50]:
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)

            visualize_profile_volume_5(
                level_volumes_real,
                ax[0],
                timestep_size_ns=1 * 60 * 1e9,
                nlevels=nlevels,
            )
            ax[0].set_title("Real Data")
            finalize_series(ax[0], start_time, end_time)

            visualize_profile_volume_5(
                level_volumes_synthetic,
                ax[1],
                timestep_size_ns=1 * 60 * 1e9,
                nlevels=nlevels,
            )
            ax[1].set_title("Synthetic Data")
            finalize_series(ax[1], start_time, end_time)

            fig.suptitle(f"First nlevels = {nlevels}", fontsize=20)
            body_d += tex.sectionify(
                f"Orderbook qty first {nlevels} levels",
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(
            f"Orderbook qty on first levels",
            body_d,
            depth=1,
        )

    #### -----------            Range Volumes           ------------ ####
    if "qty-between-levels" in config.STYLIZED_CONFIG["plots"]:
        vol_ranges = [(0, 5), (5, 10), (10, 20), (20, 50)]
        range_level_volumes_real = apply_dict(data_dict_real, range_level_volumes)
        range_level_volumes_real = concatenate_dict_df(range_level_volumes_real, "date")
        range_level_volumes_synthetic = apply_dict(
            data_dict_synthetic, range_level_volumes
        )
        range_level_volumes_synthetic = concatenate_dict_df(
            range_level_volumes_synthetic, "date"
        )

        body_range = ""
        for s_lv, e_lv in vol_ranges:
            key_name = f"{s_lv}_{e_lv}"
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)

            visualize_profile_volume_5(
                range_level_volumes_real,
                ax[0],
                timestep_size_ns=1 * 60 * 1e9,
                nlevels=key_name,
            )
            ax[0].set_title("Real Data")
            finalize_series(ax[0], start_time, end_time)

            visualize_profile_volume_5(
                range_level_volumes_synthetic,
                ax[1],
                timestep_size_ns=1 * 60 * 1e9,
                nlevels=key_name,
            )
            ax[1].set_title("Synthetic Data")
            finalize_series(ax[1], start_time, end_time)

            fig.suptitle(f"Qty in [{s_lv}, {e_lv}] level", fontsize=20)
            body_range += tex.sectionify(
                f"Orderbook qty between {s_lv} and {e_lv} level",
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(
            f"Orderbook range-qty on first levels",
            body_range,
            depth=1,
        )

    #### -----------            Limit orders           ------------- ###
    if "limit-orders" in config.STYLIZED_CONFIG["plots"]:
        add_orders_real = apply_dict(data_dict_real, add_orders)
        add_orders_real = concatenate_dict_df(add_orders_real, "date")
        add_orders_synthetic = apply_dict(data_dict_synthetic, add_orders)
        add_orders_synthetic = concatenate_dict_df(add_orders_synthetic, "date")

        body_lo = ""
        for section_function, name_function in [
            (visualize_profile_volume_posted, "Mean Volume of limit orders"),
            (cumulative_volume, "Cumulative posted profile"),
            (cumulative_orders_side, "Cumulative n-limit orders"),
            (visualize_profile_depth_posted, "Mean depth of posted profile"),
        ]:

            ### Limit orders  ####
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)
            section_function(add_orders_real, ax[0], timestep_size_ns=1 * 60 * 1e9)
            ax[0].set_title("Real Data")
            finalize_series(ax[0], start_time, end_time)

            section_function(add_orders_synthetic, ax[1], timestep_size_ns=1 * 60 * 1e9)
            ax[1].set_title("Synthetic Data")
            finalize_series(ax[1], start_time, end_time)

            body_lo += tex.sectionify(
                name_function,
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(f"Limit-orders Analysis.", body_lo, depth=1)

    #### -----------            Exec orders           ------------- ###
    if "exec-orders" in config.STYLIZED_CONFIG["plots"]:
        market_orders_real = apply_dict(data_dict_real, market_orders)
        market_orders_real = concatenate_dict_df(market_orders_real, "date")
        market_orders_synthetic = apply_dict(data_dict_synthetic, market_orders)
        market_orders_synthetic = concatenate_dict_df(market_orders_synthetic, "date")

        body_exec = ""
        for section_function, name_function in [
            (visualize_profile_volume_executed, "Mean Volume executed profile"),
            (cumulative_orders_side, "Cumulative number of exec profile"),
            (cumulative_volume, "Cumulative volume exec profile"),
        ]:
            ### exec orders  ####
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)
            section_function(market_orders_real, ax[0], timestep_size_ns=1 * 60 * 1e9)
            ax[0].set_title("Real Data")
            finalize_series(ax[0], start_time, end_time)

            section_function(
                market_orders_synthetic, ax[1], timestep_size_ns=1 * 60 * 1e9
            )
            ax[1].set_title("Synthetic Data")
            finalize_series(ax[1], start_time, end_time)

            body_exec += tex.sectionify(
                name_function,
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(f"Execution Analysis.", body_exec, depth=1)

    #### -----------            delete orders           ------------- ###
    if "cancel-orders" in config.STYLIZED_CONFIG["plots"]:
        #####
        cancel_real = apply_dict(data_dict_real, get_cancel_orders)
        cancel_real = concatenate_dict_df(cancel_real, "date")
        cancel_synthetic = apply_dict(data_dict_synthetic, get_cancel_orders)
        cancel_synthetic = concatenate_dict_df(cancel_synthetic, "date")

        body_delete = ""
        for section_function, name_function in [
            (delete_count, "Cumulative number of Cancel"),
            (cum_delete_volume, "Cumulative volume of Cancel"),
            (delete_volume, "Mean Volume of Cancel"),
            (visualize_profile_depth_posted, "Mean Depth of Cancel"),
        ]:

            ### delete orders  ####
            fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)
            section_function(cancel_real, ax[0], timestep_size_ns=1 * 60 * 1e9)
            ax[0].set_title("Real Data")
            finalize_series(ax[0], start_time, end_time)

            section_function(cancel_synthetic, ax[1], timestep_size_ns=1 * 60 * 1e9)
            ax[1].set_title("Synthetic Data")
            finalize_series(ax[1], start_time, end_time)

            body_delete += tex.sectionify(
                name_function,
                tex.figure_code(fig, basepath=report_dir_raw),
                depth=2,
            )
        body += tex.sectionify(f"Cancel Analysis.", body_delete, depth=1)

    if "spread" in config.STYLIZED_CONFIG["plots"]:
        spread_real = apply_dict(data_dict_real, spread)
        spread_real = concatenate_dict_df(spread_real, "date")
        spread_synthetic = apply_dict(data_dict_synthetic, spread)
        spread_synthetic = concatenate_dict_df(spread_synthetic, "date")
        fig, ax = plt.subplots(ncols=2, figsize=(2 * 12, 9), sharey=share_y_axes)

        visualize_spread(spread_real, ax[0], timestep_size_ns=1 * 60 * 1e9)
        ax[0].set_title("Real Data")
        finalize_series(ax[0], start_time, end_time)

        visualize_spread(spread_synthetic, ax[1], timestep_size_ns=1 * 60 * 1e9)
        ax[1].set_title("Synthetic Data")
        finalize_series(ax[1], start_time, end_time)

        fig.suptitle(f"Spread", fontsize=20)
        body += tex.sectionify(
            f"Spread",
            tex.figure_code(fig, basepath=report_dir_raw),
            depth=1,
        )

    #### generated-timeseries ####
    if "time-series" in config.STYLIZED_CONFIG["plots"]:
        time_series_body = ""
        fig, ax = plt.subplots(figsize=(15, 8))
        for k, v in data_dict_synthetic.items():
            wa_l1mid = uniformize_time_minute(L1_to_mid(v["L1"]))
            wa_l1mid["mid"] = wa_l1mid["mid"] / wa_l1mid.iloc[0]["mid"]
            if len(set(wa_l1mid["mid"].values[-60:])) == 1:
                continue
            if wa_l1mid["mid"].max() > 1.30 or wa_l1mid["mid"].min() < 0.8:
                continue
            plt.plot(
                wa_l1mid.index, wa_l1mid["mid"].values, alpha=0.5, label=k
            )  # plot all the res midprices
            # plt.plot(wa_l1mid.index, wa_l1mid["best_bid"].values, color="g", alpha=0.5, label="bid_" + k)  # plot all the res midprices
            # plt.plot(wa_l1mid.index, wa_l1mid["best_ask"].values, color="r", alpha=0.5, label="ask_" + k)  # plot all the res midprices

        time_mesh = np.arange(str_to_ns(start_time), str_to_ns(end_time), 1e9 * 60 * 15)
        ax.set_xticks(time_mesh)
        ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
        ax.tick_params(axis="x", rotation=60)
        # ax.legend()
        ax.set_xlim(str_to_ns(start_time), str_to_ns(end_time))
        ax.grid()
        ax.set_title(f"Mid-prices of world-agent {ticker}")
        ax.set_xlabel("Time (sec)")
        ax.set_ylabel("Mid-price (cents)")

        if "time-series limit" in config.STYLIZED_CONFIG["ylims"]:
            ax.set_ylim(*config.STYLIZED_CONFIG["ylims"]["time-series limit"])

        time_series_body += tex.figure_code(fig, basepath=report_dir_raw)
        body += tex.sectionify(f"Time-series plots.", time_series_body, depth=1)

    template = tex.template_insert_body(template, body)

    filename = f"wa_experiment_{ticker}_agentV_{worldagent_version}_{gan_model_epoch}_stylized.tex"
    tex.write_file(template, report_dir_raw + filename)
    tex.compile_tex(report_dir_raw + filename, output_directory=report_dir_raw)
    extract_pdf(report_dir_raw, report_dir, filename.replace(".tex", ".pdf"))


def diversity(
    dates_and_seeds,
    worldagent_version,
    start_time="09:30:00",
    end_time="15:15:00",
    gan_model_epoch=None,
    ylim=None,
):
    #########################
    ## report and plotting ##
    #########################
    ticker = config.TICKER
    template = tex.get_template_base(author=config.AUTHOR)
    template = tex.template_insert_title(
        template, f"GAN World Agent {worldagent_version} experiments - diversity"
    )
    body = ""

    report_dir = config.REPORTS_PATH + "diversity_report/"
    report_dir_raw = report_dir + "raw/"
    os.makedirs(report_dir_raw, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    #########################
    ticker = config.TICKER
    template = tex.get_template_base(author=config.AUTHOR)
    template = tex.template_insert_title(
        template, f"GAN World Agent {worldagent_version} experiments - diversity"
    )
    body = ""

    report_dir = config.REPORTS_PATH + "diversity_report/"
    report_dir_raw = report_dir + "raw/"
    os.makedirs(report_dir_raw, exist_ok=True)
    synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version
    body_1 = ""

    in_dates = set([x[0] for x in dates_and_seeds])
    for d in in_dates:
        body_d = ""
        ##### processing synthetic data #####
        data_dict_synthetic = {}

        for seed in set([x[1] for x in dates_and_seeds if x[0] == d]):
            with open(
                f"{synthetic_path}/{ticker}/{d}_seed{seed}_{gan_model_epoch}.pickle",
                "rb",
            ) as handle:
                result_dict = pickle.load(handle)
                data_dict_synthetic[seed] = result_dict["data"]

        for k, v in data_dict_synthetic.items():
            data_dict_synthetic[k] = restrict_data_mkt_hours(
                v, start_time=start_time, end_time=end_time
            )

        fig, ax = plt.subplots(figsize=(15, 8))
        for k, v in data_dict_synthetic.items():
            wa_l1mid = uniformize_time_minute(L1_to_mid(v["L1"]))
            plt.plot(wa_l1mid.index, wa_l1mid["mid"].values, alpha=0.5, label=k)

        time_mesh = np.arange(str_to_ns(start_time), str_to_ns(end_time), 1e9 * 60 * 15)
        ax.set_xticks(time_mesh)
        ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
        ax.tick_params(axis="x", rotation=60)
        ax.legend()
        ax.set_xlim(str_to_ns("09:30:00"), str_to_ns(end_time))
        ax.grid()
        ax.set_title(f"Mid-prices of world-agent {ticker} - date {d}")
        ax.set_xlabel("Time (sec)")
        ax.set_ylabel("Mid-price (cents)")
        if ylim is not None:
            ax.set_ylim(*ylim)

        body_d += tex.figure_code(fig, basepath=report_dir_raw)
        body_1 += tex.sectionify(f"Plots for date {d}", body_d, depth=2)

    body += tex.sectionify(
        f"World agent plots by date and seeds",
        body_1,
        depth=1,
    )

    template = tex.template_insert_body(template, body)

    filename = f"wa_experiment_{ticker}_agentV_{worldagent_version}_{gan_model_epoch}_diversity.tex"
    tex.write_file(template, report_dir_raw + filename)
    tex.compile_tex(report_dir_raw + filename, output_directory=report_dir_raw)
    extract_pdf(report_dir_raw, report_dir, filename.replace(".tex", ".pdf"))

def load_real_and_gen(
    dates_and_seeds,
    worldagent_version,
    start_time="09:30:00",
    end_time="15:15:00",
    gan_model_epoch=None,
    real_path: str = None,
    synthetic_path: str = None,
    ticker:str = None,
):
    """single_seed_for_day : avoid to use multiple synthetic data for the same day"""
    ### setup of font
    config.setup_font(plt)
    if ticker is None:
        ticker = config.TICKER

    dates_and_seeds = make_unique_dates_and_seeds(dates_and_seeds)

    if synthetic_path is None:
        synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version

    if real_path is None: 
        real_path = config.L3_DATA_PATH
    input_dates = set([x[0] for x in dates_and_seeds])
    dates = [
        x
        for x in os.listdir(real_path)
        if os.path.exists(real_path + f"{x}/{ticker}.pickle")
    ]
    print("dates: ", dates)
    assert (
        len(set(input_dates) - set(dates)) == 0
    ), "Some generated dates are not in the historical ones"
    dates = input_dates

    data_dict_real = {}
    for d in dates:
        with open(real_path + f"{d}/{ticker}.pickle", "rb") as handle:
            result_dict = pickle.load(handle)
            data_dict_real[d] = result_dict["data"]

    for k, v in data_dict_real.items():
        data_dict_real[k] = restrict_data_mkt_hours(v, start_time, end_time)

    ##### processing synthetic data #####
    data_dict_synthetic = {}

    for d, s in dates_and_seeds:
        with open(
            f"{synthetic_path}/{ticker}/{d}_seed{s}_{gan_model_epoch}.pickle", "rb"
        ) as handle:
            result_dict = pickle.load(handle)
            data_dict_synthetic[d] = result_dict["data"]

    for k, v in data_dict_synthetic.items():
        data_dict_synthetic[k] = restrict_data_mkt_hours(v, start_time, end_time)

    return data_dict_real, data_dict_synthetic





####################################
if __name__ == "__main__":
    # all available dates
    all_dates = [
        "20210119",
        "20210111",
        "20210120",
        "20210106",
        "20210115",
        "20210122",
        "20210104",
        "20210113",
        "20210108",
        "20210121",
        "20210112",
        "20210107",
        "20210105",
        "20210114",
    ]

    tickers_to_best_models = {"AVXL": 15, "CNR": 34}

    num_cpus = 3
    end_time = "15:15:00"
    generate_data = False
    run_diversity = False
    run_stylized = False
    run_impact = False

    worldagent_version = ["6b", "gan-v2_4", "rmsc03"][
        1
    ]  # select one version to test from this list
    ticker = "AVXL"
    gan_model_epoch = tickers_to_best_models[ticker]

    seeds = [476, 334, 271, 111, 384, 430, 139, 394, 347, 430, 309, 208, 55, 490]
    dates = all_dates
    dates_and_seeds = list(zip(dates, seeds))

    setup_ticker(ticker)
    print("TICKER", ticker, "WORLDAGENT_VERSION", worldagent_version)
    ### Ticker setup ends ###

    if generate_data:
        print("Generation...", dates_and_seeds)
        # generate synthetic data
        gsd.generate_synthetic_data(
            dates_and_seeds,
            worldagent_version=worldagent_version,
            num_cpus=num_cpus,
            end_time=end_time,
            gan_model_epoch=gan_model_epoch,
        )

    if run_diversity:
        print("Run diversity..,", dates_and_seeds)
        # create diversity report
        diversity(
            dates_and_seeds,
            worldagent_version=worldagent_version,
            end_time=end_time,
            gan_model_epoch=gan_model_epoch,
        )

    if run_stylized:
        print("Run stylized...", dates_and_seeds)
        # create stylized facts report
        stylized_facts(
            dates_and_seeds,
            worldagent_version=worldagent_version,
            gan_model_epoch=gan_model_epoch,
        )

    if run_impact:
        # the impact is analyzed on just one day (for now)
        single_date = dates_and_seeds[0][
            0
        ]  # also a random date is okay, to compute the impact
        end_time = "13:00:00"
        # a set of random seeds for the impact
        seeds = [
            100,
            75,
            34,
            101,
            1,
            77,
            3,
            5,
            15,
            105,
            230,
            1005,
            76,
            32,
            11,
            71,
            26,
            18,
            42,
            19,
            99,
            78,
        ]
        perturbation_pct_sizes = np.asarray([0.1, 0.2, 0.5])
        gsd.generate_pertubated_synthetic_data(
            single_date,
            seeds,
            worldagent_version=worldagent_version,
            num_cpus=num_cpus,
            end_time=end_time,
            gan_model_epoch=gan_model_epoch,
            perturbation_pct_sizes=perturbation_pct_sizes,
        )
        impact_comparison.pertubation_report(
            single_date,
            seeds,
            worldagent_version=worldagent_version,
            end_time=end_time,
            gan_model_epoch=gan_model_epoch,
            perturbation_pct_sizes=perturbation_pct_sizes,
        )

