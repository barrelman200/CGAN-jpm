import os
import pickle
from copy import deepcopy
import pandas as pd
import datetime as dt
import numpy as np
from p_tqdm import p_map
from abides_markets.orders import Side

from abides_core import abides

from abides_markets.configs import config_worldagent_mrinit
import abides_markets.utils.itch_to_stream as mr
from abides_core.utils import (
    ns_date,
    parse_logs_df,
    str_to_ns,
)
from scripts.ganworldagent import config


def uniformize_time_minute(df, timecol="time"):
    grp = df.groupby(
        df[timecol].apply(lambda x: (60 * 1e9) * int((x - ns_date(x)) / (60 * 1e9))),
    )
    sub = grp.first()
    sub.index.name = "timestep"
    sub = sub.reindex([(60 * 1e9) * k for k in range(570, 960)]).ffill()
    return sub


def date_to_datefolder(string):
    return "".join(string.split("-"))


def run_perturbed(
    mr_stream,
    date,
    end_time,
    start_time_worldagent,
    worldagent_version,
    model_filename,
    end_time_mr,
    seed,
    perturbation_side,
    perturbation_type,
    perturbation_start,
    perturbation_end,
    perturbation_time_period,
    perturbation_qty,
    cross_trades,
    start_time,
    gan_model_epoch,
):
    mr_stream = deepcopy(mr_stream)
    config_state = config_worldagent_mrinit.build_config(
        historical_date=date,
        end_time=end_time,
        ##
        start_time_worldagent=start_time_worldagent,
        worldagent_version=worldagent_version,
        action_frequency=2 * 1e9,
        init_action_list=[],
        stream_mr=mr_stream,
        end_time_mr=end_time_mr,
        seed=seed,  # 2,
        ##
        perturbation_agent=True,
        perturbation_side=perturbation_side,
        perturbation_type=perturbation_type,
        perturbation_start=perturbation_start,
        perturbation_end=perturbation_end,
        perturbation_time_period=perturbation_time_period,
        perturbation_total_qty=perturbation_qty,
        gan_model_epoch=gan_model_epoch,
    )
    end_state = abides.run(config_state)

    logs = parse_logs_df(end_state)
    exec_LOs = logs[
        (logs.agent_id == 2)
        & (logs.EventType == "OrderExecutedMsg")
        & (-logs.limit_price.isnull())
    ]
    cum_LOs = exec_LOs[["EventTime", "quantity"]].copy()
    cum_LOs["quantity"] = cum_LOs["quantity"].cumsum() / perturbation_qty
    cum_LOs["EventTime"] = cum_LOs["EventTime"].apply(lambda x: x - ns_date(x))
    cum_LOs = uniformize_time_minute(cum_LOs, timecol="EventTime")
    cum_LOs["quantity"] = cum_LOs["quantity"].fillna(0)

    structure = structure_data_from_synthetic_sim(
        end_state,
        cross_trades[date],
        start_time,
        date,
        seed,
        worldagent_version,
        start_time_worldagent,
        end_time,
        cum_LOs,
        perturbation_qty,
    )
    return structure


def structure_data_from_synthetic_sim(
    end_state,
    cross_trades,
    start_time,
    date,
    seed,
    worldagent_version,
    start_time_worldagent,
    end_time_simulation,
    cum_LOs=None,
    perturbation_qty=None,
):
    book = end_state["agents"][0].order_books["ABM"]
    structure = {
        "metadata": {
            "type": "worldagent_mrinit",
            "worldagent_version": worldagent_version,
            "end_time_simulation": end_time_simulation,
            "pertubated": cum_LOs is not None,
            "start_time_worldagent": start_time_worldagent,
            "generation_date": dt.date.today(),
            "mrinit_date": date,
            "seed": seed,
            "generation_code_sha": os.popen("git rev-parse HEAD").read().split("\n")[0],
        },
        "data": {
            "original_L3": mr.formatting(book.get_l3_itch()),
            "stream": mr.itch_to_stream(
                book.get_l3_itch(), cross_trades=cross_trades, date=date
            ),
            "L1": book.get_L1_snapshots(),
            "L2": book.get_L2_snapshots(nlevels=20),
            "exec": pd.DataFrame(
                book.buy_transactions + book.sell_transactions, columns=["time", "qty"]
            ).sort_values(by="time"),
            "cancellation_queue_position": book.get_cancellation_queue_positions(),
            "cum_LOs": cum_LOs,
            "perturbation_qty": perturbation_qty,
        },
    }
    return structure


def compute_avg_qty_exec_window(
    ticker: str,
    dates: str,
    seeds: list,
    worldagent_version,
    perturbation_start,
    perturbation_end,
    gan_model_epoch,
):
    """compute the average qty executed in a given window for a given set of synthetic simulations"""

    synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version
    execs = {}
    for date in dates:
        for s in seeds:
            # Retrive data of worldagent without perturbation
            if date not in execs:
                execs[date] = []
            with open(
                f"{synthetic_path}/{ticker}/{date}_seed{s}_{gan_model_epoch}.pickle",
                "rb",
            ) as handle:
                result_dict = pickle.load(handle)
                execs[date] += [result_dict["data"]["exec"]]

    qty_exec_window = []
    for d, dfs in execs.items():
        qty_exec_window.append(
            [
                df[
                    df.time.apply(lambda x: x - ns_date(x)).between(
                        str_to_ns(perturbation_start), str_to_ns(perturbation_end)
                    )
                ].qty.sum()
                for df in dfs
            ]
        )
    avg_qty_exec_window = int(np.mean(qty_exec_window))
    return avg_qty_exec_window


def non_pertubated_data(
    date, seeds, worldagent_version, num_cpus, end_time, ticker, gan_model_epoch
):
    """check if non perturbated data exist, and in case generate new data (if needed)"""
    synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version
    seeds_to_generate = []
    for s in seeds:
        file_exists = os.path.exists(
            f"{synthetic_path}/{ticker}/{date}_seed{s}_{gan_model_epoch}.pickle"
        )
        if not file_exists:
            seeds_to_generate += [s]

    dates_and_seeds = [(date, s) for s in seeds_to_generate]
    if len(dates_and_seeds) > 0:
        generate_synthetic_data(
            dates_and_seeds,
            worldagent_version=worldagent_version,
            num_cpus=num_cpus,
            end_time=end_time,
            gan_model_epoch=gan_model_epoch,
        )


def generate_pertubated_synthetic_data(
    date: str,
    seeds: list,
    worldagent_version="gan",
    num_cpus=2,
    end_time="13:00:00",
    perturbation_pct_sizes=np.asarray([0.5]),
    pertubation_agents=["twap2"],
    gan_model_epoch=None,
):
    """dates_seeds_map : list<tuple> like [("20190101", 2), ("20190101", 3), ("20190109", 2)] which means that
    we are going to run 3 simulations with the given dates and related seeds
    """
    os.environ["NUMEXPR_MAX_THREADS"] = "26"
    ticker = config.TICKER
    start_time = "00:00:00"
    perturbation_time_period = "00:01:00"
    end_time_mr = "10:00:00"
    start_time_worldagent = end_time_mr
    perturbation_start = "10:30:00"
    perturbation_end = "11:00:00"

    save_data_path = config.SYNTHETIC_DATA_PATH + worldagent_version + "/pertubated"

    # check, and eventually build non-pertubated data
    non_pertubated_data(
        date, seeds, worldagent_version, num_cpus, end_time, ticker, gan_model_epoch
    )

    ##
    l3_data_path = config.L3_DATA_PATH
    dates = [x for x in os.listdir(l3_data_path) if not x == "replay"]
    indates = [date]  # for now we support just one date
    # NOTE: for debug purpose we use just a few dates
    assert (
        len(set(indates) - set(dates)) == 0
    ), "Some generated dates are not in the historical ones"
    dates = indates

    ### Load historical data first
    mr_streams = {}
    cross_trades = {}
    for d in dates:
        with open(l3_data_path + f"{d}/{ticker}.pickle", "rb") as handle:
            mr_streams[d] = pickle.load(handle)["data"]["stream"]["stream"]
            cross_trades[d] = None

    # compute the avg executed volume in the previous (plain) simulations, to compute the amount of pertubation required here
    avg_qty_exec_window = compute_avg_qty_exec_window(
        ticker,
        [date],
        seeds,
        worldagent_version,
        perturbation_start,
        perturbation_end,
        gan_model_epoch,
    )

    if not os.path.isdir(f"{save_data_path}/{ticker}"):
        os.makedirs(f"{save_data_path}/{ticker}")

    nseeds = len(seeds)
    sides = [Side.BID for _ in range(int(nseeds / 2))] + [
        Side.ASK for _ in range(nseeds - int(nseeds / 2))
    ]

    # generate synthetic pertubations
    for perturbation_type in pertubation_agents:
        for perturbation_pct_size in perturbation_pct_sizes:
            perturbation_qty = avg_qty_exec_window * perturbation_pct_size
            mr_stream = mr_streams[date_to_datefolder(d)]
            print(f"COMPUTE for perturbation qty: {perturbation_qty}")
            results_perturbed = p_map(
                lambda seed, perturbation_side: run_perturbed(
                    mr_stream,
                    date,
                    end_time,
                    start_time_worldagent,
                    worldagent_version,
                    None,
                    end_time_mr,
                    seed,
                    perturbation_side,
                    perturbation_type,
                    perturbation_start,
                    perturbation_end,
                    perturbation_time_period,
                    perturbation_qty,
                    cross_trades,
                    start_time,
                    gan_model_epoch,
                ),
                seeds,
                sides,
                num_cpus=num_cpus,
            )
            # TODO: save data during the computation, not at the end. This is slow!
            for i, (s) in enumerate(seeds):
                with open(
                    f"{save_data_path}/{ticker}/{date}_seed{s}_pct_size_{perturbation_pct_size}_agent_{perturbation_type}_{gan_model_epoch}.pickle",
                    "wb",
                ) as handle:
                    pickle.dump(results_perturbed[i], handle)


def generate_synthetic_data(
    date_seed_map: list,
    worldagent_version="gan",
    num_cpus=2,
    end_time="15:15:00",
    gan_model_epoch=None,
    save_data_path=None,
):
    """date_seed_map : list<tuple> like [("20190101", 2), ("20190101", 3), ("20190109", 2)] which means that
    we are going to run 3 simulations with the given dates and related seeds
    """
    os.environ["NUMEXPR_MAX_THREADS"] = "26"
    ticker = config.TICKER
    ##
    start_time = "00:00:00"
    end_time = end_time
    end_time_mr = "10:00:00"
    start_time_worldagent = end_time_mr
    ##

    indates = list(set([x[0] for x in date_seed_map]))
    ##
    if save_data_path is None:
        save_data_path = config.SYNTHETIC_DATA_PATH + worldagent_version
    ##
    l3_data_path = config.L3_DATA_PATH
    dates = [x for x in os.listdir(l3_data_path) if not x == "replay"]
    # NOTE: for debug purpose we use just a few dates
    assert (
        len(set(indates) - set(dates)) == 0
    ), "Some generated dates are not in the historical ones"
    dates = indates

    mr_streams = {}
    stream_dfs = {}
    cross_trades = {}
    for d in dates:
        with open(l3_data_path + f"{d}/{ticker}.pickle", "rb") as handle:
            mr_streams[d] = pickle.load(handle)["data"]["stream"]["stream"]
        cross_trades[d] = None

    def run_date_seed(date, seed):
        mr_stream = deepcopy(mr_streams[date])
        config_state = config_worldagent_mrinit.build_config(
            historical_date=date,
            end_time=end_time,
            ##
            start_time_worldagent=start_time_worldagent,
            worldagent_version=worldagent_version,
            init_action_list=[],
            stream_mr=mr_stream,
            end_time_mr=end_time_mr,
            seed=seed,
            gan_model_epoch=gan_model_epoch,
        )
        end_state = abides.run(config_state)
        structure = structure_data_from_synthetic_sim(
            end_state,
            cross_trades[date],
            start_time,
            date,
            seed,
            worldagent_version,
            start_time_worldagent,
            end_time,
        )
        return structure

    ####
    if not os.path.isdir(f"{save_data_path}/{ticker}"):
        os.makedirs(f"{save_data_path}/{ticker}")

    outputs = p_map(run_date_seed, *zip(*date_seed_map), num_cpus=num_cpus)
    for i, (d, s) in enumerate(date_seed_map):
        if outputs[i] != None:
            with open(
                f"{save_data_path}/{ticker}/{d}_seed{s}_{gan_model_epoch}.pickle", "wb"
            ) as handle:
                pickle.dump(outputs[i], handle)
