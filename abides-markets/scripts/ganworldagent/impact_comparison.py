from importlib import reload
import os
import pandas as pd
import pickle
from abides_core.utils import (
    ns_date,
    fmt_ts,
    str_to_ns,
)
from abides_markets.configs import config_worldagent_mrinit

reload(config_worldagent_mrinit)
from abides_markets.orders import Side

import numpy as np
from matplotlib import pyplot as plt


from scripts.ganworldagent import config, worldmodel_evaluation
from scripts.ganworldagent import generate_synthetic_data as gsd

import abides_core.py_latex.latex_lib as tex

os.environ["NUMEXPR_MAX_THREADS"] = "26"

###################


def date_to_datefolder(string):
    return "".join(string.split("-"))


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
    return df[["time", "mid"]]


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


def minute_steps_mid_difference_normalized(L1_1, L1_2, perturbation_side):
    perturbation_side = 1 if perturbation_side == Side.BID else -1
    mid_1 = uniformize_time_minute(L1_to_mid(L1_1))
    mid_2 = uniformize_time_minute(L1_to_mid(L1_2))
    df = mid_1.join(mid_2, lsuffix="_1", rsuffix="_2")
    df["mid_diff"] = perturbation_side * (df["mid_1"] - df["mid_2"]) / df["mid_2"]
    return df["mid_diff"]


def average_by_time(L1_diffs):
    df = pd.concat(L1_diffs)
    return df.groupby(df.index).mean()


def std_by_time(L1_diffs):
    df = pd.concat(L1_diffs)
    return df.groupby(df.index).std()


def quantile_by_time(L1_diffs, q):
    df = pd.concat(L1_diffs)
    return df.groupby(df.index).quantile(q=q)


def flatten_dict_list(d):
    l = []
    for k, v in d.items():
        l += v
    return l


def pertubation_report(
    in_date: str,
    seeds: list,
    worldagent_version="gan",
    end_time="13:00:00",
    perturbation_pct_sizes=np.asarray([0.5]),
    perturbation_type="twap2",
    gan_model_epoch=None,
):
    ticker = config.TICKER
    perturbation_time_period = "00:01:00"
    end_time = end_time
    end_time_mr = "10:00:00"
    perturbation_start = "10:30:00"
    perturbation_end = "11:00:00"

    l3_data_path = config.L3_DATA_PATH
    dates = [x for x in os.listdir(l3_data_path + "replay") if not x == "replay"]

    report_dir = config.REPORTS_PATH + "impact/"
    report_dir_raw = report_dir + "raw/"
    os.makedirs(report_dir_raw, exist_ok=True)

    indates = [in_date]  # for now we support just one date
    # NOTE: for debug purpose we use just a few dates
    assert (
        len(set(indates) - set(dates)) == 0
    ), "Some generated dates are not in the historical ones"
    dates = indates

    ### Load historical data first
    mr_streams = {}
    for d in dates:
        with open(l3_data_path + f"replay/{d}/{ticker}.pickle", "rb") as handle:
            mr_streams[d] = pickle.load(handle)["data"]["stream"]["stream"]

    ########################
    ###### simulation ######
    #########################
    L1_MR, execs_MR = {}, {}
    L1s, execs = {}, {}
    L1s_perturbed, execs_perturbed, cum_LOs = {}, {}, {}
    nseeds = len(seeds)
    sides = [Side.BID for _ in range(int(nseeds / 2))] + [
        Side.ASK for _ in range(nseeds - int(nseeds / 2))
    ]

    ##### Original synthetic data #####
    plain_synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version
    for d in dates:
        print("Retrive data of worldagent without perturbation")
        # TODO: add a check, if the data does not exist, create them
        L1s[d] = []
        execs[d] = []
        for s in seeds:
            with open(
                f"{plain_synthetic_path}/{ticker}/{d}_seed{s}_{gan_model_epoch}.pickle",
                "rb",
            ) as handle:
                result_dict = pickle.load(handle)
                synthetic_data = result_dict["data"]
                L1s[d] += [synthetic_data["L1"]]
                execs[d] += [synthetic_data["exec"]]

    #### get pertubation data ####
    pert_synthetic_path = (
        config.SYNTHETIC_DATA_PATH + worldagent_version + "/pertubated"
    )
    perturbation_qties = []
    avg_qty_exec_window = gsd.compute_avg_qty_exec_window(
        ticker,
        dates,
        seeds,
        worldagent_version,
        perturbation_start,
        perturbation_end,
        gan_model_epoch,
    )
    for perturbation_pct_size in perturbation_pct_sizes:
        for d in dates:
            print("Retrive data of worldagent with perturbation")
            for s in seeds:
                with open(
                    f"{pert_synthetic_path}/{ticker}/{d}_seed{s}_pct_size_{perturbation_pct_size}_agent_{perturbation_type}_{gan_model_epoch}.pickle",
                    "rb",
                ) as handle:
                    result_dict = pickle.load(handle)
                    synthetic_data = result_dict["data"]
                    perturbation_qty = synthetic_data["perturbation_qty"]
                    if perturbation_qty not in L1s_perturbed.keys():
                        perturbation_qties += [perturbation_qty]
                        (
                            L1s_perturbed[perturbation_qty],
                            execs_perturbed[perturbation_qty],
                            cum_LOs[perturbation_qty],
                        ) = ({}, {}, {})
                    if d not in execs_perturbed[perturbation_qty]:
                        (
                            L1s_perturbed[perturbation_qty][d],
                            execs_perturbed[perturbation_qty][d],
                            cum_LOs[perturbation_qty][d],
                        ) = ([], [], [])

                L1s_perturbed[perturbation_qty][d] += [synthetic_data["L1"]]
                execs_perturbed[perturbation_qty][d] += [synthetic_data["exec"]]
                cum_LOs[perturbation_qty][d] += [synthetic_data["cum_LOs"]]

    #########################
    ## report and plotting ##
    #########################
    template = tex.get_template_base(author=config.AUTHOR)
    template = tex.template_insert_title(
        template, f"GAN World Agent {worldagent_version} experiments - impact execution"
    )
    body = ""

    ## parameters
    param_list = [f"Seeds {seeds}", f"ticker: {ticker}"]
    body += tex.sectionify(f"Parameters", tex.itemize(param_list), depth=1)

    #### aggregating across seeds by date and perturbation size
    impacts_by_date = dict((qty, dict()) for qty in perturbation_qties)
    impacts_by_date_by_seed = dict((qty, dict()) for qty in perturbation_qties)

    for d in dates:

        for (qty, L1s_perturbed_qtyi) in L1s_perturbed.items():

            L1s_perturbed_qtyi = L1s_perturbed_qtyi[d]
            L1_diffs = list(
                map(
                    minute_steps_mid_difference_normalized,
                    L1s_perturbed_qtyi,
                    L1s[d],
                    sides,
                )
            )

            averaged_mid_diffs = average_by_time(L1_diffs)
            impacts_by_date[qty][d] = averaged_mid_diffs
            impacts_by_date_by_seed[qty][d] = L1_diffs

    # save for post analysis
    with open(
        f"{pert_synthetic_path}/{ticker}/cache_data_{ticker}_impacts", "wb"
    ) as handle:
        pickle.dump(impacts_by_date_by_seed, handle)

    body_1 = ""
    for d in dates:
        body_d = ""
        for (qty, L1s_perturbed_qtyi) in L1s_perturbed.items():
            fig, ax = plt.subplots(figsize=(15, 8))

            plt.plot(impacts_by_date[qty][d].index, impacts_by_date[qty][d].values)

            for dfi in impacts_by_date_by_seed[qty][d]:
                plt.plot(dfi.index, dfi.values, alpha=0.3)

            time_mesh = np.arange(
                str_to_ns("09:30:00"), str_to_ns(end_time), 1e9 * 60 * 15
            )
            ax.set_xticks(time_mesh)
            ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
            ax.tick_params(axis="x", rotation=60)

            ax.set_xlim(str_to_ns("09:30:00"), str_to_ns(end_time))
            # ax.set_ylim(580,630)

            ax.grid()

            ax.axvspan(
                str_to_ns(perturbation_start),
                str_to_ns(perturbation_end),
                alpha=0.1,
                color="grey",
            )
            ax.set_title(
                f"Perturbation qty {qty} : PoV ~ {round(100*qty/avg_qty_exec_window,2)}%"
            )
            body_d += tex.figure_code(fig, basepath=report_dir_raw)
        body_1 += tex.sectionify(f"Perturbation plots for date {d}", body_d, depth=2)
    body += tex.sectionify(
        f"Perturbations plots by date and perturbation size, aggregated across seeds",
        body_1,
        depth=1,
    )

    L1s_flat = flatten_dict_list(L1s)
    ### curves by perturb qty of different dates init per plot
    body_d = ""
    for (qty, L1s_perturbed_qtyi) in L1s_perturbed.items():
        L1s_perturbed_qtyi_flat = flatten_dict_list(L1s_perturbed_qtyi)
        sides_flat = len(dates) * sides
        fig, ax = plt.subplots(figsize=(15, 8))
        # for d in dates:
        #    plt.plot( impacts_by_date[qty][d].index, impacts_by_date[qty][d].values, linestyle="--")

        ## plot overall average
        L1_diffs = list(
            map(
                minute_steps_mid_difference_normalized,
                L1s_perturbed_qtyi_flat,
                L1s_flat,
                sides_flat,
            )
        )
        averaged_mid_diffs = average_by_time(L1_diffs)
        std_mid_diffs = std_by_time(L1_diffs)
        pct5_mid_diffs = quantile_by_time(L1_diffs, q=0.05)
        pct95_mid_diffs = quantile_by_time(L1_diffs, q=0.95)
        plt.plot(averaged_mid_diffs.index, averaged_mid_diffs.values, color="k")
        plt.fill_between(
            averaged_mid_diffs.index,
            y1=averaged_mid_diffs.values - std_mid_diffs,
            y2=averaged_mid_diffs.values + std_mid_diffs,
            color="k",
            alpha=0.2,
        )
        plt.plot(pct5_mid_diffs.index, pct5_mid_diffs.values, color="r")
        plt.plot(pct95_mid_diffs.index, pct95_mid_diffs.values, color="r")

        time_mesh = np.arange(str_to_ns("09:30:00"), str_to_ns(end_time), 1e9 * 60 * 15)
        ax.set_xticks(time_mesh)
        ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
        ax.tick_params(axis="x", rotation=60)

        ax.set_xlim(str_to_ns("09:30:00"), str_to_ns(end_time))
        # ax.set_ylim(580,630)

        ax.grid()

        ax.axvspan(
            str_to_ns(perturbation_start),
            str_to_ns(perturbation_end),
            alpha=0.1,
            color="grey",
        )
        ax.set_title(
            f"Perturbation qty {qty} : PoV ~ {round(100*qty/avg_qty_exec_window,2)}%"
        )
        body_d += tex.figure_code(fig, basepath=report_dir_raw)
    body += tex.sectionify(f"Perturbation plots date comparison", body_d, depth=1)

    ### curves by perturb qty of different LOs execution portion qty
    body_d = ""
    for (qty, cum_LOs_qtyi) in cum_LOs.items():
        cum_LOs_qtyi_flat = flatten_dict_list(cum_LOs_qtyi)
        fig, ax = plt.subplots(figsize=(15, 8))
        # for d in dates:
        #    for cum_LO in cum_LOs_qtyi[d]:
        #        plt.plot( cum_LO.index, cum_LO.quantity, linestyle="--")
        ## plot overall average
        averaged_cum_LOs = average_by_time(cum_LOs_qtyi_flat)
        plt.plot(averaged_cum_LOs.index, averaged_cum_LOs.quantity, color="b")

        time_mesh = np.arange(str_to_ns("09:30:00"), str_to_ns(end_time), 1e9 * 60 * 15)
        ax.set_xticks(time_mesh)
        ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
        ax.tick_params(axis="x", rotation=60)

        ax.set_xlim(str_to_ns("09:30:00"), str_to_ns(end_time))
        # ax.set_ylim(580,630)

        ax.grid()

        ax.axvspan(
            str_to_ns(perturbation_start),
            str_to_ns(perturbation_end),
            alpha=0.1,
            color="grey",
        )
        ax.set_title(
            f"Perturbation qty {qty} : PoV ~ {round(100*qty/avg_qty_exec_window,2)}%"
        )
        body_d += tex.figure_code(fig, basepath=report_dir_raw)
    body += tex.sectionify(f"Percentage exec by LOs profile", body_d, depth=1)

    template = tex.template_insert_body(template, body)

    filename = f"wa_impact_experiment_{ticker}_agentV{worldagent_version}_{gan_model_epoch}__{perturbation_type}_subperiod{perturbation_time_period}.tex"
    tex.write_file(template, report_dir_raw + filename)
    tex.compile_tex(report_dir_raw + filename, output_directory=report_dir_raw)
    worldmodel_evaluation.extract_pdf(
        report_dir_raw, report_dir, filename.replace(".tex", ".pdf")
    )
