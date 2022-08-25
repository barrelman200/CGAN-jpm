import pickle
import os
import pandas as pd
import numpy as np

from matplotlib import pyplot as plt

from abides_core.utils import ns_date
from scripts.ganworldagent.worldmodel_evaluation import *
from abides_markets.utils.l3_analysis import stream_enrich_l1

# where we save the fitted gamma distribution for the interarrival times
def gamma_estimation(X):
    N = len(X)
    sx = np.sum(X)
    slogx = np.sum(np.log(X))
    sxlogx = np.sum(X * np.log(X))
    k = (N * sx) / ((N * sxlogx) - (slogx * sx))
    theta = (1 / N**2) * ((N * sxlogx) - (slogx * sx))
    return k, theta


def action_times(data):
    stream = stream_enrich_l1(data)
    stream["dtime"] = stream["timestamp"].diff()
    return stream


def fit_interrarival_times(data_path, ticker, output_dir):
    dates = [
        x
        for x in os.listdir(data_path)
        if os.path.exists(data_path + f"/{x}/{ticker}.pickle")
    ]
    print("dates: ", dates)
    data_dict = {}
    for d in dates:
        with open(data_path + f"/{d}/{ticker}.pickle", "rb") as handle:
            result_dict = pickle.load(handle)
            data_dict[d] = result_dict["data"]

    for k, v in data_dict.items():
        data_dict[k] = restrict_data_mkt_hours(v)

    ## interarrival times
    inter_times = apply_dict(data_dict, action_times)
    inter_times = concatenate_dict_df(inter_times, "date")
    inter_times = inter_times[
        (inter_times.dtime != 0) & (-inter_times.dtime.isnull())
    ].dtime.apply(lambda x: (x - ns_date(x)) / (1e9))
    k, theta = gamma_estimation(inter_times)

    with open(output_dir + "interarrival_times", "wb") as handle:
        pickle.dump({"k": k, "theta": theta}, handle)

    gamma_inter = pd.Series(np.random.gamma(k, theta, size=100_000))
    fig, ax = plt.subplots(figsize=(12, 8))
    plt.hist(
        inter_times,
        log=True,
        bins=np.arange(0, 60, 0.5),
        density=True,
        alpha=0.4,
        color="b",
        label="true data",
    )
    plt.hist(
        gamma_inter,
        log=True,
        bins=np.arange(0, 60, 0.5),
        density=True,
        alpha=0.4,
        color="r",
        label="fitted gamma samples",
    )
    ax.axvline(inter_times.mean(), linestyle="--", color="b")
    ax.axvline(gamma_inter.mean(), linestyle="--", color="r")
    ax.legend()
    plt.savefig(output_dir + "interarrival_times.png")


if __name__ == "__main__":
    input_data_path = "/home/ec2-user/project/abides-jpmc-private/efs/ITCH/replay"
    ticker = "AVXL"
    fit_interrarival_times(
        input_data_path,
        ticker,
        output_dir="/home/ec2-user/worldagent_model_params/" + ticker + "/",
    )
