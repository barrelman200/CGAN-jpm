""" This script is used to compute classic stylized facts of financial markets like 
    - minutely return
    - autocorrelation
    - volume/volatility
    - ... 

"""
from abc import ABCMeta, abstractmethod
from scipy.stats import kurtosis

import seaborn as sns
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt

from typing import Dict

from abides_core.utils import str_to_ns, ns_date, datetime_str_to_ns, fmt_ts
from scripts.ganworldagent import worldmodel_evaluation as world_eval
from scripts.ganworldagent import config
from scripts.ganworldagent.worldmodel_evaluation import *


class Metric(metaclass=ABCMeta):

    # Returns a list of computed metrics
    @abstractmethod
    def compute(self, df: pd.DataFrame) -> np.asarray:
        raise NotImplementedError

    # Visualizes metric form list of simulated metric values and list of real metric values.
    @abstractmethod
    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        raise NotImplementedError

    # Create an overlapping histogram of the provided data.
    def hist(
        self,
        simulated: Dict[tuple, np.asarray],
        title: str = "Simulation data histogram",
        xlabel: str = "Values",
        log: bool = False,
        bins: int = 50,
        clip=None,
        xlim=None,
        loc=None,
    ):
        for k, v in simulated.items():
            simulated[k] = np.array(v).reshape((len(v), 1))
        first_sim = simulated[list(simulated.keys())[0]]
        as_numpy = np.vstack(list(simulated.values()))
        left = min(as_numpy.min(), min(first_sim))
        right = max(as_numpy.max(), max(first_sim))
        bins = np.linspace(left, right, bins)

        # Show histograms
        for k, v in simulated.items():
            tmp_df = pd.DataFrame(v)
            tmp_df.columns = [k[0]]

            sns.histplot(
                tmp_df,
                x=k[0],
                color=k[1],
                label=k[0],
                alpha=0.1,
                bins=bins,
                linewidth=2,
                log_scale=(False, log),
                element="poly",
            )
            # plt.hist(v, bins=bins, color=k[1], log=log, alpha=1, label=k[0], histtype="step", linewidth=3)

        if xlim is not None:
            plt.xlim(*xlim)

        plt.title(title, fontsize=20)
        plt.xlabel(xlabel, fontsize=20)
        plt.ylabel(("Log " if log else "") + "Frequency", fontsize=20)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.legend(loc=loc, fontsize=8)

        plt.tight_layout()

    # Create a line plot of the simulated and real metrics. Also calculates error bars.
    def line(
        self,
        simulated: Dict[tuple, np.asarray],
        title: str = "Simulation data",
        xlabel: str = "X",
        ylabel: str = "Y",
        logy: bool = False,
    ):
        for k, v in simulated.items():
            simulated[k] = np.array(v)
        first_sim = simulated[list(simulated.keys())[0]]
        x = np.arange(first_sim.shape[1]) + 1

        for k, v in simulated.items():
            err_simulated = np.nanstd(v, axis=0)
            v = np.nanmean(v, axis=0)
            plt.plot(x, v, color=k[1], linewidth=4, label=k[0])

        plt.title(title + (" (log scale)" if logy else ""), fontsize=20)
        plt.xlabel(xlabel, fontsize=20)
        plt.ylabel(ylabel + (" (log)" if logy else ""), fontsize=20)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.legend(fontsize=8)

        if logy:
            plt.yscale("log")
        plt.tight_layout()


class MinutelyReturns(Metric):
    """
    Plot the Minutely return of the timeseries
    """

    def compute(self, df: pd.DataFrame) -> np.asarray:
        df = df["close"]
        df = np.log(df)
        df = df.diff().dropna()
        return df.tolist()

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        self.hist(
            simulated,
            title="Minutely Log Returns",
            xlabel="Log Returns",
            log=True,
            clip=0.05,
        )
        # ,xlim=(-0.1, 0.05), loc="upper left")


class VolatilityClustering(Metric):
    def __init__(self, lags: int = 10, mode: str = "abs"):
        self.lags = lags
        modes = ["abs", "square"]
        if mode not in modes:
            raise ValueError("`mode` must be one of " + str(modes) + ".")
        self.mode = mode
        self.mr = MinutelyReturns()
        super().__init__()

    def compute(self, df: pd.DataFrame) -> np.asarray:
        df = pd.Series(self.mr.compute(df))
        if self.mode == "abs":
            df = abs(df)
        elif self.mode == "square":
            df = df**2
        return [[df.autocorr(lag) for lag in range(1, self.lags + 1)]]

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        self.line(
            simulated,
            "Volatility Clustering/ \n Long Range Dependence",
            "Lag",
            "Correlation coefficient",
        )


class ReturnsVolatilityCorrelation(Metric):
    def __init__(self):
        self.mr = MinutelyReturns()

    def compute(self, df: pd.DataFrame) -> np.asarray:
        returns = np.array(self.mr.compute(df))
        volatility = abs(returns)
        return [np.corrcoef(returns, volatility)[0, 1]]

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        self.hist(
            simulated,
            title="Returns/Volatility Correlation",
            xlabel="Correlation coefficient",
            bins=50,
        )


class VolumeVolatilityCorrelation(Metric):
    def __init__(self):
        self.mr = MinutelyReturns()

    def compute(self, df: pd.DataFrame) -> np.asarray:
        volatility = abs(np.array(self.mr.compute(df)))
        volume = df["volume"].iloc[1:].values
        return [np.corrcoef(volume, volatility)[0, 1]]

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        self.hist(
            simulated,
            title="Volume/Volatility Correlation",
            xlabel="Correlation coefficient",
        )


class Kurtosis(Metric):
    def __init__(self, intervals: int = 4):
        """intervals are the minutes used to compute the kurtosis"""
        self.intervals = intervals
        self.mr = MinutelyReturns()

    def compute(self, df: pd.DataFrame) -> np.asarray:
        ks = []
        for i in range(1, self.intervals + 1):
            temp = df[["close"]].resample("{}T".format(i)).last()
            rets = self.mr.compute(temp)
            ks.append(kurtosis(rets))
        return [ks]

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        self.line(
            simulated,
            title="Kurtosis",
            xlabel="Time scale (min)",
            ylabel="Average kurtosis",
            logy=True,
        )


class Autocorrelation(Metric):
    def __init__(self, lag: int = 1, window: int = 30):
        self.lag = lag
        self.window = window
        self.mr = MinutelyReturns()
        super().__init__()

    def compute(self, df: pd.DataFrame) -> np.asarray:
        df = pd.Series(self.mr.compute(df))
        df = df.rolling(self.window, center=True).apply(
            lambda x: x.autocorr(lag=self.lag), raw=False
        )
        return df.dropna().tolist()

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        min_sim = min([len(x) for x in simulated.values()])
        for k, v in simulated.items():
            random.shuffle(v)
            simulated[k] = v[:min_sim]
        self.hist(
            simulated,
            title="Autocorrelation  \n (lag={}, window={})".format(
                self.lag, self.window
            ),
            xlabel="Correlation coefficient",
            log=False,
        )


class AggregationNormality(Metric):
    def __init__(self, period: str = "10T"):
        self.period = period  # the minutes to resemple the time-series
        self.mr = MinutelyReturns()

    def compute(self, df: pd.DataFrame) -> np.asarray:
        df = df[["close"]].resample(self.period).last()
        return self.mr.compute(df)

    def visualize(self, simulated: Dict[tuple, np.asarray]) -> None:
        self.hist(
            simulated,
            "Aggregation Normality (10 minutes)",
            "Log Returns",
            log=True,
            clip=0.05,
            loc="upper left",
        )  # , xlim=(-0.15,0.025))


def raw_data_to_ohlc(raw_data: dict, start_time, end_time) -> pd.DataFrame:
    """get the raw data and convert it to a OHLCV dataframe"""
    restricted_data = restrict_data_mkt_hours(
        raw_data, start_time=start_time, end_time=end_time
    )

    ### exec volumes
    exec_vol = restricted_data["exec"]
    exec_vol = exec_vol[
        exec_vol.time.apply(lambda x: is_ns_mkt_hours(x, start_time, end_time))
    ]
    exec_vol["date"] = exec_vol["time"].apply(lambda x: fmt_ts(x))
    exec_vol = exec_vol.set_index("date")
    exec_vol.index = pd.to_datetime(exec_vol.index)
    exec_vol = exec_vol[["qty"]].resample("1T").sum()

    ### work on midprice data
    midprice_df = L1_to_mid(restricted_data["L1"])
    midprice_df["date"] = midprice_df["time"].apply(lambda x: fmt_ts(x))
    midprice_df = midprice_df.set_index("date")
    midprice_df.index = pd.to_datetime(midprice_df.index)
    midprice_df["mid"] = midprice_df["mid"].astype(float)
    midprice_df = (
        midprice_df[["mid"]]
        .resample("1T")
        .ohlc()
        .fillna(method="ffill")
        .fillna(method="bfill")
    )

    df = midprice_df.join(exec_vol).fillna(0)
    df.columns = ["open", "high", "low", "close", "volume"]
    return df


def realism_facts(
    dates_and_seeds: list,
    worldagent_versions: list,
    all_metrics: list,
    start_time="09:30:00",
    end_time="15:15:00",
    gan_model_epoch: int = None,
):
    """single_seed_for_day : avoid to use multiple synthetic data for the same day"""
    ticker = config.TICKER
    dates_and_seeds = make_unique_dates_and_seeds(dates_and_seeds)

    report_dir = config.PAPER_PLOTS_PATH

    l3_data_path = config.L3_DATA_PATH
    input_dates = set([x[0] for x in dates_and_seeds])
    dates = [
        x
        for x in os.listdir(l3_data_path + "replay")
        if os.path.exists(l3_data_path + f"replay/{x}/{ticker}.pickle")
    ]
    print("dates: ", dates)
    assert (
        len(set(input_dates) - set(dates)) == 0
    ), "Some generated dates are not in the historical ones"
    dates = input_dates

    ohlc_data = {wagent: [] for wagent in worldagent_versions}
    ## load and create realism data
    for wagent in worldagent_versions:
        synthetic_path = config.SYNTHETIC_DATA_PATH + wagent
        ##### processing synthetic data #####
        for d, s in dates_and_seeds:
            # code used for evaluation rmsc03
            # if wagent == "rmsc03":
            #    try:
            #        with open(f'{synthetic_path}/{ticker}/{d}_seed{s}_{101}.pickle', 'rb') as handle:
            #            result_dict = pickle.load(handle)
            #            ohlc_data[wagent] += [raw_data_to_ohlc(result_dict["data"], start_time, end_time)]
            #    except:
            #        continue
            # else:
            with open(
                f"{synthetic_path}/{ticker}/{d}_seed{s}_{gan_model_epoch}.pickle", "rb"
            ) as handle:
                result_dict = pickle.load(handle)
                ohlc_data[wagent] += [
                    raw_data_to_ohlc(result_dict["data"], start_time, end_time)
                ]

    # add real data
    data_dict_real = {}
    ohlc_data["real"] = []
    for d in dates:
        with open(l3_data_path + f"replay/{d}/{ticker}.pickle", "rb") as handle:
            result_dict = pickle.load(handle)
            ohlc_data["real"] += [
                raw_data_to_ohlc(result_dict["data"], start_time, end_time)
            ]

    plot_names = {
        "real": "Historical",
        "6b": "Explicit Model",
        "gan-v2_4": "CGAN Model",
        "rmsc03": "rmsc03",
    }
    colors = {"real": "r", "6b": "b", "gan-v2_4": "green", "rmsc03": "yellow"}

    for my_metric in all_metrics:
        print(my_metric)
        my_metric = my_metric()
        result = dict()

        for wagent in worldagent_versions + ["real"]:
            sims = []
            for ohlcv in ohlc_data[wagent]:
                sims += my_metric.compute(ohlcv)

            random.shuffle(sims)
            result.update({(plot_names[wagent], colors[wagent]): sims})

        my_metric.visualize(result)
        plt.savefig(
            "{}/{}.png".format(report_dir, my_metric.__class__.__name__),
            bbox_inches="tight",
            dpi=300,
        )
        plt.clf()


if __name__ == "__main__":
    """Load a ticker, with a bunch of historical and simulated data to build stylized facts"""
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

    all_metrics = [
        MinutelyReturns,
        VolatilityClustering,
        ReturnsVolatilityCorrelation,
        VolumeVolatilityCorrelation,
        Kurtosis,
        Autocorrelation,
        AggregationNormality,
    ]

    worldagent_versions = ["gan-v2_4", "6b", "rmsc03"]
    ticker = "AVXL"
    gan_model_epoch = 15

    seeds = [476, 334, 271, 111, 384, 430, 139, 394, 347, 430, 309, 208, 55, 490]
    dates = all_dates
    dates_and_seeds = list(zip(dates, seeds))

    start_time = "09:30:00"
    end_time = "15:15:00"

    realism_facts(
        dates_and_seeds,
        worldagent_versions,
        all_metrics,
        gan_model_epoch=gan_model_epoch,
    )
