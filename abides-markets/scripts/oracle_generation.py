from abides_markets.configs import smc_01 as config
from abides_core import abides
from p_tqdm import p_map
import pandas as pd
from abides_core.utils import fmt_ts


def get_end_state(seed, oracle_parameters):
    configuration = config.build_config(
        end_time="10:30:00",
        book_freq=None,
        exchange_log_orders=None,
        log_orders=None,
        stdout_log_level="ERROR",
        oracle_parameters=oracle_parameters,
        seed=seed,
    )
    end_state = abides.run(configuration)
    df = pd.DataFrame(
        end_state["agents"][1].log, columns=("EventTime", "EventType", "Event")
    )
    df = df[df.EventType == "mid_price"].drop(["EventType"], axis=1)
    df["EventTime"] = df["EventTime"].apply(lambda x: pd.to_datetime(fmt_ts(x)))
    df.set_index("EventTime", inplace=True)

    output_func = oracle_parameters.copy()
    output_func["seed"] = seed
    output_func["df"] = df

    return output_func


oracle_parameters = [
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": True,
    },
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 100,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 100,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 0,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": True,
    },
    {
        "l_1": 100,
        "l_2": -100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": -100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": -100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 100,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": -100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": True,
    },
    {
        "l_1": -100,
        "l_2": 100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 100,
        "cumulative_noise": False,
    },
    {
        "l_1": -100,
        "l_2": 100,
        "sin_amp": 0,
        "sin_freq": 0,
        "sigma": 10,
        "cumulative_noise": True,
    },
    {
        "l_1": 0,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 4,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": 0,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 8,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": 0,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 4,
        "sigma": 10,
        "cumulative_noise": False,
    },
    {
        "l_1": 0,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 4,
        "sigma": 100,
        "cumulative_noise": False,
    },
    {
        "l_1": 0,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 4,
        "sigma": 10,
        "cumulative_noise": True,
    },
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 4,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 40,
        "sigma": 0,
        "cumulative_noise": False,
    },
    {
        "l_1": 100,
        "l_2": 0,
        "sin_amp": 100,
        "sin_freq": 40,
        "sigma": 0,
        "cumulative_noise": True,
    },
]

import pickle

pickle.dump(oracle_parameters, open("oracle_parameters.p", "wb"))

parameters = []
for oracle_parameter in oracle_parameters:
    for seed in range(50):
        a = {"oracle_parameters": oracle_parameter.copy()}
        a.update({"seed": seed})
        parameters.append(a)


def wrap_get_end_state(parameter):
    return get_end_state(**parameter)


output = p_map(wrap_get_end_state, parameters, num_cpus=90)

import pickle

pickle.dump(output, open("output_oracle_2.p", "wb"))
