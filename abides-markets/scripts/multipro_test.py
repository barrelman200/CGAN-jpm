import pandas as pd

from abides_core import abides
from abides_core.utils import fmt_ts
from abides_markets.configs import perturbated_rmsc04 as config


def get_dropout_time(
    min_imbalance=None,
    perturbation_agent_order_size=100,
    step_duration_perturbation="00:00:10",
    seed=0,
):
    # print(min_imbalance,step_duration_perturbation, seed)
    reg_config = config.build_config(
        end_time="10:00:00",
        book_freq=None,
        seed=seed,
        stdout_log_level="ERROR",
        exchange_log_orders=None,
        log_orders=None,
        num_perturbation_agent=1,
        perturbation_agent_direction="BUY",
        perturbation_agent_perturbation_type="generated",
        perturbation_agent_perturbation_order="aggressive",
        perturbation_agent_pov_size=0.95,
        perturbation_agent_order_size=perturbation_agent_order_size,
        min_imbalance=min_imbalance,
        step_duration_perturbation=pd.to_timedelta(step_duration_perturbation),
        use_metric_tracker=True,
    )

    end_state = abides.run(reg_config)

    metric_tracker = end_state["agents"][0].metric_trackers["ABM"]

    end_state_ex = end_state["agents"][0]
    df_book = pd.DataFrame(end_state_ex.order_books["ABM"].book_log2)
    df_book["mid"] = df_book.apply(
        lambda x: get_mid_price(x["bids"], x["asks"]), axis=1
    )
    df_book["QuoteTime"] = df_book["QuoteTime"].apply(
        lambda x: pd.to_datetime(fmt_ts(x))
    )
    # df_book.set_index('QuoteTime', inplace=True)

    exchanged_by_pert = sum(
        list(zip(*end_state["agents"][-1].parsed_episode_executed_orders))[0]
    )

    output = {
        "total_time_no_liquidity_asks": metric_tracker.total_time_no_liquidity_asks,
        "total_time_no_liquidity_bids": metric_tracker.total_time_no_liquidity_bids,
        "pct_time_no_liquidity_asks": metric_tracker.pct_time_no_liquidity_asks,
        "pct_time_no_liquidity_bids": metric_tracker.pct_time_no_liquidity_bids,
        "min_imbalance": min_imbalance,
        "total_exchanged_volume": metric_tracker.total_exchanged_volume,
        "step_duration_perturbation": step_duration_perturbation,
        "perturbation_agent_order_size": perturbation_agent_order_size,
        "seed": seed,
        "exchanged_by_pert_agent": exchanged_by_pert,
        "last_trade": metric_tracker.last_trade,
        "exchanged_by_other_agent": metric_tracker.total_exchanged_volume
        - exchanged_by_pert,
        "df_book_mid": list(df_book["mid"]),
        "df_book_time": list(df_book["QuoteTime"]),
    }

    return output


from p_tqdm import p_map
import pandas as pd

data = [
    {
        "min_imbalance": min_imbalance,
        "step_duration_perturbation": step_duration_perturbation,
        "perturbation_agent_order_size": perturbation_agent_order_size,
        "seed": seed,
    }
    for min_imbalance in [1, 0.99]
    for perturbation_agent_order_size in [10, 100, 1000]
    for step_duration_perturbation in ["00:00:30", "00:00:01", "00:00:05", "00:00:10"]
    for seed in range(0, 50)
]


def get_mid_price(bids, asks):
    if len(bids) == 0 and len(asks) == 0:
        return 100000
    elif len(bids) == 0:
        return asks[0][0]
    elif len(asks) == 0:
        return bids[0][0]
    else:
        a = min(asks[0][0], 9223372036854775807 / 2)
        b = min(bids[0][0], 9223372036854775807 / 2)
        return (a + b) / 2


def warp_func(input_dict):
    return get_dropout_time(**input_dict)


output = p_map(warp_func, data)
print("ALL DONE")
import pickle

pickle.dump(output, open("output8.p", "wb"))
