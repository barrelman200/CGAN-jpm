import pandas as pd

from abides_core import abides
from abides_core.utils import fmt_ts
from abides_markets.configs import perturbated_rmsc04 as config


min_imbalance = 1
step_duration_perturbation = "00:00:05"
seed = 0


def get_mid_price(bids, asks):
    if len(bids) == 0 and len(asks) == 0:
        return 100000
    elif len(bids) == 0:
        return asks[0][0]
    elif len(asks) == 0:
        return bids[0][0]
    else:
        return (asks[0][0] + bids[0][0]) / 2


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
    perturbation_agent_order_size=1000,
    min_imbalance=min_imbalance,
    step_duration_perturbation=pd.to_timedelta(step_duration_perturbation),
    use_metric_tracker=True,
)

end_state = abides.run(reg_config)

metric_tracker = end_state["agents"][0].metric_trackers["ABM"]

print(metric_tracker)

end_state_ex = end_state["agents"][0]
df_book = pd.DataFrame(end_state_ex.order_books["ABM"].book_log2)
df_book["mid"] = df_book.apply(lambda x: get_mid_price(x["bids"], x["asks"]), axis=1)
df_book["QuoteTime"] = df_book["QuoteTime"].apply(lambda x: pd.to_datetime(fmt_ts(x)))
df_book.set_index("QuoteTime", inplace=True)
print(df_book["mid"])

exchanged_by_pert = sum(
    list(zip(*end_state["agents"][-1].parsed_episode_executed_orders))[0]
)

print(exchanged_by_pert)

print(metric_tracker.last_trade)
