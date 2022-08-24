import pandas as pd

from abides_core import abides
from abides_markets.configs import perturbated_rmsc04 as config


min_imbalance = 0.9
step_duration_perturbation = "00:00:10"
seed = 50
reg_config = config.build_config(
    end_time="10:00:00",
    book_freq=None,
    exchange_log_orders=None,
    log_orders=None,
    num_perturbation_agent=0,
    perturbation_agent_direction="BUY",
    perturbation_agent_perturbation_type="generated",
    perturbation_agent_perturbation_order="aggressive",
    perturbation_agent_pov_size=0.95,
    perturbation_agent_order_size=1000,
    step_duration_perturbation=pd.to_timedelta(step_duration_perturbation),
    min_imbalance=min_imbalance,
    use_metric_tracker=True,
)

end_state = abides.run(reg_config)
print(end_state["agents"][0].order_books["ABM"].last_trade)
output = end_state["agents"][0].metric_trackers["ABM"]

print(output)
