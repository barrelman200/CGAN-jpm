from abides_markets.configs import smc_01 as config
from abides_core import abides
import abides_markets.calibration.simulation_analysis as analysis

config = config.build_config(
    end_time="09:45:00",
    book_log_depth=10,
    book_logging=True,
    exchange_log_orders=None,
    log_orders=None,
    seed=4,
    oracle_parameters={"l_1": 100, "cumulative_noise": False},
)
end_state = abides.run(config)

print(end_state["agents"][0].order_books["ABM"].last_trade)
print(analysis.get_simulation_stylized_vector(end_state))
