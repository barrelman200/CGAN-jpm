# SMSC-1 (Scenario Market Simulation Configuration):
# - 1     Exchange Agent
# - 1     Passive Noise Agent
import numpy as np
import pandas as pd
from abides_core.generators import ConstantTimeGenerator, PoissonTimeGenerator
from abides_core.latency_model import generate_latency_model
from abides_core.utils import datetime_str_to_ns, str_to_ns
from abides_markets.agents import ExchangeAgent
from abides_markets.agents.background_v2 import (
    AggressiveNoiseAgent,
    AggressiveValueAgent,
    PassiveNoiseAgent,
    PassiveValueAgent,
    PerturbationAgent,
    VanillaMarketMakerAgent,
)
from abides_markets.generators import (
    ConstantOrderSizeGenerator,
    UniformDepthGenerator,
    UniformOrderSizeGenerator,
)
from abides_markets.oracles.background_v2.linear_oracle import (
    LinearOracle,
    OracleParameters,
)


NanosecondTime = int


def build_config(  # general stuff
    symbol="ABM",
    historical_date="20200603",
    start_time="09:30:00",
    end_time="16:00:00",
    book_logging=True,
    book_log_depth=10,
    exchange_log_orders=None,
    log_orders=None,
    seed=int(pd.Timestamp.now().timestamp() * 1000000) % (2**32 - 1),
    stdout_log_level="INFO",
    # Market Stuff
    starting_cash=10000000,
    opening_price=10000,  # price in cents
    # oracle stuff
    oracle_parameters={"l_1": 10},  # $/hour
    # Agent Stuff
    # Exchange Agent
    stream_history_length=500,
    # Passive Noise Agent
    num_passive_noise_agent=1,
    lambda_time_passive_noise_agent=1 / 2,
    order_size_min_passive_noise_agent=1,
    order_size_max_passive_noise_agent=10,
    order_depth_min_passive_noise_agent=0,
    order_depth_max_passive_noise_agent=5,
    # Aggressive Noise Agent
    num_aggressive_noise_agent=1,
    lambda_time_aggressive_noise_agent=1,
    order_size_min_aggressive_noise_agent=1,
    order_size_max_aggressive_noise_agent=10,
    # Aggressive Value Agent
    num_aggressive_value_agent=1,
    lambda_time_aggressive_value_agent=1 / 2,
    order_size_min_aggressive_value_agent=5,
    order_size_max_aggressive_value_agent=20,
    # Passive Value Agent
    num_passive_value_agent=1,
    lambda_time_passive_value_agent=1,
    order_size_min_passive_value_agent=10,
    order_size_max_passive_value_agent=20,
    order_depth_min_passive_value_agent=1,
    order_depth_max_passive_value_agent=5,
    # Vanilla Market Maker Agent
    num_vanilla_mm_agent=1,
    lambda_time_vanilla_mm_agent=10,
    order_size_min_vanilla_mm_agent=10,
    order_size_max_vanilla_mm_agent=30,
    order_depth_min_vanilla_mm_agent=0,
    order_depth_max_vanilla_mm_agent=10,
    # Perturbation Agent
    num_perturbation_agent=0,
    perturbation_agent_direction="BUY",
    perturbation_agent_perturbation_type="generated",
    perturbation_agent_perturbation_order="aggressive",
    perturbation_agent_pov_size=0.95,
    perturbation_agent_order_size=1000,
):
    ##setting numpy seed
    np.random.seed(seed)

    # Historical date to simulate.
    historical_date = datetime_str_to_ns(historical_date)
    mkt_open = historical_date + str_to_ns(start_time)
    mkt_close = historical_date + str_to_ns(end_time)

    # Oracle
    symbols = {
        symbol: {
            "opening_price": opening_price,
            "random_state": np.random.RandomState(
                seed=np.random.randint(low=0, high=2**32)
            ),
        }
    }

    oracle_parameters = OracleParameters(**oracle_parameters)
    oracle = LinearOracle(
        mkt_open,
        symbols,
        symbol,
        oracle_parameters=oracle_parameters,
        random_state=np.random.RandomState(seed=np.random.randint(low=0, high=2**32)),
    )

    # init list of agents
    agent_count, agents, agent_types = 0, [], []

    # 1) Exchange Agent
    #  How many orders in the past to store for transacted volume computation
    agents.extend(
        [
            ExchangeAgent(
                id=0,
                name="EXCHANGE_AGENT",
                mkt_open=mkt_open,
                mkt_close=mkt_close,
                symbols=[symbol],
                log_orders=exchange_log_orders,
                pipeline_delay=0,
                computation_delay=0,
                stream_history=stream_history_length,
                book_logging=book_logging,
                book_log_depth=book_log_depth,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
        ]
    )
    agent_types.extend("ExchangeAgent")
    agent_count += 1

    # 2) Passive Noise Agent
    passive_noise_agent_wakeup_interval_generator = PoissonTimeGenerator(
        lambda_time=lambda_time_passive_noise_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    passive_noise_agent_order_size_generator = UniformOrderSizeGenerator(
        order_size_min=order_size_min_passive_noise_agent,
        order_size_max=order_size_max_passive_noise_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    passive_noise_agent_order_depth_generator = UniformDepthGenerator(
        order_depth_min=order_depth_min_passive_noise_agent,
        order_depth_max=order_depth_max_passive_noise_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    passive_noise_agent_subscribe_freq = 1e9
    passive_noise_agent_lookback_period = 0
    passive_noise_agent_subscribe_num_levels = 1
    passive_noise_agent_state_buffer_length = 1
    passive_noise_agent_market_data_buffer_length = 1
    passive_noise_agent_first_interval = None  # pd.to_timedelta("00:00:00")

    agents.extend(
        [
            PassiveNoiseAgent(
                id=j,
                symbol=symbol,
                opening_price=opening_price,
                starting_cash=starting_cash,
                wakeup_interval_generator=passive_noise_agent_wakeup_interval_generator,
                order_size_generator=passive_noise_agent_order_size_generator,
                order_depth_generator=passive_noise_agent_order_depth_generator,
                subscribe_freq=passive_noise_agent_subscribe_freq,
                lookback_period=passive_noise_agent_lookback_period,
                subscribe_num_levels=passive_noise_agent_subscribe_num_levels,
                state_buffer_length=passive_noise_agent_state_buffer_length,
                market_data_buffer_length=passive_noise_agent_market_data_buffer_length,
                first_interval=passive_noise_agent_first_interval,
                log_orders=log_orders,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
            for j in range(agent_count, agent_count + num_passive_noise_agent)
        ]
    )
    agent_count += num_passive_noise_agent
    agent_types.extend(["PassiveNoiseAgent"])

    # 3) Aggressive Noise Agent
    aggressive_noise_agent_wakeup_interval_generator = PoissonTimeGenerator(
        lambda_time=lambda_time_aggressive_noise_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    aggressive_noise_agent_order_size_generator = UniformOrderSizeGenerator(
        order_size_min=order_size_min_aggressive_noise_agent,
        order_size_max=order_size_max_aggressive_noise_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )

    aggressive_noise_agent_subscribe_freq = 2e8
    aggressive_noise_agent_lookback_period = 0
    aggressive_noise_agent_subscribe_num_levels = 1
    aggressive_noise_agent_state_buffer_length = 1
    aggressive_noise_agent_market_data_buffer_length = 1
    aggressive_noise_agent_first_interval = None  # pd.to_timedelta("00:01:00")#TODO: this is a hack to be sure we have a LO first-otherwise bug

    agents.extend(
        [
            AggressiveNoiseAgent(
                id=j,
                symbol=symbol,
                starting_cash=starting_cash,
                wakeup_interval_generator=aggressive_noise_agent_wakeup_interval_generator,
                order_size_generator=aggressive_noise_agent_order_size_generator,
                subscribe_freq=aggressive_noise_agent_subscribe_freq,
                lookback_period=aggressive_noise_agent_lookback_period,
                subscribe_num_levels=aggressive_noise_agent_subscribe_num_levels,
                state_buffer_length=aggressive_noise_agent_state_buffer_length,
                market_data_buffer_length=aggressive_noise_agent_market_data_buffer_length,
                first_interval=aggressive_noise_agent_first_interval,
                log_orders=log_orders,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
            for j in range(agent_count, agent_count + num_aggressive_noise_agent)
        ]
    )
    agent_count += num_aggressive_noise_agent
    agent_types.extend(["AggressiveNoiseAgent"])

    # 4) Aggressive Value Agent
    aggressive_value_agent_wakeup_interval_generator = PoissonTimeGenerator(
        lambda_time=lambda_time_aggressive_value_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    aggressive_value_agent_order_size_generator = UniformOrderSizeGenerator(
        order_size_min=order_size_min_aggressive_value_agent,
        order_size_max=order_size_max_aggressive_value_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )

    aggressive_value_agent_subscribe_freq = 2e8
    aggressive_value_agent_lookback_period = 0
    aggressive_value_agent_subscribe_num_levels = 1
    aggressive_value_agent_state_buffer_length = 1
    aggressive_value_agent_market_data_buffer_length = 1
    aggressive_value_agent_first_interval = str_to_ns(
        "00:02:00"
    )  # give 2 minute buffer with only noise

    agents.extend(
        [
            AggressiveValueAgent(
                id=j,
                symbol=symbol,
                starting_cash=starting_cash,
                oracle=oracle,
                wakeup_interval_generator=aggressive_value_agent_wakeup_interval_generator,
                order_size_generator=aggressive_value_agent_order_size_generator,
                subscribe_freq=aggressive_value_agent_subscribe_freq,
                lookback_period=aggressive_value_agent_lookback_period,
                subscribe_num_levels=aggressive_value_agent_subscribe_num_levels,
                state_buffer_length=aggressive_value_agent_state_buffer_length,
                market_data_buffer_length=aggressive_value_agent_market_data_buffer_length,
                first_interval=aggressive_value_agent_first_interval,
                log_orders=log_orders,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
            for j in range(agent_count, agent_count + num_aggressive_value_agent)
        ]
    )
    agent_count += num_aggressive_value_agent
    agent_types.extend(["AggressiveValueAgent"])

    # 2) Passive Value Agent
    passive_value_agent_wakeup_interval_generator = PoissonTimeGenerator(
        lambda_time=lambda_time_passive_value_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    passive_value_agent_order_size_generator = UniformOrderSizeGenerator(
        order_size_min=order_size_min_passive_value_agent,
        order_size_max=order_size_max_passive_value_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    passive_value_agent_order_depth_generator = UniformDepthGenerator(
        order_depth_min=order_depth_min_passive_value_agent,
        order_depth_max=order_depth_max_passive_value_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )

    passive_value_agent_subscribe_freq = 2e8
    passive_value_agent_lookback_period = 0
    passive_value_agent_subscribe_num_levels = 1
    passive_value_agent_state_buffer_length = 1
    passive_value_agent_market_data_buffer_length = 1
    passive_value_agent_first_interval = str_to_ns("00:01:00")

    agents.extend(
        [
            PassiveValueAgent(
                id=j,
                symbol=symbol,
                opening_price=opening_price,
                oracle=oracle,
                starting_cash=starting_cash,
                wakeup_interval_generator=passive_value_agent_wakeup_interval_generator,
                order_size_generator=passive_value_agent_order_size_generator,
                order_depth_generator=passive_value_agent_order_depth_generator,
                subscribe_freq=passive_value_agent_subscribe_freq,
                lookback_period=passive_value_agent_lookback_period,
                subscribe_num_levels=passive_value_agent_subscribe_num_levels,
                state_buffer_length=passive_value_agent_state_buffer_length,
                market_data_buffer_length=passive_value_agent_market_data_buffer_length,
                first_interval=passive_value_agent_first_interval,
                log_orders=log_orders,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
            for j in range(agent_count, agent_count + num_passive_value_agent)
        ]
    )
    agent_count += num_passive_value_agent
    agent_types.extend(["PassiveValueAgent"])

    # 5) Vanilla Market Maker Agent

    vanilla_mm_agent_wakeup_interval_generator = PoissonTimeGenerator(
        lambda_time=lambda_time_vanilla_mm_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    vanilla_mm_agent_order_size_generator = UniformOrderSizeGenerator(
        order_size_min=order_size_min_vanilla_mm_agent,
        order_size_max=order_size_max_vanilla_mm_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    vanilla_mm_agent_order_depth_generator = UniformDepthGenerator(
        order_depth_min=order_depth_min_vanilla_mm_agent,
        order_depth_max=order_depth_max_vanilla_mm_agent,
        random_generator=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    vanilla_mm_agent_subscribe_freq = 2e8
    vanilla_mm_agent_lookback_period = 0
    vanilla_mm_agent_subscribe_num_levels = 1
    vanilla_mm_agent_state_buffer_length = 1
    vanilla_mm_agent_market_data_buffer_length = 1
    vanilla_mm_agent_first_interval = str_to_ns("00:00:00")

    agents.extend(
        [
            VanillaMarketMakerAgent(
                id=j,
                symbol=symbol,
                opening_price=opening_price,
                starting_cash=starting_cash,
                wakeup_interval_generator=vanilla_mm_agent_wakeup_interval_generator,
                order_size_generator=vanilla_mm_agent_order_size_generator,
                order_depth_generator=vanilla_mm_agent_order_depth_generator,
                subscribe_freq=vanilla_mm_agent_subscribe_freq,
                lookback_period=vanilla_mm_agent_lookback_period,
                subscribe_num_levels=vanilla_mm_agent_subscribe_num_levels,
                state_buffer_length=vanilla_mm_agent_state_buffer_length,
                market_data_buffer_length=vanilla_mm_agent_market_data_buffer_length,
                first_interval=vanilla_mm_agent_first_interval,
                log_orders=log_orders,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
            for j in range(agent_count, agent_count + num_vanilla_mm_agent)
        ]
    )
    agent_count += num_vanilla_mm_agent
    agent_types.extend(["VanillaMarketMakerAgent"])

    # 6) Perturbation Agent (here Aggressive BUY - 1 Wakeup - 95% POV)
    perturbation_agent_wakeup_interval_generator = ConstantTimeGenerator(
        step_duration=str_to_ns("00:00:10")
    )
    perturbation_agent_order_size_generator = ConstantOrderSizeGenerator(
        order_size=perturbation_agent_order_size
    )
    perturbation_agent_subscribe_freq = 1e8
    perturbation_agent_lookback_period = 0
    perturbation_agent_subscribe_num_levels = 1000  # need whole OB for computation
    perturbation_agent_state_buffer_length = 1
    perturbation_agent_market_data_buffer_length = 1
    perturbation_agent_first_interval = str_to_ns(
        "00:00:00"
    )  # perturbation comes after 30 minutes

    agents.extend(
        [
            PerturbationAgent(
                id=j,
                symbol=symbol,
                starting_cash=starting_cash,
                wakeup_interval_generator=perturbation_agent_wakeup_interval_generator,
                order_size_generator=perturbation_agent_order_size_generator,
                subscribe_freq=perturbation_agent_subscribe_freq,
                lookback_period=perturbation_agent_lookback_period,
                subscribe_num_levels=perturbation_agent_subscribe_num_levels,
                state_buffer_length=perturbation_agent_state_buffer_length,
                market_data_buffer_length=perturbation_agent_market_data_buffer_length,
                first_interval=perturbation_agent_first_interval,
                log_orders=log_orders,
                direction=perturbation_agent_direction,
                perturbation_type=perturbation_agent_perturbation_type,
                perturbation_order=perturbation_agent_perturbation_order,
                pov_size=perturbation_agent_pov_size,
                random_state=np.random.RandomState(
                    seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                ),
            )
            for j in range(agent_count, agent_count + num_perturbation_agent)
        ]
    )
    agent_count += num_perturbation_agent
    agent_types.extend(["PerturbationAgent"])

    # extract kernel seed here to reproduce the state of random generator in old version
    random_state_kernel = np.random.RandomState(
        seed=np.random.randint(low=0, high=2**32, dtype="uint64")
    )
    # LATENCY

    # All agents sit on line from Seattle to NYC
    nyc_to_seattle_meters = 3866660

    latency_model = generate_latency_model(
        agent_count=agent_count,
        latency_type="deterministic",
        deterministic_distance=nyc_to_seattle_meters,
    )

    # TODO: no latency model or better model with considerations
    default_computation_delay = 50  # 50 nanoseconds

    ##kernel args
    kernelStartTime = historical_date
    kernelStopTime = mkt_close + str_to_ns("00:01:00")

    return {
        "start_time": kernelStartTime,
        "stop_time": kernelStopTime,
        "agents": agents,
        "agent_latency_model": latency_model,
        "default_computation_delay": default_computation_delay,
        "custom_properties": {"oracle": oracle},
        "random_state_kernel": random_state_kernel,
        "stdout_log_level": stdout_log_level,
    }
