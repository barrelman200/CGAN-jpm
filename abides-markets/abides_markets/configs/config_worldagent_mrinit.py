import pickle
import numpy as np
import pandas as pd
import importlib
from importlib import reload

from abides_core.utils import str_to_ns, datetime_str_to_ns
from abides_markets.agents import ExchangeAgent, MarketReplayAgent
from abides_markets.agents.metamorph_trading_agent import MetamorphTradingAgent
from abides_markets.agents.twap_ay import TwapAy
from abides_markets.agents.twap_ay2 import TWAPAy2
from abides_markets.orders import Side
from abides_core.latency_model import generate_latency_model

NanosecondTime = int


########################################################################################################################
############################################### GENERAL CONFIG #########################################################


def build_config(
    ticker="ABM",
    historical_date="20200603",
    start_time="00:04:00",
    end_time="10:15:00",
    exchange_log_orders=True,
    log_orders=True,
    book_logging=True,
    book_log_depth=10,
    #   seed=int(NanosecondTime.now().timestamp() * 1000000) % (2 ** 32 - 1),
    seed=1,
    stdout_log_level="INFO",
    ##
    start_time_worldagent="09:45:00",
    worldagent_version=1,
    action_frequency=1e9,
    init_action_list=[],
    ##
    stream_mr=None,
    start_time_mr="00:00:00",
    end_time_mr="09:45:00",
    ##
    perturbation_agent=False,
    perturbation_type="twap1",
    perturbation_start="10:00:00",
    perturbation_end="10:09:00",
    perturbation_time_period="00:01:00",
    perturbation_total_qty=1000,
    perturbation_side=Side.BID,
    passive_depth_from_near=0,
    gan_model_epoch=None,
):

    if "gan" in worldagent_version:
        # here we work under the assumption that the version is called something like "gan-{folder}"
        WorldAgent = importlib.import_module(
            "abides_markets.agents.gan.{}.worldagent_vgan".format(
                worldagent_version.replace("gan-", "")
            )
        ).GANWorldAgent
    else:
        raise ValueError("unvalid worldagent version")
    symbol = ticker

    ##setting numpy seed
    np.random.seed(seed)

    ########################################################################################################################
    ############################################### AGENTS CONFIG ##########################################################

    # Historical date to simulate.
    historical_date = datetime_str_to_ns(historical_date)
    # mkt_open = historical_date + pd.to_timedelta(args["start_time"].strftime('%H:%M:%S'))
    # mkt_close = historical_date + pd.to_timedelta(args["end_time"].strftime('%H:%M:%S'))
    mkt_open = historical_date + str_to_ns(start_time)
    mkt_close = historical_date + str_to_ns(end_time)
    start_time_mr = historical_date + str_to_ns(start_time_mr)
    end_time_mr = historical_date + str_to_ns(end_time_mr)
    start_time_worldagent = historical_date + str_to_ns(start_time_worldagent)
    agent_count, agents, agent_types = 0, [], []

    # Hyperparameters
    starting_cash = 10000000  # Cash in this simulator is always in CENTS.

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
                book_logging=book_logging,
                book_log_depth=book_log_depth,
                log_orders=exchange_log_orders,
                pipeline_delay=0,
                computation_delay=0,
                stream_history=25_000,
            )
        ]
    )
    agent_types.extend("ExchangeAgent")
    agent_count += 1

    # 2) World agent
    mr_agent = MarketReplayAgent(
        id=1,
        symbol=ticker,
        log_orders=True,
        end_time=end_time_mr,
        stream=stream_mr,
        starting_cash=starting_cash,
        random_state=np.random.RandomState(
            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
        ),
    )
    if "gan" in worldagent_version:
        world_agent = WorldAgent(
            id=1,
            symbol=ticker,
            starting_cash=starting_cash,
            agent_start=start_time_worldagent,
            use_get_wake_frequency=False,
            random_state=np.random.RandomState(
                seed=np.random.randint(low=0, high=2**32, dtype="uint64")
            ),
            gan_model_epoch=gan_model_epoch,
        )
    else:
        world_agent = WorldAgent(
            id=1,
            symbol=ticker,
            starting_cash=starting_cash,
            # init_action_list=[],
            agent_start=start_time_worldagent,
            # wakeup_interval_generator=ConstantTimeGenerator(action_frequency),
            use_get_wake_frequency=False,
            random_state=np.random.RandomState(
                seed=np.random.randint(low=0, high=2**32, dtype="uint64")
            ),
        )
    agents.extend(
        [
            MetamorphTradingAgent(
                id=1,
                sub_agents_tuples=[
                    (mr_agent, start_time_mr),
                    (world_agent, start_time_worldagent),
                ],
            )
        ]
    )
    agent_types.extend("MetamorphTradingAgent")

    agent_count += 1

    ####
    if perturbation_agent == True:
        if perturbation_type == "twap1":
            agents.extend(
                [
                    TwapAy(
                        id=2,
                        random_state=np.random.RandomState(
                            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                        ),
                        symbol=ticker,
                        log_orders=True,
                        wakeup_time_horizon=[
                            str_to_ns(perturbation_start) + historical_date,
                            str_to_ns(perturbation_end) + historical_date,
                        ],
                        wakeup_time_period=str_to_ns(perturbation_time_period),
                        total_qty=perturbation_total_qty,
                        side=perturbation_side,
                    )
                ]
            )
        elif perturbation_type == "twap2":
            agents.extend(
                [
                    TWAPAy2(
                        id=2,
                        random_state=np.random.RandomState(
                            seed=np.random.randint(low=0, high=2**32, dtype="uint64")
                        ),
                        symbol=ticker,
                        log_orders=True,
                        passive_wait_pct=0.9,
                        passive_depth_from_near=passive_depth_from_near,
                        wakeup_time_horizon=[
                            str_to_ns(perturbation_start) + historical_date,
                            str_to_ns(perturbation_end) + historical_date,
                        ],
                        wakeup_time_period=str_to_ns(perturbation_time_period),
                        subscription_time_period=0,
                        total_qty=perturbation_total_qty,
                        side=perturbation_side,
                    )
                ]
            )
        else:
            raise ValueError("invalid perturbation type")
        agent_types.extend("TWAP")
        agent_count += 1

    # extract kernel seed here to reproduce the state of random generator in old version
    random_state_kernel = np.random.RandomState(
        seed=np.random.randint(low=0, high=2**32, dtype="uint64")
    )
    # LATENCY

    latency_model = generate_latency_model(agent_count, latency_type="no_latency")
    defaultComputationDelay = 0  # 50  # 50 nanoseconds

    ##kernel args
    kernelStartTime = historical_date
    kernelStopTime = mkt_close + str_to_ns("00:01:00")

    return {
        "start_time": kernelStartTime,
        "stop_time": kernelStopTime,
        "agents": agents,
        "agent_latency_model": latency_model,
        "default_computation_delay": defaultComputationDelay,
        "custom_properties": {"oracle": None},
        "random_state_kernel": random_state_kernel,
        "stdout_log_level": stdout_log_level,
    }
