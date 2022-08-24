# ABM_MR (Synthetic Market Replay Configuration):
# - 1     Exchange Agent
# - 1     ABMMarketReplayAgent
from typing import Any, Dict

import numpy as np
import pandas as pd

from abides_core.latency_model import generate_latency_model
from abides_core.utils import str_to_ns
from abides_markets.agents import ExchangeAgent, MarketReplayAgent


########################################################################################################################
############################################### GENERAL CONFIG #########################################################


def build_config(
    stream: pd.DataFrame,
    seed: int = int(pd.Timestamp.now().timestamp() * 1000000) % (2**32 - 1),
    date: str = "20210205",
    end_time: int = "10:00:00",
    stdout_log_level: str = "INFO",
    debug_mode: bool = True,  # if True log everything
    ticker: str = "ABM",
    starting_cash: int = 10000000,  # Cash in this simulator is always in CENTS.
    # 1) Exchange Agent
    book_logging=True,
    book_log_depth=10,
    stream_history_length: int = 500,
    exchange_log_orders: bool = True,
    log_cancel_queue_position=False,
) -> Dict[str, Any]:
    np.random.seed(seed)

    # date&time
    date = int(pd.to_datetime(date).to_datetime64())
    mkt_open = date + str_to_ns("09:30:00")
    mkt_close = date + str_to_ns(end_time)

    # Agent configuration
    agents = []

    # 1) Exchange Agent
    agents.append(
        ExchangeAgent(
            id=0,
            mkt_open=mkt_open,
            mkt_close=mkt_close,
            symbols=[ticker],
            book_logging=book_logging,
            book_log_depth=book_log_depth,
            log_orders=exchange_log_orders,
            pipeline_delay=0,
            computation_delay=0,
            stream_history=stream_history_length,
            log_cancel_queue_position=log_cancel_queue_position,
            random_state=np.random.RandomState(
                seed=np.random.randint(low=0, high=2**32, dtype="uint64")
            ),
        )
    )

    # 2) Market Replay Agent
    agents.append(
        MarketReplayAgent(
            id=1,
            symbol=ticker,
            log_orders=True,
            end_time=mkt_close,
            stream=stream,
            starting_cash=starting_cash,
            random_state=np.random.RandomState(
                seed=np.random.randint(low=0, high=2**32, dtype="uint64")
            ),
        )
    )

    # LATENCY
    latency = generate_latency_model(len(agents), latency_type="no_latency")
    default_computation_delay = 0  # 50 nanoseconds

    ##kernel args
    kernelStartTime = date
    kernelStopTime = mkt_close + str_to_ns("1min")
    # extract kernel seed here to reproduce the state of random generator in old version
    random_state_kernel = np.random.RandomState(
        seed=np.random.randint(low=0, high=2**32, dtype="uint64")
    )

    return {
        "start_time": kernelStartTime,
        "stop_time": kernelStopTime,
        "agents": agents,
        "agent_latency_model": latency,
        "default_computation_delay": default_computation_delay,
        "custom_properties": {"oracle": None},
        "random_state_kernel": random_state_kernel,
        "stdout_log_level": stdout_log_level,
    }
