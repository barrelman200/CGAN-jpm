import datetime as dt
import logging
from math import exp, sqrt
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .core_oracle import CoreOracle

logger = logging.getLogger(__name__)


class ConstantOracle(CoreOracle):
    def __init__(self, mkt_open, symbols, symbol, random_state=None):
        super().__init__(mkt_open, symbols, random_state)
        self.opening_price = self.get_daily_open_price(symbol, mkt_open)

    def get_observation(self, symbol: str, current_time: pd.Timestamp) -> int:
        return self.opening_price
