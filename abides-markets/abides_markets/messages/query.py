import pandas as pd 

from abc import ABC
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from abides_core import Message


@dataclass
class QueryMsg(Message, ABC):
    symbol: str


@dataclass
class QueryResponseMsg(Message, ABC):
    symbol: str
    mkt_closed: bool


@dataclass
class QueryLastTradeMsg(QueryMsg):
    # Inherited Fields:
    # symbol: str
    pass


@dataclass
class QueryLastTradeResponseMsg(QueryResponseMsg):
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    last_trade: Optional[int]


@dataclass
class QuerySpreadMsg(QueryMsg):
    # Inherited Fields:
    # symbol: str
    depth: int


@dataclass
class QuerySpreadResponseMsg(QueryResponseMsg):
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    depth: int
    bids: List[Tuple[int, int]]
    asks: List[Tuple[int, int]]
    last_trade: Optional[int]


@dataclass
class QueryOrderStreamMsg(QueryMsg):
    # Inherited Fields:
    # symbol: str
    length: int


@dataclass
class QueryOrderStreamResponseMsg(QueryResponseMsg):
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    length: int
    orders: List[Dict[str, Any]]


@dataclass
class QueryTransactedVolMsg(QueryMsg):
    # Inherited Fields:
    # symbol: str
    lookback_period: str


@dataclass
class QueryTransactedVolResponseMsg(QueryResponseMsg):
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    bid_volume: int
    ask_volume: int
    lookback : str


@dataclass
class QueryL2Msg(QueryMsg):
    # Inherited Fields:
    # symbol: str
    depth: int


@dataclass
class QueryL2ResponseMsg(QueryResponseMsg):
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    bids: List[Tuple[int, int]]
    asks: List[Tuple[int, int]]


@dataclass
class QueryL3Msg(QueryMsg):
    # Inherited Fields:
    # symbol: str
    depth: int


@dataclass
class QueryL3ResponseMsg(QueryResponseMsg):
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    bids: List[Tuple[int, List[int]]]
    asks: List[Tuple[int, List[int]]]


### WGAN queries ###


@dataclass
class QueryMarketSnapshotsMsg(QueryMsg):
    """
    This message requests the creation or cancellation of a subscription to the history
        of market data from an ``ExchangeAgent``.

    Attributes:
        Inherited Fields //
        nlevels (int): The number of levels to get from L2 data 
    """
    # Inherited Fields:
    # symbol: str
    nlevels : int = 20


@dataclass
class QueryMarketSnapshotsResponseMsg(QueryResponseMsg):
    """

    This message returns the Market history/snapshots from the orderbook 
    In particular, given a nlevels (int) this message contains the latest snapshots of the market:  
        - L3_itch data (orders)
        - L1 data (best bid and ask)
        - L2 data up to level N  

    Attributes:
        Inherited Fields //
        L3_itch (dict): The L3_itch of the orderbook 
        L1_snapshots (dict): The L1 snapshots of the orderbook
        L2_snapshots (dict): The L2 snapshots of the orderbook
        nlevels (int): The number of levels of L2 snapshots 
    """
    # Inherited Fields:
    # symbol: str
    # mkt_closed: bool
    L3_itch : dict 
    L1_snapshots : dict 
    L2_snapshots : dict
    cancellation_queue_positions : pd.DataFrame 
    nlevels : int
    
