import pandas as pd
import numpy as np

import abides_markets.utils.itch_to_stream as mr
from abides_markets.utils.market_replay_analysis import is_mr_l3_eq
from abides_markets.configs import market_replay
import abides_core.abides as abides
from abides_core.utils import ns_date, str_to_ns, datetime_str_to_ns, fmt_ts


## general running + test function that takes l3 stream as input
def mr_tester(data, cross_trade):
    date = "2020-01-01"
    result_dict = mr.pre_process_run(data, cross_trade, date=date)
    messages = result_dict["stream"]
    config_parameters = {
        "seed": 1,
        "book_log_depth": 20,
        # "start_time":"00:00:00",
        "end_time": "23:59:00",  # "15:00:00",
        "stream": messages,
        "date": date,
    }
    config_state = market_replay.build_config(**config_parameters)
    end_state = abides.run(config_state, log_dir="ayTestMR")
    excluded_ids = result_dict["excluded_ids"]
    return is_mr_l3_eq(data, excluded_ids, end_state)


## simple adding limit order, replacing and executing
def test_mr_LO_EXEC_REPLACE():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 0,
            "side": "B",
            "shares": 100,
            "price": 10700,
        },
        {
            "timestamp": str_to_ns("08:30:01"),
            "stock": "fake",
            "type": "ADD",
            "reference": 1,
            "side": "B",
            "shares": 25,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:30:02"),
            "stock": "fake",
            "type": "REPLACE",
            "reference": 0,
            "new_reference": 2,
            "shares": 100,
            "price": 10800,
        },
        {
            "timestamp": str_to_ns("08:30:03"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 1,
            "shares": 25,
        },
    ]
    data = pd.DataFrame(data)
    cross_trade = None
    assert mr_tester(data, cross_trade)


## price to comply
def test_mr_ptc():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 0,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:30:01"),
            "stock": "fake",
            "type": "ADD",
            "reference": 1,
            "side": "B",
            "shares": 25,
            "price": 10000,
        },
        {
            "timestamp": str_to_ns("08:30:03"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 0,
            "shares": 50,
            "price": 10900,
        },
    ]
    data = pd.DataFrame(data)
    cross_trade = None
    assert mr_tester(data, cross_trade)


## post only
def test_mr_post_only():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 0,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:30:01"),
            "stock": "fake",
            "type": "ADD",
            "reference": 1,
            "side": "B",
            "shares": 25,
            "price": 10000,
        },
        {
            "timestamp": str_to_ns("08:30:02"),
            "stock": "fake",
            "type": "ADD",
            "reference": 2,
            "side": "B",
            "shares": 31,
            "price": 10900,
        },
        {
            "timestamp": str_to_ns("08:30:03"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 0,
            "shares": 50,
            "price": 10900,
        },
    ]
    data = pd.DataFrame(data)
    cross_trade = None
    assert mr_tester(data, cross_trade)


## auction fill
def test_mr_auction_fill():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 0,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("09:30:01"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 0,
            "shares": 50,
            "price": 12000,
            "printable": "N",
        },
    ]
    data = pd.DataFrame(data)

    cross_trade = [
        {
            "timestamp": str_to_ns("09:30:01"),
            "stock": "fake",
            "shares": 0,
            "match_number": 100,
            "cross_price": 12000,
            "cross_type": "NasdaqOpeningCross",
        }
    ]
    cross_trade = pd.DataFrame(cross_trade)
    assert mr_tester(data, cross_trade)


## insert GTC market hours only from prev day after open
def test_mr_gtc_insert():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 10,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("09:30:05"),
            "stock": "fake",
            "type": "ADD",
            "reference": 1,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("09:40:01"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 1,
            "shares": 50,
        },
    ]
    data = pd.DataFrame(data)
    cross_trade = None
    assert mr_tester(data, cross_trade)


## cancel
def test_mr_cancel():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 1,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:30:05"),
            "stock": "fake",
            "type": "ADD",
            "reference": 2,
            "side": "S",
            "shares": 50,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:31:05"),
            "stock": "fake",
            "type": "CANCEL",
            "reference": 1,
            "shares": 75,
        },
        {
            "timestamp": str_to_ns("09:40:01"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 1,
            "shares": 25,
        },
        {
            "timestamp": str_to_ns("09:40:01"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 2,
            "shares": 25,
        },
    ]
    data = pd.DataFrame(data)
    cross_trade = None
    assert mr_tester(data, cross_trade)


## delete
def test_mr_delete():
    data = [
        {
            "timestamp": str_to_ns("08:30:00"),
            "stock": "fake",
            "type": "ADD",
            "reference": 1,
            "side": "S",
            "shares": 100,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:30:05"),
            "stock": "fake",
            "type": "ADD",
            "reference": 2,
            "side": "S",
            "shares": 50,
            "price": 11000,
        },
        {
            "timestamp": str_to_ns("08:31:05"),
            "stock": "fake",
            "type": "DELETE",
            "reference": 1,
        },
        {
            "timestamp": str_to_ns("09:40:01"),
            "stock": "fake",
            "type": "EXECUTE",
            "reference": 2,
            "shares": 25,
        },
    ]
    data = pd.DataFrame(data)
    cross_trade = None
    assert mr_tester(data, cross_trade)
