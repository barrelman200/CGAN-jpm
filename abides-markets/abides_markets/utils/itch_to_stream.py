import datetime as dt

import pandas as pd
import numpy as np

from ..orders import Side
from abides_core import abides
from abides_core.utils import ns_date, str_to_ns, parse_logs_df
from ..configs import market_replay


def tag_auction_executions(data, cross_trade):
    if not isinstance(cross_trade, pd.DataFrame) and (cross_trade == None):
        data["is_auction_exec"] = np.nan
        return data
    data = data.copy()
    auction_print_times = cross_trade.timestamp.tolist()
    data.loc[
        (data.timestamp.isin(auction_print_times) & (data.printable == "N")),
        "is_auction_exec",
    ] = True
    data.loc[data.is_auction_exec == True, "type"] = "CANCEL"
    return data


def tag_price_to_comply(data):
    data = data.copy()
    joined = data[data.type == "EXECUTE"].merge(
        data[data.type == "ADD"][["reference", "price", "side"]],
        how="left",
        on="reference",
        suffixes=("_exec", "_add"),
    )
    joined = joined.merge(
        data[data.type == "REPLACE"][["new_reference", "price", "side"]].rename(
            columns={
                "side": "side_repl",
                "price": "price_repl",
                "new_reference": "reference",
            }
        ),
        how="left",
        on="reference",
        suffixes=("_exec", "_repl"),
    )
    ptc_ids_add = (
        joined[
            (-joined.price_exec.isnull())
            & (
                (
                    joined.side_add.apply(lambda x: 1 if x == "B" else -1)
                    * (joined.price_exec - joined.price_add)
                )
                == 100
            )
        ]
        .reference.unique()
        .tolist()
    )
    ptc_ids_repl = (
        joined[
            (-joined.price_exec.isnull())
            & (
                (
                    joined.side_repl.apply(lambda x: 1 if x == "B" else -1)
                    * (joined.price_exec - joined.price_repl)
                )
                == 100
            )
        ]
        .reference.unique()
        .tolist()
    )
    data.loc[
        (data.type.isin(["ADD"]) & (data.reference.isin(ptc_ids_add))), "is_ptc"
    ] = True
    data.loc[
        (data.type.isin(["REPLACE"]) & (data.new_reference.isin(ptc_ids_repl))),
        "is_ptc",
    ] = True
    return data


def get_replace_origin(data):
    if not "REPLACE" in data.type.unique():
        data["reference_old"] = np.nan
        return data
    data = data.copy()
    test = data[data.type == "REPLACE"].merge(
        data[data.type == "ADD"][["reference", "side"]], how="left", on="reference"
    )
    dbase = dict(
        (d["reference"], [d["new_reference"]])
        for d in test[-test.side_y.isnull()][["reference", "new_reference"]].to_dict(
            orient="records"
        )
    )
    d2 = dict(
        (d["reference"], d["new_reference"])
        for d in test[test.side_y.isnull()][["reference", "new_reference"]].to_dict(
            orient="records"
        )
    )
    ##
    for k, v in dbase.items():
        new_ref = int(v[-1])
        while new_ref != None:
            new_ref = d2.get(new_ref)
            if new_ref != None:
                dbase[k].append(new_ref)
    ##
    orig_add_map = [(vi, k) for k, v in dbase.items() for vi in v]
    orig_add_map_df = pd.DataFrame(orig_add_map, columns=["new_reference", "reference"])
    data = data.merge(
        orig_add_map_df, how="left", on="new_reference", suffixes=("", "_old")
    )
    data = data.merge(
        data[data.type == "ADD"][["reference", "side"]],
        how="left",
        left_on="reference_old",
        right_on="reference",
        suffixes=("", "_joined"),
    )
    data.loc[data.side.isnull(), "side"] = data.loc[data.side.isnull(), "side_joined"]
    data = data.drop(["reference_joined", "side_joined"], axis=1)
    return data


def related_ids(data, references):
    ids_orig = list(
        set(
            references
            + data[data.new_reference.isin(references)].reference_old.unique().tolist()
        )
    )
    ids_common_orig = (
        data[data.reference_old.isin(ids_orig)].reference.unique().tolist()
        + data[data.reference_old.isin(ids_orig)].new_reference.unique().tolist()
    )
    return ids_common_orig


def ids_midday_nonprintable(data, include_related=True):
    if (len(data[data.printable == "N"]) == 0) or (len(data[data.is_ptc == True]) == 0):
        return data
    ids_midday_nonprintable = list(
        set(data[(data.printable == "N")].reference.unique().tolist()).intersection(
            data[data.is_ptc == True]
            .apply(
                lambda x: x["reference"] if x["type"] == "ADD" else x["new_reference"],
                axis=1,
            )
            .unique()
            .tolist()
        )
    )
    if include_related:
        ids_midday_nonprintable = ids_midday_nonprintable + related_ids(
            data, ids_midday_nonprintable
        )
        ids_midday_nonprintable = list(set(ids_midday_nonprintable))
    return ids_midday_nonprintable


def make_market_orders(data):
    data = data.copy()
    data = data.reset_index()
    mkt_orders_df = data[data.type == "EXECUTE"]
    mkt_orders_df.loc[:, "type"] = "MARKET_ORDER"
    mkt_orders_df = mkt_orders_df.merge(
        data[data.type == "ADD"][["reference", "side"]],
        how="left",
        on="reference",
        suffixes=("", "_oppos_ADD"),
    )
    mkt_orders_df = mkt_orders_df.merge(
        data[data.type == "REPLACE"][["new_reference", "side"]],
        how="left",
        left_on="reference",
        right_on="new_reference",
        suffixes=("", "_oppos_REPLACE"),
    )
    mkt_orders_df.loc[
        -mkt_orders_df.side_oppos_ADD.isnull(), "side"
    ] = mkt_orders_df.loc[-mkt_orders_df.side_oppos_ADD.isnull(), "side_oppos_ADD"]
    mkt_orders_df.loc[
        -mkt_orders_df.side_oppos_REPLACE.isnull(), "side"
    ] = mkt_orders_df.loc[
        -mkt_orders_df.side_oppos_REPLACE.isnull(), "side_oppos_REPLACE"
    ]
    mkt_orders_df = mkt_orders_df.drop(
        [
            "side_oppos_ADD",
            "reference",
            "new_reference_oppos_REPLACE",
            "side_oppos_REPLACE",
            "new_reference",
            "reference_old",
        ],
        axis=1,
    )
    mkt_orders_df["side"] = mkt_orders_df["side"].replace({"B": "S", "S": "B"})
    data = data[data.type != "EXECUTE"]
    data = data.append(mkt_orders_df)
    data = data.sort_values(by="index")
    data = data.drop(["index"], axis=1)
    return data


def tag_force_increasing_id(orders_df):
    orders_df = orders_df.copy()
    date = ns_date(orders_df.timestamp.iloc[0])
    add_premarket = orders_df[
        (orders_df.type == "ADD") & (orders_df.timestamp < date + str_to_ns("09:30:00"))
    ]
    orders_df["force_increasing_id"] = False
    if len(add_premarket) == 0:
        return orders_df
    id_last_premarket = add_premarket.reference.iloc[-1]
    orders_df.loc[
        (orders_df.type == "ADD")
        & (orders_df.timestamp > date + str_to_ns("09:30:00"))
        & (orders_df.reference < id_last_premarket),
        "force_increasing_id",
    ] = True
    return orders_df


def enforce_schema(df, required_cols):
    df = df.copy()
    missing_cols = [c for c in required_cols if not c in df.columns]
    for c in missing_cols:
        df[c] = np.nan
    return df


def itch_to_stream(
    orders_df,
    cross_trades,
    date,
    post_only_ids={"ADD": [], "REPLACE": []},
    is_pre_process_mode=False,
):
    orders_df = orders_df.copy()
    cross_trades = (
        cross_trades
        if (not isinstance(cross_trades, pd.DataFrame) and (cross_trades == None))
        else cross_trades.copy()
    )
    ## add common columns if necessary to ensure consistent schema
    orders_df = enforce_schema(
        orders_df,
        [
            "timestamp",
            "stock",
            "type",
            "reference",
            "side",
            "shares",
            "price",
            "printable",
            "new_reference",
        ],
    )
    ## convert date to ns unix timestamp and add it to ns from midnight timestamp
    date_ns = pd.Timestamp(date).value
    orders_df["timestamp"] = orders_df.timestamp + date_ns
    if isinstance(cross_trades, pd.DataFrame) and len(cross_trades) > 0:
        cross_trades["timestamp"] = cross_trades.timestamp + date_ns
    ## back execution side from original ADD message
    orders_df = get_replace_origin(orders_df)
    ## tag executions where the order was in the book but crossed with auction
    orders_df = tag_auction_executions(orders_df, cross_trades)
    ## tag orders that are price to comply orders
    orders_df = tag_price_to_comply(orders_df)
    ## remove non auction non printable orders (very rare, can't explain them at the moment)
    exclude_ids = ids_midday_nonprintable(orders_df)
    orders_df = orders_df[-orders_df.reference.isin(exclude_ids)]
    ## transform executions into opposite side market orders
    orders_df = make_market_orders(orders_df)
    ## put prices in cents
    orders_df.loc[-orders_df["price"].isnull(), "price"] = (
        orders_df.loc[-orders_df["price"].isnull(), "price"] / 1e2
    ).astype(int)
    ## tag orders that need to be inserted based on id because come from previous days
    orders_df = tag_force_increasing_id(orders_df)
    ## handling of post only orders
    ## preprocessing mode: tag ADD and REPLACE messages with a flag, matching is deactivated and logs if these are found
    if is_pre_process_mode:
        orders_df.loc[(orders_df.type == "ADD"), "tag"] = "MR_preprocess_ADD"
        orders_df.loc[(orders_df.type == "REPLACE"), "tag"] = "MR_preprocess_REPLACE"
    ## non preprocessing mode: cases logged in preprocess mode are interpreted as post only orders
    else:
        orders_df.loc[
            (
                orders_df.reference.isin(post_only_ids["ADD"])
                & (orders_df.type == "ADD")
            ),
            "is_post_only",
        ] = True
        orders_df.loc[
            (
                orders_df.new_reference.isin(post_only_ids["REPLACE"])
                & (orders_df.type == "REPLACE")
            ),
            "is_post_only",
        ] = True
    ## replace message type convention to make it more explicit
    orders_df["type"] = orders_df["type"].replace(
        {
            "ADD": "ADD_LIMIT_ORDER",
            "CANCEL": "CANCEL_PARTIAL_ORDER",
            "DELETE": "CANCEL_FULL_ORDER",
            "REPLACE": "REPLACE_LIMIT_ORDER",
        }
    )
    ## rename columns to make naming more explicit
    orders_df = orders_df.rename(
        columns={
            "reference": "ORDER_ID",
            "type": "TYPE",
            "shares": "SIZE",
            "side": "BUY_SELL_FLAG",
            "price": "PRICE",
            "new_reference": "NEW_ORDER_ID",
        }
    )
    ## replace string side by side objects used in abides
    orders_df["BUY_SELL_FLAG"] = orders_df["BUY_SELL_FLAG"].replace(
        {"B": Side.BID, "S": Side.ASK}
    )
    ## make prices int
    orders_df.loc[:, "PRICE"] = orders_df.loc[:, "PRICE"].astype("Int64")
    ## only keep necessary fields
    orders_df = orders_df[
        [
            "stock",
            "timestamp",
            "ORDER_ID",
            "NEW_ORDER_ID",
            "TYPE",
            "BUY_SELL_FLAG",
            "SIZE",
            "PRICE",
            "is_auction_exec",
            "is_ptc",
            "printable",
            "force_increasing_id",
            "reference_old",
        ]
        + (["tag"] if is_pre_process_mode else ["is_post_only"])
    ]
    orders_df["BUY_SELL_FLAG"] = orders_df["BUY_SELL_FLAG"].replace(
        {"B": Side.BID, "S": Side.ASK}
    )
    ## convert dataframe into a list of list of dictionnaries
    ## the sublists contain messages with the same timestamps, messages are represented as dictionnaries
    orders_list = [
        g.to_dict(orient="records") for k, g in orders_df.groupby("timestamp")
    ]
    return {"stream": orders_list, "stream_df": orders_df, "excluded_ids": exclude_ids}


def pre_process_run(
    orders_df, cross_trades, date, no_post_only=False, log_dir="MR_preprocess"
):
    if no_post_only:
        return itch_to_stream(orders_df, cross_trades, date, is_pre_process_mode=False)

    result_dict = itch_to_stream(
        orders_df, cross_trades, date, is_pre_process_mode=True
    )
    messages, messages_df = result_dict["stream"], result_dict["stream_df"]
    config_parameters = {
        "seed": 1,
        "end_time": "23:59:00",
        "stream": messages,
        "date": date,
    }
    config_state = market_replay.build_config(**config_parameters)
    end_state = abides.run(config_state, log_dir=log_dir)
    logs_df = parse_logs_df(end_state)
    post_only_ids = {
        "ADD": logs_df[logs_df.EventType == "MR_preprocess_ADD_POST_ONLY"]
        .order_id.unique()
        .tolist(),
        "REPLACE": logs_df[logs_df.EventType == "MR_preprocess_REPLACE_POST_ONLY"]
        .order_id.unique()
        .tolist(),
    }
    result_dict = itch_to_stream(
        orders_df, cross_trades, date, post_only_ids, is_pre_process_mode=False
    )
    return result_dict


def formatting(orders_df):
    orders_df = orders_df.copy()
    orders_df["type"] = orders_df["type"].replace(
        {
            "ADD": "ADD_LIMIT_ORDER",
            "CANCEL": "CANCEL_PARTIAL_ORDER",
            "DELETE": "CANCEL_FULL_ORDER",
            "REPLACE": "REPLACE_LIMIT_ORDER",
        }
    )
    ## rename columns to make naming more explicit
    orders_df = orders_df.rename(
        columns={
            "reference": "ORDER_ID",
            "type": "TYPE",
            "shares": "SIZE",
            "side": "BUY_SELL_FLAG",
            "price": "PRICE",
            "new_reference": "NEW_ORDER_ID",
        }
    )
    ## replace string side by side objects used in abides
    orders_df["BUY_SELL_FLAG"] = orders_df["BUY_SELL_FLAG"].replace(
        {"B": Side.BID, "S": Side.ASK}
    )
    ## make prices int
    orders_df.loc[:, "PRICE"] = orders_df.loc[:, "PRICE"].astype("Int64")
    return orders_df
