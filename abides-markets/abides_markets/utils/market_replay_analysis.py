from abides_core.utils import custom_eq, ns_date, datetime_str_to_ns
from .itch_to_stream import enforce_schema
import pandas as pd
import numpy as np


def itch_l3_format_exclude_ids(data, excluded_ids):
    data_excl = data.copy()
    data_excl = enforce_schema(
        data_excl,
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
    data_excl = data_excl[-data_excl.reference.isin(excluded_ids)]
    data_excl = data_excl.drop(["printable", "stock"], axis=1)
    data_excl = data_excl.reset_index(drop=True)
    data_excl.loc[-data_excl["price"].isnull(), "price"] = (
        (data_excl.loc[-data_excl["price"].isnull(), "price"] / 1e2).astype(int) * 1e2
    ).astype(
        int
    )  ### temp fix
    return data_excl


def end_state_to_l3_itch(end_state):
    history_l3 = pd.DataFrame(end_state["agents"][0].order_books["ABM"].history)

    if "tag" in history_l3.columns:
        history_l3.loc[history_l3.tag == "auctionFill", "type"] = "EXEC"
        history_l3.loc[history_l3.tag == "auctionFill", "quantity"] = history_l3.loc[
            history_l3.tag == "auctionFill", "metadata"
        ].apply(lambda x: x["quantity"])
        history_l3.loc[history_l3.tag == "auctionFill", "price"] = history_l3.loc[
            history_l3.tag == "auctionFill", "metadata"
        ].apply(lambda x: x["price"])

    if len(history_l3[history_l3.type == "REPLACE"]) > 0:
        history_l3.loc[history_l3.type == "REPLACE", "order_id"] = history_l3.loc[
            history_l3.type == "REPLACE", "old_order_id"
        ]
    else:
        history_l3["new_order_id"] = np.nan
    history_l3.loc[history_l3.type == "EXEC", "side"] = np.nan

    history_l3["type"] = history_l3["type"].replace(
        {
            "LIMIT": "ADD",
            "CANCEL_PARTIAL": "CANCEL",
            "CANCEL": "DELETE",
            "EXEC": "EXECUTE",
            # "MODIFY":"CANCEL"### not 100% sure, there might be actual order modifications
        }
    )
    history_l3["side"] = history_l3["side"].replace({"ASK": "S", "BID": "B"})
    history_l3["time"] = history_l3["time"] - ns_date(history_l3["time"])
    history_l3["price"] = history_l3["price"] * 100

    history_l3 = history_l3[
        ["time", "type", "order_id", "side", "quantity", "price", "new_order_id"]
    ]
    return history_l3


def is_mr_l3_eq(data, excluded_ids, end_state):
    original_l3 = itch_l3_format_exclude_ids(data, excluded_ids)
    abides_simulation_l3 = end_state_to_l3_itch(end_state)
    if original_l3.values.shape != abides_simulation_l3.values.shape:
        return False
    return np.prod(custom_eq(original_l3.values, abides_simulation_l3.values)) == 1
