import pandas as pd 
import numpy as np 

def kdb_lj(left, right, **merge_args):
    left = left.copy()
    right = right.copy()
    common_cols = [c for c in left.columns if c in right.columns]
    if "on" in merge_args.keys():
        merge_args["left_on"] = merge_args["on"]
        merge_args["right_on"] = merge_args["on"]
        common_cols.remove(merge_args["on"])
        del merge_args["on"]
    joined = left.merge(right, how="left", suffixes=("", "_fromright"), **merge_args)
    if len(common_cols) > 0:
        joined = joined.set_index(merge_args["left_on"])
        right = right.set_index(merge_args["right_on"])
        joined.loc[right.index.intersection(joined.index), common_cols] = right.loc[
            right.index.intersection(joined.index), common_cols
        ]
        joined = joined.drop([c + "_fromright" for c in common_cols], axis=1)
        joined = joined.reset_index()
    return joined


def update_more_cols(full_df_old, dfi_old, dfi_new):
    assert np.all(dfi_old.index == dfi_new.index)
    orig_index = full_df_old.index
    rest = full_df_old[~full_df_old.index.isin(dfi_old.index)]
    full_df_old = pd.concat([rest, dfi_new])
    full_df_old = full_df_old.loc[orig_index]
    return full_df_old

def enrich_cancellations_orig(stream_df):
    stream_df = stream_df.copy().reset_index()
    origins_add = stream_df[stream_df.TYPE.isin(["ADD_LIMIT_ORDER"])][
        ["ORDER_ID", "SIZE", "PRICE", "BUY_SELL_FLAG", "index", "timestamp"]
    ]
    origins_add = origins_add.rename(columns={"index": "orig_tick_time"})
    origins_replace = stream_df[stream_df.TYPE.isin(["REPLACE_LIMIT_ORDER"])][
        ["NEW_ORDER_ID", "SIZE", "PRICE", "BUY_SELL_FLAG", "index", "timestamp"]
    ]
    origins_replace = origins_replace.rename(
        columns={"NEW_ORDER_ID": "ORDER_ID", "index": "orig_tick_time"}
    )
    origins = pd.concat([origins_add, origins_replace])
    cancels = stream_df.loc[stream_df["TYPE"] == "CANCEL_FULL_ORDER", :]
    cancels_enriched = stream_df.loc[stream_df["TYPE"] == "CANCEL_FULL_ORDER", :].merge(
        origins, how="left", on="ORDER_ID", suffixes=("", "_orig")
    )
    cancels_enriched["BUY_SELL_FLAG"] = cancels_enriched["BUY_SELL_FLAG_orig"]
    cancels_enriched = cancels_enriched.set_index("index")
    # return stream_df.loc[stream_df["TYPE"]=="CANCEL_FULL_ORDER",:]
    stream_df = stream_df.drop(["index"], axis=1)
    stream_df = update_more_cols(stream_df, cancels, cancels_enriched)
    return stream_df


def enrich_replace_orig(stream_df):
    stream_df = stream_df.copy().reset_index()
    origins_add = stream_df[stream_df.TYPE.isin(["ADD_LIMIT_ORDER"])][
        ["ORDER_ID", "SIZE", "PRICE", "BUY_SELL_FLAG", "index", "timestamp"]
    ]
    origins_add = origins_add.rename(columns={"index": "orig_tick_time"})
    origins_replace = stream_df[stream_df.TYPE.isin(["REPLACE_LIMIT_ORDER"])][
        ["NEW_ORDER_ID", "SIZE", "PRICE", "BUY_SELL_FLAG", "index", "timestamp"]
    ]
    origins_replace = origins_replace.rename(
        columns={"NEW_ORDER_ID": "ORDER_ID", "index": "orig_tick_time"}
    )
    origins = pd.concat([origins_add, origins_replace])
    origins = origins.rename(
        columns=dict(
            (c, c + "_orig") for c in ["SIZE", "PRICE", "BUY_SELL_FLAG", "timestamp"]
        )
    )
    replace = stream_df.loc[stream_df["TYPE"] == "REPLACE_LIMIT_ORDER", :]
    # replace_enriched = stream_df.loc[stream_df["TYPE"]=="REPLACE_LIMIT_ORDER",:].merge( origins,how="left", on="ORDER_ID", suffixes=("","_orig"))
    replace_enriched = kdb_lj(
        stream_df.loc[stream_df["TYPE"] == "REPLACE_LIMIT_ORDER", :],
        origins,
        on="ORDER_ID",
    )
    replace_enriched["BUY_SELL_FLAG"] = replace_enriched["BUY_SELL_FLAG_orig"]
    replace_enriched = replace_enriched.set_index("index")
    # return stream_df.loc[stream_df["TYPE"]=="CANCEL_FULL_ORDER",:]
    # breako
    stream_df = stream_df.drop(["index"], axis=1)
    stream_df = update_more_cols(stream_df, replace, replace_enriched)
    return stream_df



def enrich_replace_orig(stream_df):
    stream_df = stream_df.copy().reset_index()
    origins_add = stream_df[stream_df.TYPE.isin(["ADD_LIMIT_ORDER"])][
        ["ORDER_ID", "SIZE", "PRICE", "BUY_SELL_FLAG", "index", "timestamp"]
    ]
    origins_add = origins_add.rename(columns={"index": "orig_tick_time"})
    origins_replace = stream_df[stream_df.TYPE.isin(["REPLACE_LIMIT_ORDER"])][
        ["NEW_ORDER_ID", "SIZE", "PRICE", "BUY_SELL_FLAG", "index", "timestamp"]
    ]
    origins_replace = origins_replace.rename(
        columns={"NEW_ORDER_ID": "ORDER_ID", "index": "orig_tick_time"}
    )
    origins = pd.concat([origins_add, origins_replace])
    origins = origins.rename(
        columns=dict(
            (c, c + "_orig") for c in ["SIZE", "PRICE", "BUY_SELL_FLAG", "timestamp"]
        )
    )
    replace = stream_df.loc[stream_df["TYPE"] == "REPLACE_LIMIT_ORDER", :]
    # replace_enriched = stream_df.loc[stream_df["TYPE"]=="REPLACE_LIMIT_ORDER",:].merge( origins,how="left", on="ORDER_ID", suffixes=("","_orig"))
    replace_enriched = kdb_lj(
        stream_df.loc[stream_df["TYPE"] == "REPLACE_LIMIT_ORDER", :],
        origins,
        on="ORDER_ID",
    )
    replace_enriched["BUY_SELL_FLAG"] = replace_enriched["BUY_SELL_FLAG_orig"]
    replace_enriched = replace_enriched.set_index("index")
    # return stream_df.loc[stream_df["TYPE"]=="CANCEL_FULL_ORDER",:]
    # breako
    stream_df = stream_df.drop(["index"], axis=1)
    stream_df = update_more_cols(stream_df, replace, replace_enriched)
    return stream_df
    