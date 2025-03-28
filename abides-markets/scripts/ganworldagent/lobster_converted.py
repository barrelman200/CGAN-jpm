""" This file is responable to load the lobstar into market replay data """
import os
import pickle
import itertools

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from abides_core.utils import datetime_str_to_ns,str_to_ns
from scripts.ganworldagent.worldmodel_evaluation import *
from scripts.ganworldagent import config
from typing import Tuple, Dict

PARSED_L3_COLUMNS = [
    "timestamp",
    "stock",
    "type",
    "reference",
    "side",
    "shares",
    "price",
    "new_reference",
    "printable",
]
LOB_MSG_COLUMNS = ["Time", "Type", "ID", "SIZE", "Price", "Direction", "Ukwn"]
LOB_LEVEL = 10  # NOTE: increase the lob levels to have a more realistic market replay. In lobster we have messages up to that level.
MGS_LOB_FILE = "{}_{}_34200000_57600000_message_" + str(LOB_LEVEL) + ".csv"
ORBK_FILE = "{}_{}_34200000_57600000_orderbook_" + str(LOB_LEVEL) + ".csv"


def load_lob_data(ticker, date, lob_path, only_message=False, price_div=100):

    # load messages
    msg_filename = lob_path + MGS_LOB_FILE.format(ticker, date)
    msg_data = pd.read_csv(msg_filename)
    msg_data.columns = LOB_MSG_COLUMNS[: len(msg_data.columns)]
    msg_data["Price"] = (msg_data["Price"] / price_div).astype(int)

    # if we want just the messages
    if only_message:
        return msg_data

    # load orderbook
    lob_filename = lob_path + ORBK_FILE.format(ticker, date)
    orderbook_data = pd.read_csv(lob_filename)
    orderbook_data.columns = list(
        itertools.chain(
            *[
                [f"pask_{i}", f"vask_{i}", f"pbid_{i}", f"vbid_{i}"]
                for i in range(LOB_LEVEL)
            ]
        )
    )
    price_cols = [x for x in orderbook_data.columns if "p" in x]
    orderbook_data[price_cols] = (orderbook_data[price_cols] / price_div).astype(int)

    # random sample ( just for fast testing )
    # len_sample = len(msg_data) // 20
    # msg_data, orderbook_data = msg_data.sample(len_sample, random_state=1), orderbook_data.sample(len_sample, random_state=1)

    return msg_data, orderbook_data


# Convert LOBSTER DATA TO L3 FORMAT
def lobster_to_replay_data_format(ticker, msg, orderbook, date):
    data = {}

    ### fix msg to replay format
    msg_lob_data = msg.copy()
    msg_lob_data.reset_index(drop=True, inplace=True)
    # fix hidden execution ID
    # CHECK: to remove in case
    count = -1
    for i, r in msg_lob_data[msg_lob_data["ID"] == 0].iterrows():
        msg_lob_data.at[i, "ID"] = count
        count -= 1
    # convert time stamp to nanoseconds
    msg_lob_data["timestamp"] = (msg_lob_data["Time"] * 1e9).astype(
        int
    )  ## convert to nanosecond from midnight
    msg_lob_data["timestamp"] += datetime_str_to_ns(date)
    msg_lob_data["stock"] = ticker
    # fill type according L3 data definition
    msg_lob_data["TYPE"] = np.nan
    msg_lob_data.loc[msg_lob_data["Type"] == 1, "TYPE"] = "ADD_LIMIT_ORDER"
    msg_lob_data.loc[msg_lob_data["Type"] == 2, "TYPE"] = "CANCEL_PARTIAL_ORDER"
    msg_lob_data.loc[msg_lob_data["Type"] == 3, "TYPE"] = "CANCEL_FULL_ORDER"
    msg_lob_data.loc[msg_lob_data["Type"] == 4, "TYPE"] = "MARKET_ORDER"
    # removing volume from book! (remove)
    # msg_lob_data.loc[msg_lob_data["Type"] == 5, "TYPE"] = "MARKET_ORDER"
    # 5: Execution of a hidden limit order

    msg_lob_data = msg_lob_data[
        msg_lob_data["Type"].isin(
            [4, 1, 3, 2]
        )  # remove 5 as hidden orders should not be considered here
    ]  # avoid cross-trade and halt indicator for now
    # reference ID
    msg_lob_data["ORDER_ID"] = msg_lob_data["ID"]
    msg_lob_data["NEW_ORDER_ID"] = np.nan
    # SIDE
    msg_lob_data["BUY_SELL_FLAG"] = np.where(
        msg_lob_data["Direction"] == -1, Side.ASK, Side.BID
    )
    # shares / size
    # fix cancel
    msg_lob_data.loc[msg_lob_data["Type"] == 3, ["BUY_SELL_FLAG", "SIZE"]] = np.nan
    # price
    msg_lob_data["PRICE"] = msg_lob_data["Price"]
    # extra columns
    # new_reference (we don't have replace for now!)
    msg_lob_data["is_auction_exec"] = np.nan
    msg_lob_data["is_ptc"] = np.nan
    msg_lob_data["printable"] = np.nan
    msg_lob_data["force_increasing_id"] = False
    msg_lob_data["reference_old"] = np.nan
    msg_lob_data["is_post_only"] = np.nan

    # save original data
    data["original_L3"] = msg_lob_data

    # store stream
    stream_df = msg_lob_data[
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
            "is_post_only",
        ]
    ]
    stream_list = [
        g.to_dict(orient="records") for k, g in stream_df.groupby("timestamp")
    ]
    data["stream"] = {"stream": stream_list, "stream_df": stream_df, "excluded_ids": []}

    ### focus on ORDERBOOK now
    orderbook.reset_index(drop=True, inplace=True)
    orderbook = orderbook.loc[msg_lob_data.index]  # remove un-matched rows
    timesteps = msg_lob_data["timestamp"].values

    # compute L1
    l1_data = {"best_bids": None, "best_asks": None}
    l1_data["best_bids"] = np.stack(
        [timesteps, orderbook["pbid_0"].values, orderbook["vbid_0"].values], axis=-1
    )
    l1_data["best_asks"] = np.stack(
        [timesteps, orderbook["pask_0"].values, orderbook["vask_0"].values], axis=-1
    )
    data["L1"] = l1_data

    # compute L2
    l2_data = {"bids": None, "asks": None, "times": timesteps}
    l2_data["asks"] = np.stack(
        [
            orderbook[[f"pask_{i}", f"vask_{i}"]].values
            for i in range(len(orderbook.columns) // 4)
        ],
        axis=1,
    )
    l2_data["bids"] = np.stack(
        [
            orderbook[[f"pbid_{i}", f"vbid_{i}"]].values
            for i in range(len(orderbook.columns) // 4)
        ],
        axis=1,
    )
    data["L2"] = l2_data

    # add additional / missing info
    data["cancellation_queue_position"] = None

    return {"data": data}


def test_lobster_data(filename):
    """Load the pickle file and save in the same folder a png with the time-series plot of the lobster data"""
    with open(filename, "rb") as f:
        lob_replay = pickle.load(f)["data"]

    lob_replay = restrict_data_mkt_hours(
        lob_replay, start_time="09:30:00", end_time="16:00:00"
    )
    wa_l1mid = uniformize_time_minute(L1_to_mid(lob_replay["L1"]))
    plt.plot(
        wa_l1mid.index, wa_l1mid["mid"].values, label="Replay"
    )  # plot all the res midprices
    plt.title("Replay stock mid-price")
    plt.savefig(filename.replace(".pickle", ".png"))


def convert_and_test_stocks(
    tickers, dates, lobster_data_path, save_path, final_test=True
):
    """load, convert, save and test the lobster data to our format."""
    for ticker, date in tqdm(zip(tickers * len(dates), dates)):
        lob_path = lobster_data_path

        datetime = pd.to_datetime(date, format="%Y%m%d")
        lob_date_format = datetime.strftime("%Y-%m-%d")
        ## load message and orderbook data
        msg, orb = load_lob_data(ticker, lob_date_format, lob_path)

        # convert the lob data to our l3 format
        out_data = lobster_to_replay_data_format(ticker, msg, orb, date)
        print(out_data)
        ## save in a pickle format
        outfile = save_path + f"{date}/"
        os.makedirs(outfile, exist_ok=True)
        outfile += f"{ticker}.pickle"
        with open(
            outfile,
            "wb",
        ) as f:
            pickle.dump(out_data, f)

        # final test of generated time-series
        if final_test:
            test_lobster_data(outfile)

def replay_to_lobster(data,
                      date,
                      save_csv :bool =False,
                      save_path='',
                      save_name='/STOCK_YEAR-MO-DY_TIMESTART_TIMEEND',
                      save_levels=10,
                      ticksize=100,
                      ticker=None,
                      datatype='real') -> Tuple[pd.DataFrame, pd.DataFrame]:
    

    if ticker is not None:
        save_name=f'/{str(ticker)}_{date[0:4]}-{date[4:6]}-{date[6:8]}_34200000_57600000_{datatype}'

    ### Convert L2 to Lobster orderbook ###
    originalL3: pd.DataFrame=data[date]['original_L3']
    L2: Dict = data[date]["L2"]

    bids=L2['bids'].reshape(L2['bids'].shape[0],-1)
    asks=L2['asks'].reshape(L2['asks'].shape[0],-1)
    book = np.empty((bids.shape[0],bids.shape[1]+asks.shape[1]), dtype=bids.dtype)
    book[:,0::4] = asks[:,0::2]*ticksize
    book[:,1::4] = asks[:,1::2]
    book[:,2::4] = bids[:,0::2]*ticksize
    book[:,3::4] = bids[:,1::2]
    book=pd.DataFrame(book)
    book=book.iloc[:,0:(4*save_levels)]

    ### Convert L3 to messages ###

    msgs=pd.DataFrame(columns=['time','type','order_id','quantity','price','direction'])
    if datatype == 'real':
        msgs['time']=((originalL3['timestamp']-datetime_str_to_ns(date))/1e9).astype(str)
    else:
        msgs['time']=(originalL3['timestamp']/1e9).astype(str)

    msgs['type']=originalL3['TYPE'].replace({'ADD_LIMIT_ORDER' : 1,
                                             'CANCEL_PARTIAL_ORDER':2,
                                             'CANCEL_FULL_ORDER':3,
                                             'MARKET_ORDER':4,
                                             'EXECUTE':4}).astype("Int64")
    

    if datatype != 'real':
        ticksize=1


    msgs['order_id']=originalL3['ORDER_ID'].astype("Int64")
    msgs['price']=(originalL3['PRICE']*ticksize).astype("Int64")
    msgs['direction']=originalL3['BUY_SELL_FLAG'].replace({Side.BID : 1, Side.ASK : -1}).astype("Int64")

    msgs['quantity']=originalL3['SIZE'].astype("Int64")

    new_ids = msgs[msgs['type'] == 1]['order_id'].unique()
    if datatype == 'real':
        delete_ids=msgs[(msgs['type']== 3)]['order_id']
        fn=lambda x : x.iloc[:2][['quantity','direction']].iloc[0]
        na_cols=['quantity','direction']
    else:
        delete_ids=msgs[(msgs['type']== 3) | (msgs['type']== 4)]['order_id']
        fn=lambda x : x.iloc[:2][['quantity','direction','price']].iloc[0]
        na_cols=['quantity','direction','price']

    intersting_orders=msgs[msgs['order_id'].isin(delete_ids)]
    intersting_orders=intersting_orders[intersting_orders['order_id'].isin(new_ids)]
    

    out=intersting_orders.groupby('order_id',sort=False).apply(
        fn
    )
    msgs=msgs.join(out,on='order_id',rsuffix='_copied')

    # smallidx=test['order_id'].isin([406124093,405861097])

    # print(test[smallidx])

    for colmn in na_cols:
        msgs[colmn]=msgs[colmn].fillna(msgs[colmn+'_copied'])
        print(msgs.columns)
        msgs.drop([colmn+"_copied"],inplace=True,axis=1)
        msgs[colmn]=msgs[colmn].fillna(-33)
    # print(test[smallidx])
    if save_csv:
        book.to_csv(path_or_buf=save_path+save_name+'_orderbook_'+str(save_levels)+'.csv',header=False,index=False,na_rep='null')
        msgs.to_csv(path_or_buf=save_path+save_name+'_message_'+str(save_levels)+'.csv',header=False,index=False,na_rep='null')
    return msgs,book


def load_post(date,
            load_path='',
            load_name=None,
            ticker=None,
            datatype='real',
            save_levels=10):
    if load_name is None:
        load_name=f'/{str(ticker)}_{date[0:4]}-{date[4:6]}-{date[6:8]}_34200000_57600000_{datatype}'
    

    cols = list(
    itertools.chain(
        *[
            [f"pask_{i}", f"vask_{i}", f"pbid_{i}", f"vbid_{i}"]
            for i in range(save_levels)
        ]
    )
    )
    msgs=pd.read_csv(load_path+load_name+'_message_'+str(save_levels)+'.csv',names=['time','type','order_id','quantity','price','direction','broker_id'])
    book=pd.read_csv(load_path+load_name+'_orderbook_'+str(save_levels)+'.csv',names=cols)

    return msgs,book


def slice_data(gen :Tuple[pd.DataFrame,pd.DataFrame],
               real :Tuple[pd.DataFrame,pd.DataFrame],
               date,
               start_intervals_s=60,
               save_dir='',
               n_msgs=500,
               ticker='NONE',
               start_time_eval="10:00:00", #should coincide with beginning of GAN as opposed to MR.  
               save_levels=10
               ):
    

    msgs_g,book_g=gen
    msgs_r,book_r=real

    max_time=int(min(msgs_g['time'].max(),msgs_r['time'].max()))
    
    sequences=[]
    for i,t in enumerate(range(int(str_to_ns(start_time_eval)/1e9),max_time+1,start_intervals_s)) :
        print(t)
        gen_m=msgs_g[msgs_g['time'].astype("Float64")>float(t)]
        real_m=msgs_r[msgs_r['time'].astype("Float64")>float(t)]
        offset=random.randint(0,500)
        gen_m=gen_m.iloc[offset:500+offset]
        real_m=real_m.iloc[offset:500+offset]

        gen_b=book_g.loc[gen_m.index]
        real_b=book_r.loc[real_m.index]
        gen_m.to_csv(save_dir+f"/data_gen/{str(ticker)}_{date[0:4]}-{date[4:6]}-{date[6:8]}_{t}_????_gen_"+'_message_'+"real_id_"+str(i)+"_gen_id_99"+'.csv',
                     header=False,index=False)
        gen_b.to_csv(save_dir+f"/data_gen/{str(ticker)}_{date[0:4]}-{date[4:6]}-{date[6:8]}_{t}_????_gen_"+'_orderbook_'+"real_id_"+str(i)+"_gen_id_99"+'.csv',
                     header=False,index=False)
        real_m.to_csv(save_dir+f"/data_real/{str(ticker)}_{date[0:4]}-{date[4:6]}-{date[6:8]}_{t}_????_eval_{i}"+'_message_'+"real_id_"+str(i)+'.csv',
                     header=False,index=False)
        real_b.to_csv(save_dir+f"/data_real/{str(ticker)}_{date[0:4]}-{date[4:6]}-{date[6:8]}_{t}_????_eval_{i}"+'_orderbook_'+"real_id_"+str(i)+'.csv',
                     header=False,index=False)
    
    
    return 

if __name__ == "__main__":
    """Convert all the lobster data to our format"""
    tickers = config.AVAILABLE_TICKERS
    lobster_data_path = config.RAW_LOBSTER_DATA
    save_path = config.L3_DATA_PATH
    dates = config.AVAILABLE_DATES

    convert_and_test_stocks(tickers, dates, lobster_data_path, save_path)
