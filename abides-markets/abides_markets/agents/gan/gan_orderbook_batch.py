import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from abides_core.utils import fmt_ts, ns_date, str_to_ns, datetime_str_to_ns
from abides_markets.orders import Side


def preprocessing_stream_data(stream_df, convert_types=True):
    """This method pre-processes the input stream_df
    to comply with the orderbook assumptions (e.g., CANCEL_FULL_ORDER has QNT)
    """
    stream_df = stream_df.copy()
    # add new fields in the stream_df
    stream_df["del_price"] = np.nan
    stream_df["del_qnt"] = np.nan
    stream_df["type_order"] = np.nan

    # fix REPLACE and DELETE ORDERS del price, del_qnt, and del_side
    previous_orders = {}  # id : row df
    for i, r in tqdm(stream_df.iterrows()):
        if r["TYPE"] in [
            "CANCEL_FULL_ORDER",
            "REPLACE_LIMIT_ORDER",
            "ADD_LIMIT_ORDER",
            "CANCEL_PARTIAL_ORDER",
        ]:
            if r["ORDER_ID"] in previous_orders:
                previous_order = previous_orders[r["ORDER_ID"]]
                stream_df.loc[i, "del_price"] = previous_order["PRICE"]
                if r["TYPE"] == "CANCEL_PARTIAL_ORDER":
                    stream_df.loc[i, "del_qnt"] = r["SIZE"]
                else:
                    stream_df.loc[i, "del_qnt"] = previous_order["SIZE"]
                stream_df.loc[i, "del_side"] = previous_order["BUY_SELL_FLAG"]
        if r["TYPE"] in ["REPLACE_LIMIT_ORDER"]:
            previous_orders[r["NEW_ORDER_ID"]] = r
        elif r["TYPE"] not in ["CANCEL_PARTIAL_ORDER"]:
            previous_orders[r["ORDER_ID"]] = r

    if convert_types:
        # convert side and type to numerical values to comply with TorchOrderbook
        stream_df["type_order"] = (stream_df["TYPE"] == "ADD_LIMIT_ORDER") * 1
        stream_df["type_order"] += (stream_df["TYPE"] == "REPLACE_LIMIT_ORDER") * 3
        stream_df["type_order"] += (stream_df["TYPE"] == "CANCEL_PARTIAL_ORDER") * -1
        stream_df["type_order"] += (stream_df["TYPE"] == "CANCEL_FULL_ORDER") * -1
        # the others are market orders
        # stream_df["type_order"] += (stream_df["TYPE"] == "MARKET_ORDER") * 0

        # final conver side
        stream_df["side"] = (stream_df["BUY_SELL_FLAG"] == Side.ASK) * 1 + (
            stream_df["BUY_SELL_FLAG"] == Side.BID
        ) * -1
        stream_df["side"] = np.where(
            stream_df["TYPE"].isin(["CANCEL_FULL_ORDER", "CANCEL_PARTIAL_ORDER"]),
            (stream_df["del_side"] == Side.ASK) * 1
            + (stream_df["del_side"] == Side.BID) * -1,
            stream_df["side"],
        )

    return stream_df


class TorchOrderbook:
    """This is a light implementation of the orderbook directly using torch tensors"""

    DEPTH = 50

    def __init__(
        self,
        bids,
        asks,
        depth: int = None,
        max_vol_queue: int = None,
        last_orders: pd.DataFrame = None,
    ):
        """
        We assume that asks and bids are list of tuple (price, vol):
        [ (price_lv1, vol_lv1),
            (price_lv2, vol_lv2 ),
            ...
            (price_lv_depth, vol_lv_depth )]
        """
        self.depth = depth if depth is not None else TorchOrderbook.DEPTH
        self.ask_book = self.create_torch_book(asks, Side.ASK, self.depth)
        self.bid_book = self.create_torch_book(bids, Side.BID, self.depth)

        self.bid_exec_vols = []
        self.ask_exec_vols = []
        if last_orders is not None:
            bid_market_orders = (
                (last_orders["BUY_SELL_FLAG"] == Side.BID)
                & (last_orders["TYPE"] == "MARKET_ORDER")
            ) * 1
            ask_market_orders = (
                (last_orders["BUY_SELL_FLAG"] == Side.ASK)
                & (last_orders["TYPE"] == "MARKET_ORDER")
            ) * 1
            self.bid_exec_vols += list(
                last_orders["SIZE"].fillna(0).values * bid_market_orders
            )
            self.ask_exec_vols += list(
                last_orders["SIZE"].fillna(0).values * ask_market_orders
            )

    @classmethod
    def orderbooks_from_data(cls, data, depth):
        """create all the orderbook snapshots from the input data"""
        # NOTE: this can be done by simulating and saving each snapshot (it is better)
        # rather than take each timstep from the input L2 data

        # batch, (bid, ask), (price, volume), depths
        books = []
        for i in range(len(data["L2"]["asks"])):
            asks = data["L2"]["asks"][i]
            bids = data["L2"]["bids"][i]
            bid_book_i = TorchOrderbook.create_torch_book(bids, Side.BID, depth=depth)
            ask_book_i = TorchOrderbook.create_torch_book(asks, Side.ASK, depth=depth)

            book_i = torch.cat(
                (
                    torch.unsqueeze(bid_book_i, dim=0),
                    torch.unsqueeze(ask_book_i, dim=0),
                ),
                dim=0,
            )
            books.append(torch.unsqueeze(book_i, dim=0))

        return torch.cat(books, dim=0)

    @classmethod
    def create_torch_book(cls, l2data, side, depth):
        """create the base ligth/approx orderbook structure"""

        # build and fill prices
        prices = torch.ones((depth)) if side == Side.ASK else torch.zeros((depth))
        prices *= 9999999  # to fill Side!
        prices[: len(l2data)] = torch.from_numpy(l2data[:, 0])

        volumes = torch.ones((depth))
        volumes *= 0.0001
        volumes[: len(l2data)] = torch.from_numpy(l2data[:, 1])

        # replace zero volumes
        zeros_volumes = (volumes == 0) * 1
        volumes[volumes == 0] = 0.0001
        # keep original prices where volumes is not zeros, substitute the others
        if side == Side.ASK:
            prices = prices * (1 - zeros_volumes) + 9999999 * zeros_volumes
        else:
            prices = prices * (1 - zeros_volumes)

        return torch.cat(
            (torch.unsqueeze(prices, dim=0), torch.unsqueeze(volumes, dim=0)), dim=0
        )

    @classmethod
    def midprice(cls, books):
        """Return the midpricefrom the books"""
        # books.shape : batch, (bid, ask), (price, volume), depths
        best_bid = books[:, 0, 0, 0]
        best_ask = books[:, 1, 0, 0]
        return (best_bid + best_ask) / 2

    @classmethod
    def spread(cls, books):
        """Return the spread from the books"""
        # books.shape : batch, (bid, ask), (price, volume), depths
        best_bid = books[:, 0, 0, 0]
        best_ask = books[:, 1, 0, 0]
        return best_ask - best_bid

    @classmethod
    def vols_n(cls, books, level: int, fillna=0.5):
        """Return the vol sum at vol n"""
        # books.shape : batch, (bid, ask), (price, volume), depths
        total_bids = torch.sum(books[:, 0, 1, :level], dim=-1)
        total_asks = torch.sum(books[:, 1, 1, :level], dim=-1)
        # compute the vols
        out = total_bids + total_asks
        return out

    @classmethod
    def imbalance_n(cls, books, level: int, fillna=0.5):
        """Return the vol imbalance at vol n"""
        # books.shape : batch, (bid, ask), (price, volume), depths
        total_bids = torch.sum(books[:, 0, 1, :level], dim=-1)
        total_asks = torch.sum(books[:, 1, 1, :level], dim=-1)
        # compute the imbalance
        out = total_bids / (total_bids + total_asks)
        # compute a mask for the elements with 0 denominator
        zero_den = (total_bids + total_asks == 0) * 1
        # return the masked zero denominators and substitute with fillna
        return (1 - zero_den) * out + zero_den * fillna

    @classmethod
    def add_orders(
        cls,
        books,
        prices,
        quantities,
        sides,
        del_prices,
        del_quantities,
        order_types,
        debug=False,
    ):
        """we assume:
        order type == -1 -> CANCEL_FULL_ORDER or CANCEL_PARTIAL
        order_type == 0 -> MARKET_ORDER
        order_type == 1 -> ADD_LIMIT_ORDER
        # not used so far, only for test:
        order_type == 3 -> REPLACE_LIMIT_ORDER
        """
        order_indx = torch.arange(books.shape[0], device=books.device).reshape(-1, 1)
        buy_indx = sides == -1
        ask_indx = sides == 1
        for side_cond, flag in [(buy_indx, 0), (ask_indx, 1)]:
            # cancel_indx
            cancel_indx = order_indx[(side_cond) & (order_types == -1)]
            # market_order
            market_indx = order_indx[(side_cond) & (order_types == 0)]
            # add limit order
            add_limit_indx = order_indx[(side_cond) & (order_types == 1)]
            # replace order
            replace_indx = order_indx[(side_cond) & (order_types == 3)]

            # delete and replace first step
            indxs = torch.cat((replace_indx, cancel_indx))
            if indxs.shape[0] > 0:
                books[indxs, ::] = TorchOrderbook.delete_limit_order(
                    books[indxs, ::],
                    del_prices[indxs, ::].reshape(-1, 1),
                    del_quantities[indxs, ::].reshape(-1, 1),
                    flag,
                )

            # add limit orders and replace second step
            indxs = torch.cat((replace_indx, add_limit_indx))
            if indxs.shape[0] > 0:
                books[indxs, ::] = TorchOrderbook.add_limit_order(
                    books[indxs, ::],
                    prices[indxs, ::].reshape(-1, 1),
                    quantities[indxs, ::].reshape(-1, 1),
                    flag,
                )

            # market orders
            indxs = market_indx
            if indxs.shape[0] > 0:
                books[indxs, ::] = TorchOrderbook.add_market_order(
                    books[indxs, ::], quantities[indxs, ::].reshape(-1, 1), flag
                )

        return books

    @classmethod
    def add_market_order(cls, books, quantities, side, debug=False):
        """Notice that books.shape[0] == quantities.shape[0]

        We also assume that:
            side == 0 : meaning that we have a market order with Side.BID
            side == 1 : meaning that we have a market order with Side.ASK
        """
        ### copy to avoid any possible unwanted change in the input books
        books = books.clone()
        side = 1 - side  # a bid market changes on the ask side of the orderbook

        ### focus only on the needed side (remove one dimension)
        # NOTE: this can be optmized!
        # get only volumes and prices separately (remove another dimension)
        # shape: (elements, volumes up to depth)
        volumes = books[:, side, 1, :]
        # shape: (elements, prices up to depth)
        prices = books[:, side, 0, :]

        # First let's do cumulative sum of volumes, to understand how many levels we have to consume with quantities
        ## E.g., we have qnt = 900 and input volumes:  [100, 500, 200, 900, ...] we know that we have to consume up to 4 level,
        ## with the cumulative it's easier :  cum_vol = [100, 600, 800, 1700, ...]
        ## then you just substract 900 from all of them and remove the negatives:
        ##  [100, 600, 800, 1700, ...]  - 900  # substract the qnt
        ##  [-800, -300, -100, 1600, ...]
        ##  [1600, ...]  # remove negatives! this is the new orderbook!
        cum_vol = torch.cumsum(volumes, dim=-1)

        # Thus, compute how much quantity/levels we consume to get a mask
        qnt_consumption = cum_vol - quantities
        # compute a mask to remove the negative vol levels (which are completely consumed by the new market order)
        delete_levels_mask = (qnt_consumption <= 0) * 1
        ## given the qnt_consumption : [-800, -300, -100, 1600, ...]
        ## it returns  [1, 1, 1, 0, 0...]  where the ones should be removed

        ## Now we want a mask for the position to alter!!
        ## in the same example is [0, 0, 0, 1, 0...]  where the vol should be altered

        #### get the positions to alter ####
        alter_pos = torch.roll(delete_levels_mask, shifts=1, dims=-1)
        alter_pos[
            :, 0
        ] = 1  ## the roll may bring 0 to the first element (best bid/ask),
        # but it should instead be always 1 has we modified for sure the best bid/ask
        # to change
        to_change_mask = alter_pos - delete_levels_mask
        if debug:
            print("position where we change volume", to_change_mask)
        to_del = delete_levels_mask | alter_pos
        if debug:
            print("original data to substitute (both neg and to change)", to_del)
        to_shift = delete_levels_mask
        if debug:
            print("original levels that should be completely shifted", to_shift)

        # get new volumes
        new_volumes = volumes * (1 - to_del) + qnt_consumption * to_change_mask

        # compute exec_price (needed?)
        trade_price = torch.sum((volumes - new_volumes) * prices, dim=-1)
        trade_price /= torch.sum(volumes - new_volumes, dim=-1)
        trade_price = trade_price.reshape(-1, 1)

        # shift all and get new prices
        shifts = torch.sum(delete_levels_mask, dim=-1).reshape(-1, 1)
        #### SHIFT METHOD #### (crazy implementation, is there an better solution?)
        arange1 = (
            torch.arange(volumes.shape[-1], device=volumes.device)
            .view((1, volumes.shape[-1]))
            .repeat((volumes.shape[0], 1))
        )
        shifts = shifts.expand_as(arange1)
        indexes = arange1 + shifts
        indexes = (indexes % volumes.shape[-1]).type(torch.int64)
        new_volumes = torch.gather(new_volumes, -1, indexes)
        # fix negative volumes
        new_volumes[new_volumes == 0] = 0.0001

        if side == 0:  # side.ASK:
            fill_price = 0
        else:
            fill_price = 9999999

        new_prices = prices * (1 - delete_levels_mask) + fill_price * delete_levels_mask
        new_prices = torch.gather(new_prices, -1, indexes)

        # finally put back the new volumes and prices!
        books[:, side, 1, :] = new_volumes
        books[:, side, 0, :] = new_prices

        return books

    @classmethod
    def delete_limit_order(cls, books, del_prices, quantities, side, debug=False):
        """
        assume del_prices.shape == ()


        We also assume that:
            side == 0 : meaning that we have a market order with Side.BID
            side == 1 : meaning that we have a market order with Side.ASK
        """
        ### copy to avoid any possible unwanted change in the input books
        books = books.clone()

        ### focus only on the needed side (remove one dimension)
        # NOTE: this can be optmized!
        # get only volumes and prices separately (remove another dimension)
        # shape: (elements, volumes up to depth)
        volumes = books[:, side, 1, :]
        # shape: (elements, prices up to depth)
        prices = books[:, side, 0, :]

        distances = torch.abs(prices - del_prices)

        # --
        # get the indx to not modify (delete price is < than min price or > max price)
        order_indx = torch.arange(prices.shape[0], device=prices.device).reshape(-1, 1)
        existing_orders_p1 = (
            torch.sum((distances < 0) * 1, dim=-1) == distances.shape[-1]
        ).reshape(-1, 1)
        existing_orders_p2 = (
            torch.sum((distances > 0) * 1, dim=-1) == distances.shape[-1]
        ).reshape(-1, 1)
        order_indx = order_indx[~(existing_orders_p1 | existing_orders_p2)]
        ## ----

        indexes_to_delete = torch.argmin(
            distances, dim=-1
        )  # biased vs a lower level! add noise <1 to change this behavior
        ohe = torch.nn.functional.one_hot(
            indexes_to_delete, distances.shape[-1]
        )  # get the indexes as ohe
        # remove the delete volumes
        # NOTE: here there are two approximations:
        # 1) we do not have a queue of orders, so we just delete volumes
        # 2) both partial and full cancel order must have the quantities!!
        new_volumes = volumes - (ohe * quantities)

        # check which level should be removed
        to_remove = (new_volumes <= 0) * 1

        ## shift the levels after the index to remove
        ffill = torch.cumsum(to_remove, dim=-1)
        ## the new positions are:
        #  - original elements before index to remove
        #  - shifted elements after the index to remove
        arange1 = (
            torch.arange(volumes.shape[-1], device=volumes.device)
            .view((1, volumes.shape[-1]))
            .repeat((volumes.shape[0], 1))
        )
        new_positions = arange1 * (1 - ffill) + ffill * (arange1 + 1)
        mask_new_level = new_positions == volumes.shape[-1]
        new_positions[mask_new_level] = 0

        new_volumes = torch.gather(new_volumes, -1, new_positions.type(torch.int64))
        new_prices = torch.gather(prices, -1, new_positions.type(torch.int64))

        new_volumes[mask_new_level] = 0.0001  # just a trick to avoid problem
        new_prices[mask_new_level] = 9999999 * side

        # finally put back the new volumes and prices!
        books[order_indx, side, 1, :] = new_volumes[order_indx, :]
        books[order_indx, side, 0, :] = new_prices[order_indx, :]

        return books

    @classmethod
    def add_limit_order(cls, books, lo_prices, quantities, side, debug=False):
        """
        assume del_prices.shape == ()


        We also assume that:
            side == 0 : meaning that we have a market order with Side.BID
            side == 1 : meaning that we have a market order with Side.ASK
        """
        ### copy to avoid any possible unwanted change in the input books
        books = books.clone()

        ### focus only on the needed side (remove one dimension)
        # NOTE: this can be optmized!
        # get only volumes and prices separately (remove another dimension)
        # shape: (elements, volumes up to depth)
        volumes = books[:, side, 1, :]
        # shape: (elements, prices up to depth)
        prices = books[:, side, 0, :]

        #### FIRST CASE is about add limit order into an existing level
        eq_exists = (prices == lo_prices) * 1
        # in case the quantity exists
        eq_volumes = volumes + eq_exists * quantities

        #### SECOND CASE is about add limit order into a new level
        ### this second mask will identify the levels before the new price to insert:
        #   all prices > lo_prices in case of side = BID
        #   all prices <= lo_prices in case of side = ASK
        neq_mask = (prices < lo_prices) * side + (prices >= lo_prices) * (1 - side)

        ### VOLUMES ####
        ## volumes before the new level to insert
        keep_volumes = neq_mask * volumes
        # we identify the position for the new level and we fill that position with the quantities
        new_mask = torch.roll(neq_mask, shifts=1, dims=-1) * (1 - neq_mask)
        new_volumes = new_mask * quantities
        # here the roll is always 1! At most we are adding a new level!
        # roll the old volumes, after the new volume index
        rolled_volumes = torch.roll(volumes, shifts=1, dims=-1)
        rolled_volumes[:, 0] = quantities.reshape(1, -1)
        rolled_mask = 1 - (new_mask + neq_mask)
        rolled_volumes = rolled_volumes * rolled_mask
        neq_volumes = keep_volumes + new_volumes + rolled_volumes

        ### PRICES ###
        rolled_prices = torch.roll(prices, shifts=1, dims=-1)
        rolled_prices[:, 0] = lo_prices.reshape(1, -1)
        neq_prices = (
            neq_mask * prices + (new_mask * lo_prices) + rolled_mask * rolled_prices
        )

        # finally put back the new volumes and prices!
        # get indexes of samples in the batch to handle

        # general indexes of the batch
        order_indx = torch.arange(prices.shape[0], device=prices.device).reshape(-1, 1)
        eq_samples = (torch.sum(eq_exists, dim=-1) == 1).reshape(-1, 1)
        eq_indx = order_indx[eq_samples]
        neq_indx = order_indx[~eq_samples]

        books[eq_indx, side, 1, :] = eq_volumes[eq_indx, :]
        # neq cases
        books[neq_indx, side, 1, :] = neq_volumes[neq_indx, :]
        books[neq_indx, side, 0, :] = neq_prices[neq_indx, :]

        return books


if __name__ == "__main__":
    # NOTE: The Torch L2 Orderbook can be improved, so far (on 4-cpu) we have less than 50seconds for 128 simulations (in batch).
    # In abides we had 128*25 = 3200 = ~1hr
    import random
    import pickle

    # Read raw data
    in_datadir = "efs/ITCH/replay/"
    stocks = ["ADAP", "AFIN", "AINV", "AVXL", "HOPE"]

    ticker = "AVXL"
    root_path = "/home/ec2-user/project/abides-jpmc-private/"
    out_datadir = "/home/ec2-user/tmp_test/"
    dates = ["20210119"]
    data = None
    with open(
        root_path + f"efs/ITCH/replay/{dates[0]}/{ticker}.pickle", "rb"
    ) as handle:
        data = pickle.load(handle)["data"]

    # create all the orderbook snapshots (from already availabe data L2) with max depth = 50
    books = TorchOrderbook.orderbooks_from_data(data, depth=50)

    # get the stream of data
    stream = data["stream"]["stream_df"].copy()
    stream = preprocessing_stream_data(stream)

    def uniformize_time_minute(df, timecol="time"):
        grp = df.groupby(
            df[timecol].apply(
                lambda x: (60 * 1e9) * int((x - ns_date(x)) / (60 * 1e9))
            ),
        )
        sub = grp.first()
        sub.index.name = "timestep"
        # sub["timestamp_str"] = sub[timecol].apply( lambda x: fmt_ts(x) )
        sub = sub.reindex([(60 * 1e9) * k for k in range(570, 960)]).ffill()
        return sub

    # let's work on a batch of 128 data
    batch_size = 128
    batch_books = books[:batch_size].clone()
    df = stream.reset_index(drop=True).copy().fillna(0)

    mid_prices = {"time": [], "midprice": []}
    for i in tqdm(range(1, len(df) - batch_size)):
        batch_update = df.iloc[i : i + batch_size]

        # when used the torch tensor can be pre-built to speed-up the code!
        del_prices, del_qnts, prices, qnts, sides, types = (
            torch.Tensor(batch_update["del_price"].values).reshape(-1, 1),
            torch.Tensor(batch_update["del_qnt"].values).reshape(-1, 1),
            torch.Tensor(batch_update["PRICE"].values).reshape(-1, 1),
            torch.Tensor(batch_update["SIZE"].values).reshape(-1, 1),
            torch.Tensor(batch_update["side"].values).reshape(-1, 1),
            torch.Tensor(batch_update["type_order"].values).reshape(-1, 1),
        )

        batch_books = TorchOrderbook.add_orders(
            batch_books, prices, qnts, sides, del_prices, del_qnts, types
        )

        # get the midprices
        md = TorchOrderbook.midprice(batch_books)

        mid_prices["time"] += [batch_update["timestamp"].values]
        mid_prices["midprice"] += [md]

    # plot gold data (original stream)
    bids_df = pd.DataFrame(data["L1"]["best_bids"], columns=["time", "bprice", "bqnt"])
    asks_df = pd.DataFrame(data["L1"]["best_asks"], columns=["time", "aprice", "aqnt"])
    asks_df[["bprice", "bqnt"]] = bids_df[["bprice", "bqnt"]]
    asks_df["midprice"] = (asks_df["aprice"] + asks_df["bprice"]) / 2
    gold_df = uniformize_time_minute(asks_df)

    fig, ax = plt.subplots(figsize=(15, 8))

    gold_df["midprice"].astype(float).plot()
    time_mesh = np.arange(str_to_ns("09:30:00"), str_to_ns("15:15:00"), 1e9 * 60 * 15)
    ax.set_xticks(time_mesh)
    ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    ax.set_xlim(str_to_ns("09:30:00"), str_to_ns("15:15:00"))
    plt.savefig("gold_midprice.png")
    plt.clf()

    # plot generated data
    plot_df = {}
    for i in range(batch_size):
        plot_df[f"md_{i}"] = []
        plot_df[f"time_{i}"] = []

    for t in tqdm(range(len(mid_prices["time"]))):
        for i in range(batch_size):
            prices = mid_prices["midprice"][t].numpy()
            plot_df[f"time_{i}"] += [mid_prices["time"][t][i]]
            plot_df[f"md_{i}"] += [prices[i]]

    plot_df = pd.DataFrame(plot_df)

    i = random.randint(0, batch_size)
    print("Plotting a random element from the batch:", i)
    f_df = plot_df[[f"time_{i}", f"md_{i}"]]
    f_df.columns = ["time", "midprice"]
    out_df = uniformize_time_minute(f_df)
    fig, ax = plt.subplots(figsize=(15, 8))

    out_df["midprice"].astype(float).plot()
    time_mesh = np.arange(str_to_ns("09:30:00"), str_to_ns("15:15:00"), 1e9 * 60 * 15)
    ax.set_xticks(time_mesh)
    ax.set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    ax.set_xlim(str_to_ns("09:30:00"), str_to_ns("15:15:00"))
    plt.savefig("generated_data.png")
    plt.clf()
