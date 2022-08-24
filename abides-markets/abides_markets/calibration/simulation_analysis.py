import numpy as np
from ..agents import utils as agent_utils


##### PARSING OF END STATE
def parse_end_state_exchange(end_state):
    total_exchanged_volume = (
        end_state["agents"][0].metric_trackers["ABM"].total_exchanged_volume
    )
    last_trade = end_state["agents"][0].metric_trackers["ABM"].last_trade
    book_log2 = end_state["agents"][0].order_books["ABM"].book_log2
    print(1, total_exchanged_volume, last_trade)
    print(end_state["agents"][0].metric_trackers["ABM"])
    return total_exchanged_volume, book_log2, last_trade


########## ORDERBOOK COMPUTATIONS #############
def get_mid_difference(book_log2, opening_price, last_trade):
    # Final midprice
    final_book = book_log2[-1]
    bids = final_book["bids"]
    asks = final_book["asks"]
    mid_price = agent_utils.get_mid_price(bids, asks, last_trade)
    print(mid_price)
    return mid_price - opening_price


##### STYLIZED FACTS VECTOR ###############


def get_simulation_stylized_vector(end_state):
    # 1
    total_exchanged_volume, book_log2, last_trade = parse_end_state_exchange(end_state)
    # 2
    opening_price = 10000  # TODO: get this automatically from end_state
    mid_difference = get_mid_difference(book_log2, opening_price, last_trade)
    # 3
    mid_difference = last_trade - opening_price
    simulation_stylized_vector = np.array([mid_difference])
    print("gg", total_exchanged_volume, last_trade)
    return simulation_stylized_vector
