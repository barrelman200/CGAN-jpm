Reference Market Simulation Configuration 03
============================================

This wiki page walks through the design and usage of our new RMSC03 (Reference Market Simulation Configuration). 
This configuration constitutes a fairly realistic model of a trading day for a liquid US equity.
For a thorough introduction to the ABIDES platform please see the paper
`ABIDES: Towards High-Fidelity Multi-Agent Market Simulation <https://dl.acm.org/doi/10.1145/3384441.3395986>`_,
for details on the individual agent behaviours see the paper `Explaining Agent-Based Financial Market Simulation <https://arxiv.org/abs/1909.11650>`_.

You can follow along by executing the shell commands inline, or running the script ``scripts/rmsc03_demo.sh``. Be warned that it can 
quite a long time to run.

The configuration
-----------------

We describe the composition of the config below:

- **1 Exchange Agent.** This agent maintains the order book and enacts the continuous double auction mechanism for 
    trading, acting as the message broker for all the other agents. For this type of simulation
    the Exchange Agent is essential as without it there can't be any trading!
- **100 Value Agents.** The Value agents have access to a shared extrinsic *fundamental* time series for what they believe 
    to be the value of the stock at a given time (indeed the sparse discrete mean-reverting fundamental as seen in this [wiki page](SparseDiscreteMeanRevertingMarket.md)). 
    Crucially, they make *noisy* observations of this fundamental and then 
    update their belief of the value of this stock in a Bayesian manner. An individual agent trades when they believe the 
    mid price in the order book is mis-priced, that is, they buy when the stock in underpriced and sell when it's overpriced. 
- **25 Momentum Agents.** The momentum agents follow a simple momentum strategy, in that they wake up at a fixed rate,
    observing the mid-price each time. After 50 observations the agent compares the 50-step average price ``p_50`` with the 20-step 
    average price ``p_20``. If ``p_20 > p_50`` the price is seen to be rising so the agent buys, otherwise the agent believes 
    the price is falling so sells. 
- **5000  Noise Agents.** Noise agents don't do anything particularly clever. An agent wakes up once and places a trade 
    in a random direction of fixed size. The timing is such that more agents arrive right after open and just before close, 
    mirroring observed behaviour in real markets.
- **1 POV Market Maker Agent.** This a market maker designed to provide liquidity to the synthetic market. The basic 
    principle is to fix a window size around the mid price where the market maker places no orders. Outside this window, the
    market maker places orders at fixed intervals outside this window. POV stands for *percentage of volume*, in this context this means the size of 
    the orders the market maker places is a percentage of the observed transacted volume in the previous lookback window 
    (in RMSC03 this is set at 10 seconds). The size of the window around the mid-price is chosen adaptively at each wakeup, as an exponentially-weighted
    moving average of the observed spread in the market, with the interval between posted price levels determined as a fixed
    fraction (in RMSC03 this is 5) of the window size.
- **1 (Optional) POV Execution agent.** The execution agent is optionally included via a command-line switch. This agent 
    is included in the config to show the kind of experiments ABIDES allow us to do, namely *counterfactual* experiments. We
    can replay history with a new agent in the mix to see how they affect a day's trading. The POV Execution agent here is 
    attempting to buy shares, starting at 5 minutes after opening, until 5 minutes before closing, waking up at a fixed 
    frequency (here once every second). The quantity the agent purchases (at best ask) is set at a fraction `execution-pov` 
    of observed transacted volume in the previous second. We can use this agent to investigate market impact at different 
    percentages of volume.
