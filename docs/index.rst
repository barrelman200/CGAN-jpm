ABIDES
======

ABIDES is an agent-based interactive discrete event simulation written in Python3.  The
ABIDES Kernel and base Agents can be used for any discrete event simulation, but the
current "batteries included" Agent classes are oriented to multi-agent financial market
simulation.

The ABIDES project can be referenced by citing the following paper
`ABIDES: Towards High-Fidelity Market Simulation for AI Research <https://arxiv.org/abs/1904.12066>`_
or by using the following BibTeX:

.. code-block::

    @misc{byrd2019abides,
        title={ABIDES: Towards High-Fidelity Market Simulation for AI Research}, 
        author={David Byrd and Maria Hybinette and Tucker Hybinette Balch},
        year={2019},
        eprint={1904.12066},
        archivePrefix={arXiv},
        primaryClass={cs.MA}
    }


If ABIDES-Gym helps you in your academic research, you are encouraged to cite
`ABIDES-Gym: Gym Environments for Multi-Agent Discrete Event Simulation and Application to Financial Markets <https://arxiv.org/pdf/2110.14771.pdf>`_
or use the following BibTeX:

.. code-block::

    @misc{amrouni2021abidesgym,
        title={ABIDES-Gym: Gym Environments for Multi-Agent Discrete Event Simulation and Application to Financial Markets}, 
        author={Selim Amrouni and Aymeric Moulin and Jared Vann and Svitlana Vyetrenko and Tucker Balch and Manuela Veloso},
        year={2021},
        eprint={2110.14771},
        archivePrefix={arXiv},
        primaryClass={cs.MA}
    }

.. toctree::
    :caption: Getting Started
    :maxdepth: 1

    user/install
    user/quickstart


.. toctree::
    :caption: Tutorials
    :maxdepth: 1

    tutorials/rmsc03
    tutorials/rmsc04


.. toctree::
    :caption: ABIDES-Core API
    :maxdepth: 1

    core/kernel
    core/agent
    core/generators
    core/latency_model
    core/message
    core/utils


.. toctree::
    :caption: ABIDES-Markets API
    :maxdepth: 1

    markets/agents
    markets/background_agents
    markets/execution_agents
    markets/market_maker_agents
    markets/models
    markets/messages/market
    markets/messages/marketdata
    markets/messages/order
    markets/messages/orderbook
    markets/messages/query