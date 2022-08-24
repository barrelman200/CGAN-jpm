from abides_markets.agents import TradingAgent
from abides_core import Agent
from abides_core.utils import datetime_str_to_ns, fmt_ts


class MetamorphTradingAgent(Agent):
    """
    First version
    trading agent that switches between different kind of trading agents depending on time
    specify list of (agent_i,time_i) where time_i is the time at which this agent starts being active
    """

    def __init__(self, id, sub_agents_tuples):
        super().__init__(id)
        self.sub_agents = [x[0] for x in sub_agents_tuples]
        self.switch_times = [x[1] for x in sub_agents_tuples]
        self.current_agent = self.sub_agents[0]
        self.current_agent_index = 0

    def kernel_initializing(self, kernel):
        super().kernel_initializing(kernel)
        for a in self.sub_agents:
            a.kernel_initializing(kernel)

    def kernel_starting(self, start_time):
        super().kernel_starting(start_time)
        for a in self.sub_agents:
            a.kernel_starting(start_time)
        for switch_time in self.switch_times[1:]:
            self.set_wakeup( switch_time )    

    def switch(self):
        if (self.current_agent_index < len(self.sub_agents) - 1) and (
            self.current_time >= self.switch_times[self.current_agent_index + 1]
        ):
            next_agent = self.sub_agents[self.current_agent_index + 1]
            ## passing along important information to next sub_agent
            next_agent.mkt_open = self.current_agent.mkt_open
            next_agent.mkt_close = self.current_agent.mkt_close
            next_agent.holdings = self.current_agent.holdings
            next_agent.orders = self.current_agent.orders
            next_agent.order_ids_organized = self.current_agent.order_ids_organized
            ##
            self.current_agent = next_agent
            self.current_agent_index += 1

    def receive_message(self, current_time, sender_id, message):
        self.switch()
        self.current_agent.receive_message(current_time, sender_id, message)
        super().receive_message(current_time, sender_id, message)

    def wakeup(self, current_time):
        super().wakeup(current_time)
        self.switch()
        self.current_agent.wakeup(current_time)

    def get_wake_frequency(self):
        # print("meta, open: ",fmt_ts(self.mkt_open) )
        # print("sub, open: ",fmt_ts(self.current_agent.mkt_open))
        return self.current_agent.get_wake_frequency()
