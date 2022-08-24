Sum Service
===========

.. This page demonstrates a simple configuration for multiple clients requesting that a service agent aggregate their data.  It is intended to serve as a starting framework for client-server encryption-based services.

.. Assuming your Python environment has the required libraries, this example can be invokes simply by executing `python abides.py -c sum` on the command line, from the top-level ABIDES directory.  You may add `-v` to request verbose mode (with much behavior explanation) or specify a particular random seed with `-s 100` (using any number) for reproducible behavior.

.. More information on configuring your environment and obtaining the required libraries will be added soon.

.. ## The Sum Client Agent

.. The `SumClientAgent` class defines an ABIDES agent derived from the base `Agent` class.  This agent participates in a population of similar agents who utilize a central service to perform some collective computation.  For our simple example, each sum client would like to send the service two numbers.  Once the service has a pair of numbers from all clients, it will send each of them the sum of all client numbers.  The clients will not know any other individual client's numbers.  These requests are repeated throughout a simulated day.

..     class SumClientAgent(Agent):

..       def __init__(self, id, name, type, peer_list=None, random_state=None):
..         # Base class init.
..         super().__init__(id, name, type, random_state)

..         self.peer_list = peer_list
..         self.peer_exchange_complete = False

..         self.peers_received = {}
..         self.peer_sum = 0

.. The sum client agent performs the usual Agent initialization, which stores the id, name, agent type, and `RandomState` object.  It additionally stores the list of peer clients with whom it should exchange secrets, and then initializes a few variables that will be needed to track progress in the peer exchange phase of the simulation.

..     ### Simulation lifecycle messages.

..     def kernel_starting(self, start_time):
..       # self.kernel is set in Agent.kernel_initializing()

..       # Find an SumServiceAgent which can answer our queries.  It is guaranteed
..       # to exist by now (if there is one).
..       self.serviceAgentID = self.kernel.find_agents_by_type(SumServiceAgent)[0]

..       log_print ("Agent {} requested agent of type Agent.SumServiceAgent.  Given Agent ID: {}",
..                  self.id, self.serviceAgentID)

..       # Request a wake-up call as in the base Agent (spread across five seconds).
..       super().kernel_starting(start_time + pd.Timedelta(self.random_state.randint(low = 0, high = 5000000000), unit='ns'))

.. There are four main simulation lifecycle messages available for agents to hook into the beginning and end of the simulation if they need to.  These are `kernel_initializing`, `kernel_starting`, `kernel_stopping`, and `kernel_terminating`.  You may see the ABIDES paper for more detail, but in general, first `kernel_initializing` is called for all agents and then `kernel_starting` is called for all agents before the first tick of simulation, and first `kernel_stopping` is called for all agents and then `kernel_terminating` is called for all agents after the last tick of simulation.

.. The sum client requires only `kernel_starting`.  It uses this opportunity to ask the kernel for the agentID of a `SumServiceAgent`, and remembers this as an agent from whom it can request sum services.  Note that the sum client _is not_ given a reference to the other agent, only a numeric identifier.  This ensures it cannot bypass the Kernel when sending messages, and it cannot directly invoke methods of the other agent.

.. The `util.util.log_print` method is a useful one for simulation performance.  As in this example, it is good to include frequent calls to `log_print` to illustrate what an agent is doing.  `log_print` is superior to the builtin `print` because it respects ABIDES' "silent mode", avoiding even the overhead of formatting strings which will not be printed.  Builtin `print` statements should be used only for serious warnings or errors, and will always be displayed.  "Silent mode" is the ABIDES default.  Invoke ABIDES with the -v (verbose) parameter to turn off silent mode and allow `log_print` output to be displayed.

.. At the end of `kernel_starting`, the agent requests an initial wakeup call at a random time within the first five seconds of the simulation -- just to ensure the clients are not all working in chronological lockstep.

..     ### Simulation participation messages.

..     def wakeup (self, current_time):
..       # Allow the base Agent to do whatever it needs to.
..       super().wakeup(current_time)

..       # At the first wakeup, initiate peer exchange.
..       if not self.peer_exchange_complete:
..         n = [self.random_state.randint(low = 0, high = 100) for i in range(len(self.peer_list))]

..         for idx, peer in enumerate(self.peer_list):
..           self.send_message(peer, Message({ "message" : "PEER_EXCHANGE", "n" : n[idx] }))

..       else:
..         # For subsequent (self-induced) wakeups, place a sum query.
..         n1, n2 = [self.random_state.randint(low = 0, high = 100) for i in range(2)]

..         # Add the sum of the peer exchange values to both numbers.
..         n1 += self.peer_sum
..         n2 += self.peer_sum

..         self.send_message(self.serviceAgentID, Message({ "message" : "SUM_QUERY", "n1" : n1, "n2" : n2 }))

.. The first of two mandatory methods to participate in an ABIDES simulation is `wakeup`.  This method is called by the Kernel when a `WAKEUP` message reaches the front of the chronological event priority queue.  The Kernel invokes the correct agent's `wakeup` method and passes it the current simulation time.  The agent may then do anything it likes, but note that the simulation cannot proceed until ``wakeup`` returns.  Also note that no other information is passed to the agent.  It must use its own internal state to guide its behavior after being awakened.

.. The sum client allows the base `Agent` to perform its wakeup activities, then performs one of two actions.  If the agent is in the peer exchange state (where it begins), it will sample and send a random number between 0 and 99 to each other client agent in its peer list.  If the agent has left the peer exchange state, it instead places a single sum request with the previously-identified `SumServiceAgent`, transmitting two numbers to be included in the sum.  Each number will be a random integer between 0 and 99 plus the sum of all secret numbers received during the peer exchange phase.  It does this via the base `Agent.send_message` method, passing a recipient agent ID and an instance of the `Message` class.  The body of the message is simply a Python dictionary that may contain anything.  It is up to the recipient to usefully interpret this message.

..     def receive_message (self, current_time, message):
..       # Allow the base Agent to do whatever it needs to.
..       super().receive_message(current_time, sender_id, message)

..       if message.body['message'] == "PEER_EXCHANGE":
..         # Ensure we don't somehow record the same peer twice.
..         if message.body['sender'] not in self.peers_received:
..           self.peers_received[message.body['sender']] = True
..           self.peer_sum += message.body['n']

..           if len(self.peers_received) == len(self.peer_list):
..             # We just heard from the final peer.  Initiate our first sum request.
..             self.peer_exchange_complete = True
..             self.set_wakeup(current_time + pd.Timedelta('1ns'))

..       elif message.body['message'] == "SUM_QUERY_RESPONSE":
..         log_print("Agent {} received sum query response: {}", self.id, message)

..         # Now schedule a new query.
..         self.set_wakeup(current_time + pd.Timedelta('1m'))

.. The second required method for simulation participation is `receive_message`.  This is called by the Kernel when a `MESSAGE` message reaches the front of the event queue, and represents a message sent from one agent to another.  The Kernel will call the recipient agent's `receive_message` method, passing it the current simulation time, and the message which must be an instance of the `Message` class.

.. The sum client allows the base `Agent` class to handle any initial processing and then adds special handling for the two message types it cares about: `PEER_EXCHANGE` and `SUM_QUERY_RESPONSE`.  `PEER_EXCHANGE` is an inbound secret number from a peer.  The agent keeps a running total of these, to use as an offset to its sum service requests.  Once it has received a secret from all peers, it exits the peer exchange state and initiates its first sum service request.  `SUM_QUERY_RESPONSE` means the sum service has completed a request.  The sum client reports the received sum and then schedules a new request for approximately one minute later.


.. ## The Sum Service Agent

.. The `SumServiceAgent` class defines an ABIDES agent derived from the base `Agent` class.  This agent waits to receive pairs of numbers from a population of `SumClientAgent` entities, sums all of their numbers to a single total, and reports that total to all of the clients.  At the end of the day, it displays an accumulation of all the sums calculated.

..     class SumServiceAgent(Agent):

..       def __init__(self, id, name, type, random_state=None, num_clients=10):
..         # Base class init.
..         super().__init__(id, name, type, random_state)

..         # How many clients should we wait for?
..         self.num_clients = num_clients

..         # A list of the numbers to sum: dictionary keyed by agentID.
..         self.numbers = {}

..         # We track the total sum for the entire day to print at the end.
..         self.total = 0

.. The `SumServiceAgent` requires one initialization parameter beyond the base `Agent` class: knowledge of the number of clients it should expect to service.  This is necessary in the example, because the service agent waits to report a sum until _all_ client agents have sent it a pair of numbers.  If the service agent operated on a fixed schedule instead, it would not require this parameter.  It also initializes instance variables to hold the numbers received from clients and the daily total for eventual display.

..     ### Simulation lifecycle messages.
..     def kernel_starting(self, start_time):
..       # self.kernel is set in Agent.kernel_initializing()

..       # This agent should have negligible computation delay.
..       self.set_computation_delay(1000000)    # 1 ms

..       # Request a wake-up call as in the base Agent.
..       super().kernel_starting(start_time)

.. The `SumServiceAgent` defines two of the four possible simulation lifecycle methods.  During `kernel_starting`, it sets its computation delay to one millisecond, as opposed to the five seconds used by the sum clients.  This means it will be allowed to act much more often in the simulation, if necessary, as the Kernel enforces these computation delays.  Invoking the base `Agent.kernel_starting` method allows the base Agent to request a wakeup call for the simulation's first available time step, as it usually does.

..     def kernel_stopping(self):
..       # Print the total sum for the day, only for completed sum requests.
..       print("Agent {} reports total sum: {}".format(self.id, self.total))

..       # Allow the base class to perform stopping activities.
..       super().kernel_stopping()

.. The second lifecycle method used is the `kernel_stopping` method.  This will be called at the end of the simulation, after the last possible time step has passed.  The `SumServiceAgent` simply uses the opportunity to display the total sum of client numbers processed during the entire day.

..     ### Simulation participation messages.

..     # The service agent does not require wakeup calls.

.. As noted, the `SumServiceAgent` does not require any wakeup calls, because it is a responsive agent driven entirely by requests from other agents.  It will receive at least one wakeup call anyway, because it will request one automatically at the beginning of the simulation via the base `Agent.kernel_starting` method, but this will be handled by the base `Agent.wakeup` method.

..     def receive_message (self, current_time, message):
..       # Allow the base Agent to do whatever it needs to.
..       super().receive_message(current_time, sender_id, message)

..       if message.body['message'] == "SUM_QUERY":
..         log_print("Agent {} received sum query: {}", self.id, message)
..         self.numbers[message.body['sender']] = (message.body['n1'], message.body['n2'])

..       if len(self.numbers.keys()) >= self.num_clients:
..         # It is time to sum the numbers.
..         self.processSum()

..         # Then clear the pending queries.
..         self.numbers = {}

.. The `SumServiceAgent` does all of its work during the `receive_message` method, which is invoked to deliver messages from other agents.  It first allows the base `Agent` class to do any standard message handling, then invokes its special behavior if the message is of the type `SUM_QUERY`, which is the sum clients' request type.  When a `SUM_QUERY` message is received, the sum service agent simply stores it in the instance variable `self.numbers`, a dictionary with the client ID as the key, and the received numbers as a 2-tuple.  Note that this means a client can effectively replace an earlier request with a new one, if done before the sum service agent invokes its computation phase.

.. After all message processing is complete, the agent tests to see if it has received the expected total number of requests (one per client).  If so, it handles the computation via the `processSum` method and then clears the `numbers` instance variable for a fresh start on a new round of requests.  Note that other than the mandatory ABIDES simulation participation methods described herein, agents are just another Python class, and arbitrary methods and attributes can be used as desired.  The `processSum` method is one such, and has nothing in particular to do with the ABIDES framework.

..     ### Sum client numbers and respond to each client.
..     def processSum (self):

..       current_sum = sum([ x[0] + x[1] for x in self.numbers.values() ])
..       self.total += current_sum

..       log_print("Agent {} computed sum: {}", self.id, current_sum)

..       for sender in self.numbers.keys():
..         self.send_message(sender_id, Message({ "message" : "SUM_QUERY_RESPONSE", "sum" : current_sum }))

.. Once the sum service agent has received requests from all clients, it invokes the `processSum` method.  This method totals up all of the numbers received from the clients and transmits a message to each client (separately) with that sum.  As with the sum client, it uses the `Agent.send_message` method, passing it a recipient ID and an instance of the `Message` class.  The body of the message is any Python dictionary.  The agent also accumulates a "total total" to report at the end of the day.

.. ## The Sum Configuration File

.. Each ABIDES experiment begins with a configuration file in the `./config` directory.  These configuration files are simply Python code that sets up and then kicks off the desired simulation environment.  There is a lot of similarity among experimental configurations.  The primary element that will change is the agent population and parameterization.

..     import argparse

..     parser = argparse.ArgumentParser(description='Detailed options for example sum config.')
..     parser.add_argument('-c', '--config', required=True,
..                         help='Name of config file to execute')
..     parser.add_argument('-l', '--log_dir', default=None,
..                         help='Log directory name (default: unix timestamp at program start)')
..     parser.add_argument('-s', '--seed', type=int, default=None,
..                         help='numpy.random.seed() for simulation')
..     parser.add_argument('-v', '--verbose', action='store_true',
..                         help='Maximum verbosity!')
..     parser.add_argument('--config_help', action='store_true',
..                         help='Print argument options for this config file')

..     args, remaining_args = parser.parse_known_args()

..     if args.config_help:
..       parser.print_help()
..       sys.exit()

.. ABIDES uses the standard Python `argparse` module to handle command line parameters.  The sum configuration uses only the standard ABIDES parameters.  The arguments are parsed with the `parse_known_args` method because we permits `abides.py` and the config files to 'peel off' arguments in multiple stages, leaving the rest for possible subsequent parsing.

.. The `-c <config name>` parameter is read by the `abides.py` bootstrapper and used to select a configuration file.  The `-l <log dir>` optional parameter can be used to force a particular name on the log subdirectory (under `./log`) where all log files will be written; if omitted, the directory name will be the current timestamp.  The `-s <seed>` optional parameter can be used to set a global random seed to kick off the experiment, producing consistent results if all underlying code depends on this seed; if omitted, the current timestamp is used to seed the experiment.  The optional `-v` parameter requests verbose mode, in which all calls to the `util.log_print` method will actually be processed; if omitted, the simulation runs in silent mode and calls to `util.log_print` are efficiently discarded.  The optional `--config_help` parameter displays help text about the parameters and exits without starting a simulation.

..     historical_date = pd.to_datetime('2014-01-28')

..     midnight = historical_date
..     kernelStartTime = midnight

..     kernelStopTime = midnight + pd.to_timedelta('17:00:00')

..     default_computation_delay = 1000000000 * 5

.. This section controls the basic setup of time in the simulation.  It is required to specify a specific date to simulate, as a Pandas Timestamp object.  If no particular real world date is required (e.g. for historical market data), any arbitrary date may be given.  The sum configuration is using generated market data, not historical, so an arbitrary date is used.

.. For the sum configuration, the Kernel will begin simulating time at midnight on the selected date.  The call to `pd.to_datetime` has already defaulted to midnight on the given date, so this is the correct time.  The Kernel will end simulation time at 5:00 PM the same day, as computed using a 17 hour offset with `pd.to_timedelta`.  Note that these timestamps would not necessarily be the same as market open or close times, were we using an exchange agent.  This is the general method for working with times in ABIDES: Pandas Timestamp objects modified by Pandas Timedelta objects.

.. The final line configures the default computation delay for all agents in the simulation.  ABIDES implements the idea of "thinking time" for each agent.  This permits experiments which explicitly account for (and effectively penalize) agents that take a long time to compute their decisions.  All messages sent by the agent during a wake cycle will be delayed by the agent's computation time, and the agent will be unable to receive any new outside information (`wakeup` or `receive_message`) until its computation time has passed.

..     kernel = Kernel("Base Kernel", random_state = np.random.RandomState(seed=np.random.randint(low=0,high=2**32)))

.. This line instantiates the ABIDES Kernel, which is the primary driver and gatekeeper for the simulation.  It handles message passing, enforces the passage of time, and performs other core functions.  Here we supply it with an initialized RandomState object (using the global seed) to allow reproduction of the same simulation.

..     agent_count = 0
..     agents = []
..     agent_types = []

.. These lines are used to track the agent population as we instantiate various instances of the `Agent` class and its children.  `agent_count` tracks the total number of agents created, `agents` is a list of the actual initialized agent objects (to pass to the Kernel), and `agent_types` is a matching list of the exact subclass to which each agent belongs (for summarization of results by agent "type").

..     num_clients = 10

..     agents.extend([ SumServiceAgent(0, "Sum Service Agent 0", "SumServiceAgent",
..                     random_state = np.random.RandomState(seed=np.random.randint(low=0,high=2**32)),
..                     num_clients = num_clients) ])
..     agent_types.extend(["SumServiceAgent"])
..     agent_count += 1

.. Here we configure the single `SumServiceAgent` for the experiment.  This class is described above.  We pass it a unique agent ID, a unique agent name, an agent type (for reporting by type), and an initialized `RandomState` object that it should use for all stochastic operations.  Parameters beyond these are class-specific.

..     a, b = agent_count, agent_count + num_clients

..     agents.extend([ SumClientAgent(i, "Sum Client Agent {}".format(i), "SumClientAgent", peer_list = [ x for x in range(a,b) if x != i ], random_state = np.random.RandomState(seed=np.random.randint(low=0,high=2**32))) for i in range(a,b) ])
..     agent_types.extend([ "SumClientAgent" for i in range(a,b) ])
..     agent_count += num_clients

.. Here we configure the population of `SumClientAgent` instances.  This class is also described above.  It takes the same basic parameters as the `SumServiceAgent`, but here a list comprehension is used to easily create many at once.  The client requires one additional parameter: a list of the client peers with which it should exchange secrets during the peer exchange phase.

..     latency = np.random.uniform(low = 21000, high = 13000000, size=(len(agent_types),len(agent_types)))

..     for i, t1 in zip(range(latency.shape[0]), agent_types):
..       for j, t2 in zip(range(latency.shape[1]), agent_types):
..         if i > j:
..           latency[i,j] = latency[j,i]
..         elif i == j:
..           latency[i,j] = 20000

.. This section of code configures our pairwise communication latency matrix for the agent population.  We initialize a square matrix (from agent, to agent, latency in ns) with latency values that range from "colocation" latencies to "New York City to Seattle" latencies.  The subsequent for loops override this with a 20 microsecond delay for clients communicating with themselves via loopback, and mirrors the bottom half of the matrix to match the top half so all latency is pairwise symmetric.

..     noise = [ 0.25, 0.25, 0.20, 0.15, 0.10, 0.05 ]

.. This section defines an extremely simple latency noise model, which can add a few nanoseconds of extra delay to message delivery.  The list index is the number of nanoseconds to add and the value is the probability of selecting that index.  Thus it represents a probability density function for latency noise.

..     kernel.runner(agents = agents, start_time = kernelStartTime, stop_time = kernelStopTime,
..                   agent_latency = latency, latency_noise = noise,
..                   default_computation_delay = default_computation_delay,
..                   log_dir = log_dir)

.. Once everything is configured, we finally kick off the Kernel we earlier configured, passing it the agent population list, start and stop time for simulation, latency matrix and noise model, the default computation delay for agents, and the output log directory.  Note that agents can always update their own individual computation delay to better represent their activities.