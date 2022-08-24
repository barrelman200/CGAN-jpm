import gym
from tqdm import tqdm

# Import to register environments
import abides_gym


# env = gym.make("markets-execution-v0")
# env.seed(0)
# state = env.reset()
# for i in tqdm(range(5)):
#     state, reward, done, info = env.step(0)

env = gym.make("markets-daily_investor-v0", background_config="rmsc04")
env.seed(0)
state = env.reset()
for i in tqdm(range(5)):
    state, reward, done, info = env.step(0)

env = gym.make("markets-execution-v0", background_config="rmsc04")
env.seed(0)
state = env.reset()
for i in tqdm(range(5)):
    state, reward, done, info = env.step(0)


env = gym.make(
    "markets-daily_investor-v0",
    background_config="smc_01",
    background_config_extra_kvargs={"oracle_parameters": {"l_1": 10}},
)
env.seed(0)
state = env.reset()
for i in tqdm(range(5)):
    state, reward, done, info = env.step(0)

env = gym.make(
    "markets-execution-v0",
    background_config="smc_01",
    background_config_extra_kvargs={"oracle_parameters": {"l_1": 10}},
)
env.seed(0)
state = env.reset()
for i in tqdm(range(5)):
    state, reward, done, info = env.step(0)
