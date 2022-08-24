from abides_markets.configs import smc_01 as config_to_run
from abides_core import abides
from p_tqdm import p_map
import abides_markets.calibration.simulation_analysis as analysis
import numpy as np
from ray import tune
import ray
from ray import tune


def get_single_simulation_vector(l_1, seed):
    from abides_markets.configs import smc_01 as config_to_run
    from abides_core import abides
    from p_tqdm import p_map
    import abides_markets.calibration.simulation_analysis as analysis

    config_run = config_to_run.build_config(
        end_time="10:30:00",
        book_freq=None,
        exchange_log_orders=None,
        log_orders=None,
        stdout_log_level="ERROR",
        seed=seed,
        oracle_parameters={"l_1": l_1, "cumulative_noise": False},
    )
    end_state = abides.run(config_run)
    vec = analysis.get_simulation_stylized_vector(end_state)
    return vec


def get_simulation_vectors(l_1):

    N_sim = 20

    seeds = np.random.randint(low=0, high=2**32, size=N_sim)
    vecs = p_map(get_single_simulation_vector, [l_1] * N_sim, seeds)
    return np.array(vecs)


def compute_average_vec(vecs):
    return np.mean(vecs, axis=0)


def compute_distance(vec, target_stylized_vec):
    return np.sum(((vec - target_stylized_vec) / target_stylized_vec) ** 2)


def training_function(config):
    l_1 = config["l_1"]
    vecs = get_simulation_vectors(l_1)
    vec = compute_average_vec(vecs)

    target_stylized_vec = np.array([10])
    dist = compute_distance(vec, target_stylized_vec)
    tune.report(dist=dist)
    # tune.report(last_trade = vecs[0])
    # return dist


global_seed = 10
np.random.seed(global_seed)
ray.shutdown()
ray.init()
analysis = tune.run(
    training_function,
    config={"l_1": tune.grid_search([-1000, -50, -10, 0, 10, 50, 100, 1000])},
)

print("Best config: ", analysis.get_best_config(metric="dist", mode="min"))


# from ray.tune.suggest import ConcurrencyLimiter
# from ray.tune.suggest.bayesopt import BayesOptSearch
#
# # Define the search space
# config = {
#     "l_1": tune.uniform(-20, 20)
# }


# # Execute 20 trials using BayesOpt and stop after 20 iterations
# analysis = tune.run(
#     training_function,
#     config=config,
#     metric="dist",
#     mode="min",
#     # Limit to two concurrent trials (otherwise we end up with random search)
#     search_alg=ConcurrencyLimiter(
#         BayesOptSearch(random_search_steps=4),
#         max_concurrent=2),
#     num_samples=20,
#     stop={"training_iteration": 20},
#     verbose=2)
#
# print("Best config: ", analysis.get_best_config(
#     metric="dist", mode="min"))
