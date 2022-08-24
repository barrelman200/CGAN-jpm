from abides_markets.configs import smc_01 as config
from abides_core import abides
import abides_markets.calibration.simulation_analysis as analysis


def test_smc_1():
    config_state = config.build_config(
        end_time="09:45:00",
        seed=4,
        oracle_parameters={
            "l_1": 100,
            "cumulative_noise": False,
            "sigma": 10,
            "sin_amp": 2,
            "sin_freq": 2,
        },
    )
    end_state = abides.run(config_state)

    analysis.get_simulation_stylized_vector(end_state)
