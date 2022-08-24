import config.rmsc04 as rmsc04
from abides_core.latency_model import generate_latency_model
from abides_gym.experimental_agents import FinancialGymAgent


def build_config(**kvargs):
    config_state = rmsc04.build_config(**kvargs)
    nextid = len(config_state["agents"])
    gym_agent = FinancialGymAgent(nextid, "ABM", 1000)

    config_state["agents"].append(gym_agent)

    # All agents sit on line from Seattle to NYC
    nyc_to_seattle_meters = 3866660

    config_state["agent_latency_model"] = generate_latency_model(
        agent_count=len(config_state["agents"]),
        latency_type="deterministic",
        deterministic_distance=nyc_to_seattle_meters,
    )

    return config_state
