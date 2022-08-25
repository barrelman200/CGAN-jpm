from scripts.ganworldagent.worldmodel_evaluation import *
from scripts.ganworldagent import generate_synthetic_data as gsd
from scripts.ganworldagent import model_search as mdsearch
import sys


def setup_ticker(ticker):
    config.TICKER = ticker


if __name__ == "__main__":
    # all available dates
    all_dates = [
        "20210119",
        "20210120",
        "20210111",
        "20210106",
        "20210115",
        "20210122",
        "20210104",
        "20210113",
        "20210108",
        "20210121",
        "20210112",
        "20210107",
        "20210105",
        "20210114",
    ]

    # NOTE the gan version should be "gan-{folder with the agent)"
    # gan-v2 is the gan that is inside: abides_markets.agents.gan.v2.worldagent_vgan import GANWorldAgent as WorldAgent
    available_models = ["6b", "gan-v2_4", "rmsc03"][1]
    worldagent_version = available_models[0]
    num_cpus = 4
    end_time = "15:15:00"
    generate_data = True

    ### GET TICKER ###
    import sys

    if len(sys.argv) > 1:
        ticker = sys.argv[1]
        setup_ticker(ticker)
    ### Ticker setup ends ###

    seeds = [394]
    dates = [("20210113")]
    dates_and_seeds = [(dates[0], seeds[0])]
    gan_model_epochs = [15]

    gsd.generate_synthetic_data(
        dates_and_seeds,
        worldagent_version=worldagent_version,
        num_cpus=num_cpus,
        end_time=end_time,
        gan_model_epoch=gan_model_epochs[0],
    )
    mdsearch.multimodel_evaluation(
        dates[0],
        seeds,
        worldagent_version,
        end_time=end_time,
        gan_model_epochs=gan_model_epochs,
        add_volumes=True,
        add_spread=True,
        report_suffix="single_test/",
    )
