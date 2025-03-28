from scripts.ganworldagent.worldmodel_evaluation import *
from scripts.ganworldagent import generate_synthetic_data as gsd
from scripts.ganworldagent import model_search as mdsearch
import sys
import config



def setup_ticker(ticker):
    config.TICKER = ticker


if __name__ == "__main__":
    # all available dates
    available_dates=config.AVAILABLE_DATES
    print(available_dates)

    # NOTE the gan version should be "gan-{folder with the agent)"
    # gan-v2 is the gan that is inside: abides_markets.agents.gan.v2.worldagent_vgan import GANWorldAgent as WorldAgent
    available_models = ["gan-v2_41"]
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
    dates=available_dates
    for x in config.TRAINING_DATES:
        print(x)
        dates.remove(x)
    print(dates)
    dates_and_seeds = [(dates[0], seeds[0])]
    gan_model_epochs = [0]
    print(dates_and_seeds,
          worldagent_version,
          gan_model_epochs)


    gsd.generate_synthetic_data(
        dates_and_seeds,
        worldagent_version=worldagent_version,
        num_cpus=num_cpus,
        end_time=end_time,
        gan_model_epoch=gan_model_epochs[0],
    )

    # mdsearch.multimodel_evaluation(
    #     dates[0],
    #     seeds,
    #     worldagent_version,
    #     end_time=end_time,
    #     gan_model_epochs=gan_model_epochs,
    #     add_volumes=True,
    #     add_spread=True,
    #     report_suffix="single_test/",
    # )
