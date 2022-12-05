"""
This file works as a documentation for training and testing the GANWorldAgent.
"""
from argparse import Namespace
from scripts.ganworldagent import config
from scripts.ganworldagent.worldmodel_evaluation import *
from scripts.ganworldagent import generate_synthetic_data as gsd
from scripts.ganworldagent import model_search as mdsearch


def training(training_args):
    ganmodels.main(training_args)


def test_and_report(
    args,
    world_agent_version,
    test_date="20120621",
    num_cpus=4,
    model_search=False,
    stylized=False,
):
    """Test and evaluate the GANWorldAgent.
    Create a pdf report with results.
    """
    ticker = args.ticker
    # setup of the global ticker
    config.TICKER = ticker

    # load the model and update its parameters
    if world_agent_version == "gan-v2_41":
        from abides_markets.agents.gan.v2_41 import worldagent_vgan

        worldagent_vgan.MODEL_INFO = {
            "LOOKBACK_WINDOW": args.lookback_window,  # all this models have the fixed lookback window of 5
            "MODEL_PATH": args.model_base_path
            + "{}/NEW_SET_lb{}_"
            + str(args.dates)
            + "_v2_41/checkpoints/model_{}.ckpt",
            "SCALER_PATH": args.model_base_path
            + "{}/NEW_SET_lb{}_"
            + str(args.dates)
            + "_v2_41/data__scalers.pickle",
            "ROOT_PATH": args.model_base_path
            + "{}/NEW_SET_lb{}_"
            + str(args.dates)
            + "_v2_41/",
        }
    else:
        raise ValueError("Unknown world agent version: {}".format(world_agent_version))

    if model_search:
        # after we trained several models we look at the best one.
        end_time = "15:15:00"
        multiple_epochs_dates = [
            (test_date, 476),
            (test_date, 99)
        ]  
        epochs = list(range(5, 40, 3))
        valid_epochs = []
        # create data
        for epoch in epochs:
            try:
                gsd.generate_synthetic_data(
                    multiple_epochs_dates,
                    worldagent_version=world_agent_version,
                    num_cpus=num_cpus,
                    end_time=end_time,
                    gan_model_epoch=epoch,
                    save_data_path=config.SYNTHETIC_DATA_PATH,
                )
                valid_epochs += [epoch]
            except Exception as e:
                print(e)
                continue

        valid_epochs = sorted(valid_epochs)
        # create report (model-search approach used in the paper)
        mdsearch.multimodel_evaluation(
            multiple_epochs_dates,
            world_agent_version,
            end_time=end_time,
            gan_model_epochs=valid_epochs,
            add_volumes=True,
            add_spread=True,
            report_suffix="gan_test/",
            synthetic_path=config.SYNTHETIC_DATA_PATH,
            report_dir=config.REPORTS_PATH,
        )

    if stylized:
        # create a report for the best epoch (e.g., 10 for AVXL stock to reproduce similar paper results.)
        # full reproducibility is not possible due to different architectures and randomicity of libraries.
        end_time = "15:15:00"
        # put here the best epochs to test for each stock
        TICKERS_TO_EPOCH = {
            "AVXL": 10,
            "AFIN": 12,
            "AINV": 9,
            "ADAP": 6,
            "CNR": 21,
        }
        epoch = TICKERS_TO_EPOCH[ticker]

        # seed can be random
        dates_and_seeds = [
            ("20210119", 476),
            ("20210111", 334),
            ("20210120", 271),
            ("20210106", 111),
            ("20210115", 384),
            ("20210122", 199),
            ("20210104", 139),
            ("20210113", 394),
            ("20210108", 347),
            ("20210121", 1),
            ("20210112", 309),
            ("20210107", 208),
            ("20210105", 55),
            ("20210114", 490),
        ]

        gsd.generate_synthetic_data(
            dates_and_seeds,
            worldagent_version=world_agent_version,
            num_cpus=num_cpus,
            end_time=end_time,
            gan_model_epoch=epoch,
            save_data_path=config.SYNTHETIC_DATA_PATH,
        )
        #

        # full stylized facts with given data and epoch
        stylized_facts(
            dates_and_seeds,
            worldagent_version=world_agent_version,
            gan_model_epoch=epoch,
            synthetic_path=config.SYNTHETIC_DATA_PATH,
            report_dir=config.REPORTS_PATH,
        )

if __name__ == "__main__":
    world_agent_version = "gan-v2_41"
    ticker = "AINV"

    if world_agent_version == "gan-v2_41":
        from abides_markets.agents.gan.v2_41 import gan_utils, ganmodels
    else:
        raise ValueError("Unknown world agent version: {}".format(world_agent_version))

    ### parameters of the training process ###
    training_args = Namespace(
        debug=False,
        # the dates to use in training
        dates=config.TRAINING_DATES,
        ticker=ticker,
        # where to save the model and results
        model_base_path=config.MODELS_PATH,
        # where to load the input data for training, be sure that this folder should
        # contain for each date in dates a folder with ticker.pickle inside.
        # the pickle file should contain a dictionary with all L3 data structure.
        input_datadir=config.L3_DATA_PATH,
        gpus=1,
        batch_size=64,
        log_dir=config.MODELS_PATH + "log/",
        epochs=40,
        lookback_window=5,  # default is 100
        # features to use
        featureset=gan_utils.FeatureSet.NEW_SET,
    )
    # decide whether run all or just train and test
    import sys

    if sys.argv[1] == "train":
        print("TRAIN")
        training(training_args)
    elif sys.argv[1] == "model_search":
        print("TEST")
        test_and_report(training_args, world_agent_version, model_search=True)
    elif sys.argv[1] == "stylized":
        print("TEST")
        test_and_report(training_args, world_agent_version, stylized=True)
    else:
        print("Unknown command:", sys.argv[1])