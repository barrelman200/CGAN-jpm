from scripts.ganworldagent.worldmodel_evaluation import *
from scripts.ganworldagent import generate_synthetic_data as gsd
from tqdm import tqdm
import os
import sys


def setup_ticker(ticker):
    config.TICKER = ticker


def add_plots(
    ticker: str,
    stock_data: dict,
    tex_main_body: str,
    add_volumes: bool,
    add_spread: bool,
    nlevels: int,
    title: str,
    report_dir_raw: str,
    start_time: str,
    end_time: str,
):
    """The method is reponsable to add the plots for the multimodal evaluation

    tex_main_body : where append the results
    """
    body_d = ""

    # remove column to deal with multiple dates / seed togheter
    stock_data_keys = list(stock_data.keys())
    stock_data = {
        i: stock_data[stock_data_keys[i]] for i in range(len(stock_data_keys))
    }

    fig, axs = plt.subplots(
        ncols=add_volumes + add_spread + 1,
        figsize=(12 + 3 * (add_volumes + add_spread), 8),
    )

    for k, v in stock_data.items():
        wa_l1mid = uniformize_time_minute(L1_to_mid(v["L1"]))
        wa_l1mid["mid"] = wa_l1mid["mid"] / wa_l1mid.iloc[0]["mid"]
        axs[0].plot(wa_l1mid.index, wa_l1mid["mid"].values, alpha=0.5, label=k)

    time_mesh = np.arange(str_to_ns(start_time), str_to_ns(end_time), 1e9 * 60 * 15)
    axs[0].set_xticks(time_mesh)
    axs[0].set_xticklabels([fmt_ts(time).split(" ")[1] for time in time_mesh])
    axs[0].tick_params(axis="x", rotation=60)
    axs[0].legend()
    axs[0].set_xlim(str_to_ns("09:30:00"), str_to_ns(end_time))
    axs[0].grid()
    axs[0].set_title(f"Mid-prices of world-agent {ticker} - {title}")
    axs[0].set_xlabel("Time (sec)")
    axs[0].set_ylabel("Mid-price (cents)")

    if add_volumes:
        vol_levels = apply_dict(stock_data, level_volumes)
        vol_levels = concatenate_dict_df(vol_levels, "seed")
        visualize_profile_volume_5(
            vol_levels,
            axs[1],
            timestep_size_ns=1 * 60 * 1e9,
            nlevels=nlevels,
            aggregation_key="seed",
        )
        axs[1].set_title("Avg Volumes")
        finalize_series(axs[1], start_time, end_time)

    if add_spread:
        spread_data = apply_dict(stock_data, spread)
        spread_data = concatenate_dict_df(spread_data, "seed")
        visualize_spread(
            spread_data, axs[2], timestep_size_ns=1 * 60 * 1e9, aggregation_key="seed"
        )
        axs[2].set_title("Spread")
        finalize_series(axs[2], start_time, end_time)

    body_d += tex.figure_code(fig, basepath=report_dir_raw)
    return tex_main_body + tex.sectionify(f"Plots for {title}", body_d, depth=2)


def multimodel_evaluation(
    dates_and_seeds,
    worldagent_version,
    start_time="09:30:00",
    end_time="15:15:00",
    gan_model_epochs=[],
    add_volumes=False,
    add_spread=False,
    nlevels=5,
    report_suffix="model_search/",
    synthetic_path=None,
    report_dir=None,
):
    """

    add_volumes : bool allows to plot the volumes along the mid-price, to have a more clear view of the produced synthetic data.
    """
    #########################
    ## report and plotting ##
    #########################
    ticker = config.TICKER
    template = tex.get_template_base(author=config.AUTHOR)
    template = tex.template_insert_title(
        template, f"GAN World Agent {worldagent_version} experiments - diversity"
    )
    body = ""

    if report_dir is None:
        report_dir = config.REPORTS_PATH + report_suffix

    report_dir_raw = report_dir + "raw/"
    os.makedirs(report_dir_raw, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    #########################
    ticker = config.TICKER
    template = tex.get_template_base(author=config.AUTHOR)
    template = tex.template_insert_title(
        template, f"GAN World Agent {worldagent_version} experiments - diversity"
    )
    body = ""

    #### LOAD real data ####
    l3_data_path = config.L3_DATA_PATH
    data_dict_real = {}

    dates = set([x[0] for x in dates_and_seeds])
    seeds = set([x[1] for x in dates_and_seeds])
    for d in dates:
        with open(l3_data_path + f"{d}/{ticker}.pickle", "rb") as handle:
            result_dict = pickle.load(handle)
            data_dict_real[d] = result_dict["data"]

    for k, v in data_dict_real.items():
        data_dict_real[k] = restrict_data_mkt_hours(v, start_time, end_time)

    ### Starting with syntheti data  ###
    if synthetic_path is None:
        synthetic_path = config.SYNTHETIC_DATA_PATH + worldagent_version

    body_1 = ""

    body_1 = add_plots(
        ticker,
        data_dict_real,
        body_1,
        add_volumes,
        add_spread,
        nlevels,
        "Real data",
        report_dir_raw,
        start_time,
        end_time,
    )

    for gan_model_epoch in gan_model_epochs:
        ##### processing synthetic data #####

        data_dict_synthetic = {}

        for date_seed in dates_and_seeds:
            with open(
                f"{synthetic_path}/{ticker}/{date_seed[0]}_seed{date_seed[1]}_{gan_model_epoch}.pickle",
                "rb",
            ) as handle:
                result_dict = pickle.load(handle)
                data_dict_synthetic[date_seed] = result_dict["data"]

        for k, v in data_dict_synthetic.items():
            data_dict_synthetic[k] = restrict_data_mkt_hours(
                v, start_time=start_time, end_time=end_time
            )

        body_1 = add_plots(
            ticker,
            data_dict_synthetic,
            body_1,
            add_volumes,
            add_spread,
            nlevels,
            f"Synthetic Epoch: {gan_model_epoch}",
            report_dir_raw,
            start_time,
            end_time,
        )

    body += tex.sectionify(
        f"World agent model search for dates: {dates} and seeds : {seeds}",
        body_1,
        depth=1,
    )

    template = tex.template_insert_body(template, body)

    filename = f"wa_experiment_{ticker}_agentV_{worldagent_version}_model_search.tex"
    tex.write_file(template, report_dir_raw + filename)
    tex.compile_tex(report_dir_raw + filename, output_directory=report_dir_raw)
    extract_pdf(report_dir_raw, report_dir, filename.replace(".tex", ".pdf"))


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
    print(worldagent_version)
    num_cpus = 2
    end_time = "11:00:00"
    generate_data = True

    ### GET TICKER ###
    import sys

    if len(sys.argv) > 1:
        ticker = sys.argv[1]
        setup_ticker(ticker)
    ### Ticker setup ends ###

    seeds = [99]  # , 13]
    dates = [("20210119"), ("20210115")]
    dates_and_seeds = [(dates[0], s) for s in seeds]
    gan_model_epochs = range(5, 30, 5)

    succeded_epochs = []
    if generate_data:
        for gan_model_epoch in tqdm(gan_model_epochs):
            print("Generation...", gan_model_epoch)
            try:
                gsd.generate_synthetic_data(
                    dates_and_seeds,
                    worldagent_version=worldagent_version,
                    num_cpus=num_cpus,
                    end_time=end_time,
                    gan_model_epoch=gan_model_epoch,
                )
                succeded_epochs += [gan_model_epoch]
            except Exception as e:
                print(e)
                print("FAILED:", gan_model_epoch)

    # note: code change, not retested.
    multimodel_evaluation(
        dates_and_seeds,
        worldagent_version,
        end_time=end_time,
        gan_model_epochs=succeded_epochs,
        add_volumes=True,
        add_spread=True,
    )
