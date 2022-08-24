import numpy as np
import matplotlib.colors as colors
import matplotlib.pyplot as plt
from matplotlib import cm

from abides_core.utils import ns_date, fmt_ts, str_to_ns


def L1_plot(
    L1,
    L2,
    precision_seconds=1,
    nlevels=5,
    start_time="00:00:00",
    end_time="20:00:00",
    label_precision_seconds=None,
):
    times = L1["best_bids"][:, 0] - ns_date(L1["best_bids"][:, 0])
    indices = (
        np.where(
            (times >= str_to_ns(start_time))[1:]
            & (times <= str_to_ns(end_time))[1:]
            & (np.diff((times / (precision_seconds * 1e9)).astype(int)) > 0)
        )[0]
        + 1
    )

    fig, ax = plt.subplots(figsize=(35, 20))
    ax.set_facecolor("whitesmoke")

    fontsize = 20

    # for i in range(len(indices)+1):
    ax.plot(
        np.take(times, indices),
        np.take(L1["best_bids"], indices, axis=0)[:, 1],
        color="g",
        linestyle="--",
    )
    ax.plot(
        np.take(times, indices),
        np.take(L1["best_asks"], indices, axis=0)[:, 1],
        color="b",
        linestyle="--",
    )

    if label_precision_seconds == None:
        label_precision_seconds = 10 * precision_seconds
    print(label_precision_seconds)
    ticks = np.arange(
        str_to_ns(start_time), str_to_ns(end_time), label_precision_seconds, dtype=int
    )
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_ts(x).split(" ")[1] for x in ticks])
    ax.tick_params(axis="x", rotation=80, labelsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.grid()
    return fig, ax


def OB_plot(
    L1,
    L2,
    precision_seconds=1,
    nlevels=5,
    start_time="00:00:00",
    end_time="20:00:00",
    color_alpha=0.7,
):
    times = L2["times"] - ns_date(L2["times"])
    indices = (
        np.where(
            (times >= str_to_ns(start_time))[1:]
            & (times <= str_to_ns(end_time))[1:]
            & (np.diff((times / (precision_seconds * 1e9)).astype(int)) > 0)
        )[0]
        + 1
    )

    fig, ax = plt.subplots(figsize=(35, 20))
    ax.set_facecolor("whitesmoke")

    fontsize = 20

    # for i in range(len(indices)+1):
    ax.plot(
        np.take(L1["best_bids"], indices, axis=0)[:, 0],
        np.take(L1["best_bids"], indices, axis=0)[:, 1],
        color="g",
        linestyle="--",
    )
    ax.plot(
        np.take(L1["best_asks"], indices, axis=0)[:, 0],
        np.take(L1["best_asks"], indices, axis=0)[:, 1],
        color="b",
        linestyle="--",
    )

    allvalues = np.concatenate(
        [
            np.take(L2["bids"], indices, axis=0)[:, :nlevels, 1],
            np.take(L2["asks"], indices, axis=0)[:, :nlevels, 1],
        ]
    )
    # norm=colors.Normalize(vmin=0, vmax=1e3)
    eps = 1e-6
    norm = colors.LogNorm(vmin=max(allvalues.min(), eps), vmax=allvalues.max())
    cmap = "YlOrRd"

    for i in range(len(indices) - 1):
        i, i_next = indices[i], indices[i + 1]
        M = L2["bids"][i]
        # print(M)
        for j in range(nlevels):
            if M[j, 1] == 0:
                break
            ax.pcolormesh(
                np.concatenate(
                    [
                        L2["times"][i] * np.ones((2, 1)),
                        (L2["times"][i_next]) * np.ones((2, 1)),
                    ],
                    axis=1,
                ),
                np.concatenate(
                    [M[j, 0] * np.ones((1, 2)) - 0.3, M[j, 0] * np.ones((1, 2)) + 0.3],
                    axis=0,
                ),
                [[M[j, 1]]],
                norm=norm,
                cmap=cmap,
                alpha=color_alpha,
            )

    for i in range(len(indices) - 1):
        i, i_next = indices[i], indices[i + 1]
        M = L2["asks"][i]
        # print(M)
        for j in range(nlevels):
            if M[j, 1] == 0:
                break
            pcm = ax.pcolormesh(
                np.concatenate(
                    [
                        L2["times"][i] * np.ones((2, 1)),
                        (L2["times"][i_next]) * np.ones((2, 1)),
                    ],
                    axis=1,
                ),
                np.concatenate(
                    [M[j, 0] * np.ones((1, 2)) - 0.3, M[j, 0] * np.ones((1, 2)) + 0.3],
                    axis=0,
                ),
                [[M[j, 1]]],
                norm=norm,
                cmap=cmap,
                alpha=color_alpha,
            )

    # fig.colorbar(pcm,extend='max')
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), alpha=color_alpha, ax=ax)

    ax.set_xticklabels([fmt_ts(x).split(" ")[1] for x in ax.get_xticks()])
    ax.tick_params(axis="x", rotation=80, labelsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)

    def get_levels(ax):
        maxi, mini = int(ax.get_ylim()[1]) + 1, int(ax.get_ylim()[0]) - 1
        return np.arange(mini, maxi, 1)

    # for y in get_levels(ax):
    #    ax.axhline(y, linestyle='--', color='k',lw=0.1)
    return (fig, ax)
