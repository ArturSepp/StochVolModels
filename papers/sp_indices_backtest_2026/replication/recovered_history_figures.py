"""Plot full-history gross NAVs and the dates on which held positions were reconstructed."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

COLORS = ("#226578", "#C87836", "#7D4276", "#4F5660")
BRC = {
    "low_60": "60% continuous",
    "medium_70": "70% continuous",
    "high_80": "80% continuous",
    "maturity_70": "70% maturity",
}


def date_axes(ax):
    locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(axis="y", color="#DADADA", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.012)
    ax.tick_params(labelsize=9.5)


def plot_history(daily, output, brc):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.45))
    for i, ax in enumerate(axes):
        side = ("accumulator", "decumulator")[i]
        names = (
            BRC
            if brc
            else {
                f"{side}_{t}": s
                for t, s in zip(("low", "medium", "high"), ("0.5×", "1.0×", "1.5×"))
            }
        )
        dates_flagged = set()
        for (name, label), color in zip(names.items(), COLORS):
            g = daily[daily.series.eq(name)]
            dates = pd.to_datetime(g.date)
            y = g.nav / g.nav.cummax() - 1 if brc and i == 1 else g.nav
            ax.plot(
                dates,
                y,
                color=color,
                label=label,
                lw=1.18,
                ls="--" if name == "maturity_70" else "-",
            )
            dates_flagged.update(dates[g.nav_reconstructed])
        rug = sorted(dates_flagged)
        ax.plot(
            rug,
            [0.013] * len(rug),
            ls="",
            marker="|",
            markersize=4,
            mew=0.45,
            color="#5C6066",
            alpha=0.72,
            transform=ax.get_xaxis_transform(),
        )
        date_axes(ax)
        if brc and i == 1:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(
            (
                ("Gross NAV", "Drawdown from running peak")
                if brc
                else ("Accumulator NAV", "Decumulator overlay NAV")
            )[i],
            loc="left",
            fontsize=11,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="lower center", frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.061, right=0.988, bottom=0.205, top=0.9, wspace=0.19)
    fig.savefig(output / ("proxy_history.png" if brc else "accumulator_indices.png"), dpi=165)
    plt.close(fig)


def plot_benchmark(chart, output):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.4, 3.7), height_ratios=[2.25, 1])
    ax, cash = axes
    for name, label, color in [
        ("proxy", "Gross maturity-only proxy", COLORS[0]),
        ("benchmark", "SSPA USD", COLORS[1]),
    ]:
        ax.plot(
            chart.index, 100 * chart[name] / chart[name].iloc[0], color=color, label=label, lw=1.4
        )
    flagged = chart[chart.nav_reconstructed]
    ax.scatter(
        flagged.index,
        100 * flagged.proxy / chart.proxy.iloc[0],
        color=COLORS[0],
        s=6,
        label="Reconstructed proxy close",
        zorder=3,
    )
    ax.set_ylabel("Rebased NAV")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    cash.plot(chart.index, chart.cash_weight, color=COLORS[3], lw=1.0)
    cash.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cash.set_ylabel("Cash / NAV")
    for panel in axes:
        date_axes(panel)
    fig.subplots_adjust(left=0.085, right=0.986, bottom=0.105, top=0.975, hspace=0.12)
    fig.savefig(output / "sspa_levels.png", dpi=165)
    plt.close(fig)
