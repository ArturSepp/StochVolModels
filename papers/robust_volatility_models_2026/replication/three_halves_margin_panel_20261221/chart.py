"""All 38 matched option changes and the seven-model ranking for each asset."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap

from .fit import HERE, ASSETS, previous, check
from .compare import OLD, NEW, frame

FIGURE = HERE / "comparison.png"
NAMES = previous.NAMES
NAVY = "#153348"
TEAL = "#007669"
GOLD = "#C04F2B"
GREY = "#506578"


def make_chart():
    q = frame(HERE / "options_comparison.csv")
    totals = frame(HERE / "model_summary.csv")
    new = totals[totals.scenario == NEW]
    order = new[new.scope == "All"].sort_values("model_rank").model.tolist()
    scopes = [*ASSETS, "All"]
    rmse = new.pivot(index="model", columns="scope", values="rmse_pp").loc[order, scopes]
    ranks = new.pivot(index="model", columns="scope", values="model_rank").loc[order, scopes]
    old = (
        totals[totals.scenario == OLD]
        .pivot(index="model", columns="scope", values="model_rank")
        .loc[order, scopes]
    )
    check(len(q) == 38 and rmse.shape == (7, 5), "Chart completeness")
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": GREY,
            "xtick.color": GREY,
            "ytick.color": NAVY,
            "axes.titleweight": "bold",
        }
    ):
        fig = plt.figure(figsize=(13.2, 6.15), dpi=155, facecolor="white")
        fig.text(0.041, 0.915, "3/2 pricing errors and model rankings", weight="bold", fontsize=19)
        fig.text(
            0.041,
            0.861,
            "38 option surfaces   /   2,665 contracts   /   4 maturities per surface   /   Stationary shape α ≥ 2.01",
            color=GREY,
            fontsize=11,
        )
        fig.text(0.041, 0.757, "Change in 3/2 RMSE", weight="bold", fontsize=13)
        fig.text(0.455, 0.757, "Mean RMSE by model", weight="bold", fontsize=13)
        fig.text(
            0.041,
            0.703,
            "Each dot represents one surface. Lower is better.",
            color=GREY,
            fontsize=10,
        )
        fig.text(
            0.455,
            0.703,
            "Darker shading indicates a better rank within the column.",
            color=GREY,
            fontsize=10,
        )
        ax = fig.add_axes([0.083, 0.24, 0.308, 0.395])
        ax.axvline(0, color="#7592A4", lw=1.1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E8EA", lw=0.7)
        for j, s in enumerate(ASSETS):
            z = q[q.asset == s].sort_values("date")
            for i, (x, n) in enumerate(zip(z.delta_rmse_pp, z.near, strict=True)):
                ax.scatter(
                    x,
                    j + 0.64 * (i / (len(z) - 1) - 0.5),
                    s=33,
                    color=GOLD if n else TEAL,
                    lw=0.6,
                    edgecolors="white",
                    zorder=4,
                )
            mean = z.delta_rmse_pp.mean()
            ax.plot([mean, mean], [j - 0.34, j + 0.34], color=NAVY, lw=2, zorder=2)
        ax.set_yticks(range(4), list(ASSETS))
        ax.set_ylim(3.6, -0.6)
        ax.set_xlabel("New minus previous RMSE (volatility points)", labelpad=6)
        ax.margins(x=0.1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.tick_params(length=0, pad=6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        legend = [
            Line2D([], [], marker="o", ls="", color=c, label=t, markersize=6.5)
            for c, t in [(GOLD, "At or near floor"), (TEAL, "Outside band")]
        ]
        legend.append(
            Line2D(
                [],
                [],
                marker="|",
                markersize=12,
                markeredgewidth=2,
                ls="",
                color=NAVY,
                label="Mean",
            )
        )
        ax.legend(
            handles=legend,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.48, -0.22),
            handletextpad=0.3,
            columnspacing=1,
            fontsize=9,
        )
        grid = fig.add_axes([0.61, 0.167, 0.35, 0.443])
        grid.imshow(
            ranks.to_numpy(),
            cmap=ListedColormap(
                ["#00695F", "#8AD2C4", "#C1E4DD", "#DCEBE8", "#E7F0EE", "#EFF4F5", "#F5F7F8"]
            ),
            vmin=0.5,
            vmax=7.5,
            aspect="auto",
        )
        grid.set_xticks(range(5), scopes)
        grid.set_yticks(range(7), [NAMES[m] for m in order])
        grid.xaxis.tick_top()
        grid.tick_params(length=0, pad=8)
        for i in range(7):
            for j in range(5):
                v = rmse.iat[i, j]
                rank = ranks.iat[i, j]
                change = old.iat[i, j] - rank
                marker = " ↑" if change > 0 else " ↓" if change < 0 else ""
                grid.text(
                    j,
                    i,
                    f"{v:.3f}" + marker,
                    ha="center",
                    va="center",
                    color="white" if rank == 1 else NAVY,
                    weight="bold" if rank == 1 or j == 4 else "normal",
                    size=10,
                )
        for sp in grid.spines.values():
            sp.set_visible(False)
        for j in range(1, 5):
            grid.axvline(j - 0.5, color="white", lw=3 if j == 4 else 1)
        for i in range(1, 7):
            grid.axhline(i - 0.5, color="white", lw=1)
        fig.text(
            0.455,
            0.108,
            "Arrows mark rank changes."
            if (old != ranks).any().any()
            else "All column rankings match the previous estimates.",
            color=GREY,
            fontsize=9,
        )
        fig.text(
            0.041,
            0.043,
            "The floor band ends at 2.01002. RMSE uses Black vega within each expiry, equal weights across expiries and a simple mean across surfaces.",
            fontsize=9,
            color=GREY,
        )
        fig.savefig(FIGURE, dpi=155)
        plt.close(fig)
    return FIGURE


if __name__ == "__main__":
    make_chart()
