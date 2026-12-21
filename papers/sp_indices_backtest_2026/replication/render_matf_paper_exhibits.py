"""Render the manuscript's matched-span MATF exhibits from the dated annual fits."""
import argparse
from pathlib import Path
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

FAMILIES = ("BRC", "Accumulator", "Decumulator")
SERIES = {
    "Equity": "Global equity", "Rates Vol": "Rates volatility", "Rates": "Rates (duration)",
    "Credit IG": "Investment-grade credit", "Credit HY": "High-yield credit",
    "Credit EM": "Emerging-market credit", "Carry FX": "FX carry", "Inflation": "Inflation",
    "Commodities": "Commodities", "Fx": "FX",
}
STYLES = {
    120: {"color": "#174e6d", "linestyle": "-", "linewidth": 1.5},
    60: {"color": "#ac542c", "linestyle": (0, (3.2, 2)), "linewidth": 1.25},
}


def read_estimates(replication):
    source = replication / "validation_candidates/20261205/matf_rates_vol_nonpositive"
    exhibit_dir = source / "family_exhibits"
    # The archived summarizer verifies the input hash, design, family sizes, and constraints.
    summarize = runpy.run_path(str(exhibit_dir / "build_exhibits.py"))["summarize"]
    annual = summarize(source)
    exported = pd.read_csv(exhibit_dir / "rolling_family_estimates.csv",
                           parse_dates=["fit_date", "anchor_date"], float_precision="round_trip")
    pd.testing.assert_frame_equal(annual, exported, check_exact=True)
    annual["alpha"] = np.where(annual.beta_span.eq(120), annual.stat_alpha_120,
                               annual.stat_alpha_60)
    return annual


def write_table(annual, paper):
    lines = [r"\newcommand{\matfMeanRows}{%"]
    for family in FAMILIES:
        for span in STYLES:
            rows = annual.loc[annual.family.eq(family) & annual.beta_span.eq(span)]
            avg = rows[["Equity", "Rates Vol", "train_r2", "alpha"]].mean()
            label = family if span == 120 else ""
            lines.append(f"{label} & {span} & {avg['Equity']:.3f} & {avg['Rates Vol']:.3f}"
                         f" & {100 * avg['train_r2']:.2f} & {100 * avg['alpha']:.2f} " + r"\\")
    (paper / "matf_table.tex").write_text("\n".join([*lines, "}", ""]), encoding="utf-8")


def draw(annual, family, destination):
    rows = annual.loc[annual.family.eq(family)]
    captions = {"train_r2": "In-sample R²", "alpha": "Statistical alpha (% p.a.)", **SERIES}
    figure, axes = plt.subplots(4, 3, figsize=(6.14, 5.85))
    figure.subplots_adjust(left=.076, right=.984, bottom=.069, top=.903, wspace=.41, hspace=.92)
    for ax, (field, title) in zip(axes.flat, captions.items(), strict=True):
        for span, style in STYLES.items():
            line = rows.loc[rows.beta_span.eq(span)].sort_values("holding_year")
            ax.plot(line.holding_year, line[field], **style)
        ax.set_title(title, loc="left", fontsize=8.4, weight="bold", pad=3)
        if field == "train_r2":
            limits = (.33, .86)
        else:
            values = (rows if field == "alpha" else annual)[field]
            low, high = min(values.min(), 0.), max(values.max(), 0.)
            pad = max(.08 * (high - low), 1e-7)
            limits = (low - pad, high + pad)
        ax.set_ylim(*limits)
        ax.set_xlim(2015.8, 2026.2)
        ax.set_xticks([2016, 2021, 2026])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        if field in ("train_r2", "alpha"):
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}" if
                                                       abs(v * 100 - round(v * 100)) < 1e-6
                                                       else f"{v:.1%}"))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}"))
        ax.tick_params(axis="both", length=0, pad=2.5, labelsize=7.2, colors="#455866")
        ax.grid(axis="y", color="#d6dfe3", linewidth=.45)
        if limits[0] < 0 < limits[1]:
            ax.axhline(0, color="#a8b9c1", lw=.6, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    legend = [Line2D([], [], label=label, **STYLES[span])
              for span, label in [(120, "120 months (main case)"), (60, "60 months (sensitivity)")]]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.51, .995),
                  ncol=2, fontsize=8.6, frameon=False, handlelength=2.8)
    figure.supxlabel("Holding year", fontsize=8.2, y=.003)
    figure.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def build(replication, paper):
    annual = read_estimates(replication)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.axisbelow": True})
    figures = paper / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    write_table(annual, paper)
    for family in FAMILIES:
        draw(annual, family, figures / f"matf_{family.lower()}.pdf")


if __name__ == "__main__":
    replication_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication", type=Path, default=replication_dir)
    parser.add_argument("--paper", type=Path, default=replication_dir.parent / "paper")
    args = parser.parse_args()
    build(args.replication, args.paper)
